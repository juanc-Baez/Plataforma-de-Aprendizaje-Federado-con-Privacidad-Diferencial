"""
Nodo Flower (FederatedClient) — entrenamiento local de cada institución.

Implementa NumPyClient:
  - get_parameters: pesos iniciales (init ImageNet preentrenado si cfg.PRETRAINED).
  - fit: recibe los pesos globales y entrena las epocas locales del experimento. Si el
    experimento tiene privacidad diferencial habilitada, entrena con DP-SGD
    (PrivacyEngine + BatchMemoryManager); si no, con Adam normal. Ambos casos
    usan BCEWithLogitsLoss + pos_weight.
  - evaluate: loss + AUC macro + accuracy sobre el val local (curva por ronda).

Desbalance multi-label: se usa pos_weight = n_neg/n_pos por clase (capado) sobre el
shard local. Sin esto el modelo colapsa a "todo negativo" (recall ~0).

Lock de GPU (filelock sobre volumen compartido Docker):
  - Adquirir ANTES de mover el modelo a CUDA; liberar DESPUES de vaciar la cache.
  - Sin el lock, los 3 nodos colapsarian los ~6.6 GB utiles de la RTX 4060.

Uso:
    NODE_ID=node_1 SERVER_HOST=aggregator python -m src.client.client
"""
import argparse
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from torch import amp
from filelock import FileLock
from torch.utils.data import DataLoader, random_split

from src.common import config as cfg
from src.common.dataset import ChestXrayDataset, PATHOLOGIES
from src.common.metrics import multilabel_report
from src.common.model import build_model
from src.common.seed import set_seeds, seed_worker
from src.common.torch_utils import get_device, params_to_numpy, apply_params
from src.common.dp import (make_private, cumulative_epsilon, steps_por_epoca,
                           set_finetune_scope, compute_sigma_federado)
from opacus.utils.batch_memory_manager import BatchMemoryManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

GPU_LOCK  = Path(os.environ.get("GPU_LOCK_PATH", "/tmp/gpu.lock"))
VAL_SPLIT = 0.1   # fraccion del shard local usada para evaluate()

_manifest_sizes_cache: Dict[str, int] | None = None


def _manifest_train_sizes() -> Dict[str, int]:
    """Tamanos de TRAIN (post VAL_SPLIT) de TODOS los shards, cacheado. Publico y
    compartido por los 3 nodos -> cada uno deriva el MISMO sigma sin coordinacion
    de red (ver dp.compute_sigma_federado). Misma resolucion de ruta que
    ChestXrayDataset (src/common/dataset.py): data/manifest.json en la raiz del repo.
    Ajusta por VAL_SPLIT igual que `scripts/compute_sigma.py --val-split` (el cliente
    entrena DP-SGD solo sobre su porcion de train, no el shard completo)."""
    global _manifest_sizes_cache
    if _manifest_sizes_cache is None:
        data_dir = Path(__file__).resolve().parents[2] / "data"
        meta = json.loads((data_dir / "manifest.json").read_text())["_meta"]
        _manifest_sizes_cache = {
            n: sz - max(1, int(sz * VAL_SPLIT)) for n, sz in meta["sizes"].items()
        }
    return _manifest_sizes_cache


def _shards_del_experimento(config: Dict) -> Dict[str, int]:
    """Tamanos de train de los nodos que participan en el experimento (los manda el
    agregador en config["nodos"]). Sin seleccion explicita: todos los del manifest.
    El peor caso para sigma se busca solo entre quienes realmente entrenan."""
    sizes = _manifest_train_sizes()
    nodos = [n for n in str(config.get("nodos", "")).split(",") if n]
    if not nodos:
        return sizes
    faltan = [n for n in nodos if n not in sizes]
    if faltan:
        raise ValueError(f"Nodos sin shard en el manifest: {faltan}")
    return {n: sizes[n] for n in nodos}


class FederatedClient(fl.client.NumPyClient):

    def __init__(self, node_id: str):
        self.node_id = node_id
        self.device  = get_device()

        dataset = ChestXrayDataset(node_id, cache_images=cfg.CACHE_IMAGES)
        n_val   = max(1, int(len(dataset) * VAL_SPLIT))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(cfg.SEED),
        )
        pin = cfg.PIN_MEMORY and self.device.type == "cuda"
        self._pin = pin
        self.batch_size = cfg.BATCH_SIZE
        self.train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=pin,
            worker_init_fn=seed_worker,
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=cfg.BATCH_SIZE, shuffle=False,
            num_workers=cfg.NUM_WORKERS, pin_memory=pin,
            worker_init_fn=seed_worker,
        )
        # pos_weight por clase = n_neg/n_pos del shard local, capado para evitar overflow.
        self.pos_weight = self._compute_pos_weight(dataset)
        log.info("%s: %d train, %d val | device=%s | pos_weight[min,max]=[%.1f,%.1f]",
                 node_id, n_train, n_val, self.device,
                 float(self.pos_weight.min()), float(self.pos_weight.max()))

    @staticmethod
    def _compute_pos_weight(dataset: ChestXrayDataset) -> torch.Tensor:
        """n_neg/n_pos por patología sobre el shard local, capado para clases raras."""
        pos = np.zeros(len(PATHOLOGIES), dtype=np.float64)
        for fn in dataset.filenames:
            pos += np.asarray(dataset.labels[fn], dtype=np.float64)
        n = len(dataset.filenames)
        neg = n - pos
        pw = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
        pw = np.clip(pw, 1.0, cfg.POS_WEIGHT_CAP)
        return torch.tensor(pw, dtype=torch.float32)

    def _usar_batch_size(self, batch_size: int) -> None:
        """Ajusta el lote de entrenamiento al del experimento (viene del agregador en el
        config de fit). Rearma el DataLoader solo si cambia. Bajo DP el lote define la
        tasa de muestreo del accountant y la relacion senal/ruido."""
        if batch_size == self.batch_size:
            return
        log.info("%s: lote de entrenamiento %d -> %d (config del experimento).",
                 self.node_id, self.batch_size, batch_size)
        self.batch_size = batch_size
        self.train_loader = DataLoader(
            self.train_loader.dataset, batch_size=batch_size, shuffle=True,
            num_workers=cfg.NUM_WORKERS, pin_memory=self._pin,
            worker_init_fn=seed_worker,
        )

    def _criterion(self) -> nn.Module:
        return nn.BCEWithLogitsLoss(pos_weight=self.pos_weight.to(self.device))

    @staticmethod
    def _lr_for_round(config: Dict) -> float:
        """Cosine decay del LR a lo largo de las rondas (pico=LR del experimento, piso=5%).
        El agregador manda learning_rate y server_round/total_rounds en el config de fit
        (on_fit_config_fn); sin learning_rate se usa el del entorno (cfg.LR)."""
        base = float(config.get("learning_rate", cfg.LR))
        if not cfg.LR_SCHEDULE:
            return base
        rnd   = int(config.get("server_round", 1))
        total = max(int(config.get("total_rounds", 1)), 1)
        lr_min = base * 0.05
        t = min(max(rnd - 1, 0), total)
        return lr_min + (base - lr_min) * 0.5 * (1 + math.cos(math.pi * t / total))

    # ------------------------------------------------------------------
    def get_properties(self, config: Dict) -> Dict:
        # El agregador identifica a cada conexion por su node_id institucional para
        # entrenar solo con los nodos elegidos en el experimento.
        return {"node_id": self.node_id}

    # ------------------------------------------------------------------
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        # Pesos iniciales: ImageNet preentrenado (palanca de AUC + clave para DP).
        model = build_model(pretrained=cfg.PRETRAINED)
        return params_to_numpy(model)

    # ------------------------------------------------------------------
    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        model = build_model(pretrained=False)   # los pesos llegan del agregador
        apply_params(model, parameters)
        criterion = self._criterion()

        # DP: el agregador decide si esta ronda usa DP para ESTE experimento
        # (dp_enabled viene de experiments.hiperparametros, no de una env var global).
        dp_on = bool(config.get("dp_enabled", False))
        max_grad_norm = float(config.get("max_grad_norm", cfg.MAX_GRAD_NORM))
        delta = float(config.get("delta", cfg.TARGET_DELTA))
        server_round = int(config.get("server_round", 1))
        total_rounds = int(config.get("total_rounds", 1))
        # Lote del experimento (panel / one-shot). Debe fijarse ANTES de derivar sigma:
        # el accountant depende de la tasa de muestreo batch/n_train.
        self._usar_batch_size(int(config.get("batch_size", cfg.BATCH_SIZE)))
        bs = self.batch_size
        # Epocas locales del experimento. Bajo DP cada epoca suma pasos al accountant:
        # sigma y epsilon se calculan con rondas x epocas (si no, se subestimaria epsilon).
        epochs = max(1, int(config.get("local_epochs", cfg.LOCAL_EPOCHS)))

        sigma = float(config.get("noise_multiplier", 0.0))
        if dp_on and sigma <= 0.0:
            # Sin sigma fijo explicito (override manual via TFG_DP_SIGMA, p.ej.
            # para reproducir una corrida con un sigma conocido): derivarlo del
            # presupuesto de ESTE experimento.
            # Deterministico -> los 3 nodos calculan el MISMO sigma sin coordinarse
            # (leen el mismo manifest publico). Misma formula que scripts/compute_sigma.py.
            presupuesto = float(config.get("presupuesto_epsilon", cfg.PRESUPUESTO_EPS))
            sigma = compute_sigma_federado(
                _shards_del_experimento(config), presupuesto, delta, total_rounds * epochs, bs)

        lr = self._lr_for_round(config)
        if dp_on and cfg.DP_PARTIAL:
            # DP transfer learning (Tramer & Boneh 2021): congela el backbone y entrena
            # solo head+GN affine (d~17k). Imprescindible: DP full-model (11M) colapsa por
            # el ruido ~sqrt(d). LR de cabeza ALTO (pocos params + ruido lo requieren).
            set_finetune_scope(model)
            # Escala el cosine al LR de cabeza, proporcional al LR del experimento:
            # con el LR de referencia (1e-3) el pico queda en DP_HEAD_LR (5e-2, como en la tesis).
            lr = lr * (cfg.DP_HEAD_LR / cfg.LR)
            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad], lr=lr)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # AMP se desactiva bajo DP: autocast + per-sample grads de Opacus es fragil.
        use_amp = cfg.AMP and self.device.type == "cuda" and not dp_on
        scaler = amp.GradScaler(self.device.type, enabled=use_amp)

        log.info("%s: esperando lock de GPU...", self.node_id)
        with FileLock(str(GPU_LOCK)):
            log.info("%s: lock de GPU adquirido, moviendo modelo a %s.", self.node_id, self.device)
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.time()
            model.to(self.device)
            model.train()
            total_loss = 0.0
            n_batches  = 0
            epsilon_local = None

            if dp_on:
                # DP-SGD: PrivacyEngine (sigma fijo) + BatchMemoryManager (lote fisico chico).
                model, optimizer, dp_loader, _pe = make_private(
                    model, optimizer, self.train_loader, sigma, max_grad_norm)
                with BatchMemoryManager(data_loader=dp_loader,
                                        max_physical_batch_size=cfg.MAX_PHYS_BATCH,
                                        optimizer=optimizer) as safe_loader:
                    for _ in range(epochs):
                        for imgs, labels in safe_loader:
                            imgs, labels = imgs.to(self.device), labels.to(self.device)
                            optimizer.zero_grad()
                            loss = criterion(model(imgs), labels)
                            loss.backward()
                            optimizer.step()
                            total_loss += loss.item()
                            n_batches  += 1
                # epsilon ACUMULADA del cliente (cuenta total = server_round * pasos/epoca).
                n_train = len(self.train_loader.dataset)
                total_steps = server_round * epochs * steps_por_epoca(n_train, bs)
                epsilon_local = cumulative_epsilon(
                    sigma, bs / n_train, total_steps, delta)
            else:
                for _ in range(epochs):
                    for imgs, labels in self.train_loader:
                        imgs, labels = imgs.to(self.device), labels.to(self.device)
                        optimizer.zero_grad()
                        with amp.autocast(self.device.type, enabled=use_amp):
                            loss = criterion(model(imgs), labels)
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                        total_loss += loss.item()
                        n_batches  += 1

            avg_loss = total_loss / max(n_batches, 1)
            train_time = time.time() - t0
            peak_vram = (torch.cuda.max_memory_allocated(self.device) / 1e9
                         if self.device.type == "cuda" else 0.0)
            updated_params = params_to_numpy(model)  # pesos a CPU antes de soltar
            model.cpu()
            torch.cuda.empty_cache()
            # Tiempo de entrenamiento y VRAM pico por nodo/ronda (util para diagnostico).
            log.info("%s: fit OK | loss=%.4f | lr=%.2e | epochs=%d | batch=%d | t=%.1fs | VRAM_pico=%.2fGB%s",
                     self.node_id, avg_loss, lr, epochs, bs, train_time, peak_vram,
                     f" | eps={epsilon_local:.3f}" if epsilon_local is not None else "")

        metrics = {"loss": avg_loss, "node_id": self.node_id}
        if epsilon_local is not None:
            metrics["epsilon_local"] = float(epsilon_local)
            metrics["sigma"] = float(sigma)   # el server persiste el sigma REAL aplicado
        return updated_params, len(self.train_loader.dataset), metrics

    # ------------------------------------------------------------------
    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        model = build_model(pretrained=False)
        apply_params(model, parameters)
        criterion = self._criterion()

        ys: List[np.ndarray] = []
        ps: List[np.ndarray] = []
        total_loss = 0.0
        n_batches  = 0
        with FileLock(str(GPU_LOCK)):
            model.to(self.device)
            model.eval()
            with torch.no_grad():
                for imgs, labels in self.val_loader:
                    imgs, labels = imgs.to(self.device), labels.to(self.device)
                    logits = model(imgs)
                    total_loss += criterion(logits, labels).item()
                    n_batches  += 1
                    ps.append(torch.sigmoid(logits).cpu().numpy())
                    ys.append(labels.cpu().numpy())
            model.cpu()
            torch.cuda.empty_cache()

        avg_loss = total_loss / max(n_batches, 1)
        # AUC macro + accuracy sobre el val local -> el agregador los promedia por ronda.
        rep = multilabel_report(np.concatenate(ys), np.concatenate(ps), PATHOLOGIES)
        auc = rep["auc_macro"] if rep["auc_macro"] is not None else 0.0
        acc = rep["accuracy"]
        log.info("%s: evaluate | loss=%.4f | AUC_val=%.4f | acc=%.4f", self.node_id, avg_loss, auc, acc)
        return avg_loss, len(self.val_loader.dataset), {
            "loss": avg_loss, "node_id": self.node_id, "auc": auc, "accuracy": acc,
        }


def main(node_id: str, server_host: str, server_port: int, daemon: bool = False) -> None:
    set_seeds(cfg.SEED)  # fijar reproducibilidad ANTES de construir modelo/loaders
    log.info("%s: semillas fijadas (seed=%d) | pretrained=%s | local_epochs=%d | lr=%s",
             node_id, cfg.SEED, cfg.PRETRAINED, cfg.LOCAL_EPOCHS, cfg.LR)
    # El cliente Flower conecta en CLARO a su sidecar nginx local (node_X_proxy).
    # Ese sidecar inicia mTLS presentando el certificado X.509 del nodo al gateway
    # del agregador, que lo valida contra la CA. La seguridad de transporte vive
    # en los proxies, no en Flower. Ver docker/nginx/node_proxy.conf.
    client = FederatedClient(node_id)  # carga el shard una sola vez (no se reconstruye en reintentos)
    log.info("%s: conectando a %s:%d (gRPC interno -> sidecar mTLS)%s.",
             node_id, server_host, server_port, " | modo daemon" if daemon else "")
    # Retry/backoff: en modo DAEMON el agregador levanta Flower on-demand (cuando el panel
    # marca solicitar_inicio); hasta entonces nginx devuelve 502. Sin reintento los nodos
    # moririan al arrancar. Espera al server con backoff hasta TFG_CONNECT_MAX_WAIT.
    delay, total = 2.0, 0.0
    max_wait = float(os.environ.get("TFG_CONNECT_MAX_WAIT", "1200"))
    while True:
        try:
            fl.client.start_client(
                server_address=f"{server_host}:{server_port}",
                client=client.to_client(),
                insecure=True,
            )
            if not daemon:
                return  # modo one-shot: corre una sola federacion y el proceso termina
            # Modo daemon: el agregador puede atender OTRO experimento mas adelante
            # (mismo patron reactivo del lado servidor), asi que el cliente vuelve a
            # esperar la proxima corrida en vez de terminar el proceso.
            log.info("%s: federación finalizada. Esperando la próxima corrida (daemon).", node_id)
            delay, total = 2.0, 0.0   # backoff fresco para la proxima espera
        except Exception as exc:
            if total >= max_wait:
                log.error("%s: no se pudo conectar tras %.0fs: %s", node_id, total, exc)
                raise
            log.warning("%s: agregador no disponible (%s); reintento en %.1fs (acumulado %.0fs).",
                        node_id, type(exc).__name__, delay, total)
            time.sleep(delay)
            total += delay
            delay = min(delay * 1.5, 20.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nodo Flower con GPU lock y mTLS")
    parser.add_argument("--node-id",     type=str, default=os.environ.get("NODE_ID", "node_1"))
    parser.add_argument("--server-host", type=str, default=os.environ.get("SERVER_HOST", "localhost"))
    parser.add_argument("--server-port", type=int, default=int(os.environ.get("SERVER_PORT", "8080")))
    parser.add_argument("--daemon", action="store_true",
                        default=os.environ.get("TFG_CLIENT_DAEMON", "0").strip().lower()
                                not in ("0", "false", "no", ""),
                        help="Reintenta conectar tras cada federacion (simetrico a Aggregator --daemon)")
    args = parser.parse_args()
    main(args.node_id, args.server_host, args.server_port, args.daemon)
