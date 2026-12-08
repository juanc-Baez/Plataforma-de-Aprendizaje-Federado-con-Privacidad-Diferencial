"""
Nodo federado: entrena el modelo con los datos de una institución.

En cada ronda recibe los pesos globales, entrena sobre su shard (con DP-SGD si el
experimento tiene privacidad diferencial) y devuelve los pesos y, con DP, su ε. Después
evalúa el modelo global sobre su validación local para la curva del panel.

Los tres nodos comparten una sola GPU, así que entrenan de a uno con un lock de
archivo en un volumen compartido.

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
    """Tamaño de train de cada shard según el manifest, ya descontada la validación.
    Todos los nodos leen el mismo manifest, así que calculan el mismo sigma (ver
    dp.compute_sigma_federado)."""
    global _manifest_sizes_cache
    if _manifest_sizes_cache is None:
        data_dir = Path(__file__).resolve().parents[2] / "data"
        meta = json.loads((data_dir / "manifest.json").read_text())["_meta"]
        _manifest_sizes_cache = {
            n: sz - max(1, int(sz * VAL_SPLIT)) for n, sz in meta["sizes"].items()
        }
    return _manifest_sizes_cache


def _shards_del_experimento(config: Dict) -> Dict[str, int]:
    """Tamaños de train de los nodos del experimento (llegan en config["nodos"]); si
    no hay selección, todos los del manifest. Sigma se calcula solo sobre los nodos
    que entrenan."""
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
        """Usa el lote del experimento (llega en el config de fit) y rearma el
        DataLoader solo si cambió. Con DP el lote define la tasa de muestreo del
        accountant."""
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
        """LR con decaimiento coseno a lo largo de las rondas, del LR del experimento
        hasta el 5 %. Si el agregador no manda learning_rate, usa cfg.LR."""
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
        # Con esto el agregador sabe qué nodo es cada conexión y entrena solo con los
        # elegidos en el experimento.
        return {"node_id": self.node_id}

    # ------------------------------------------------------------------
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        # Pesos iniciales de ImageNet.
        model = build_model(pretrained=cfg.PRETRAINED)
        return params_to_numpy(model)

    # ------------------------------------------------------------------
    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        model = build_model(pretrained=False)   # los pesos llegan del agregador
        apply_params(model, parameters)
        criterion = self._criterion()

        # Si hay DP lo decide el experimento; llega del agregador en cada ronda.
        dp_on = bool(config.get("dp_enabled", False))
        max_grad_norm = float(config.get("max_grad_norm", cfg.MAX_GRAD_NORM))
        delta = float(config.get("delta", cfg.TARGET_DELTA))
        server_round = int(config.get("server_round", 1))
        total_rounds = int(config.get("total_rounds", 1))
        # El lote va antes que sigma: el accountant depende de batch/n_train.
        self._usar_batch_size(int(config.get("batch_size", cfg.BATCH_SIZE)))
        bs = self.batch_size
        # Con DP cada época suma pasos, así que sigma y ε se calculan con rondas x épocas.
        epochs = max(1, int(config.get("local_epochs", cfg.LOCAL_EPOCHS)))

        sigma = float(config.get("noise_multiplier", 0.0))
        if dp_on and sigma <= 0.0:
            # Sin sigma forzado (TFG_DP_SIGMA) se calcula a partir del presupuesto del
            # experimento. Es determinista, así que todos los nodos llegan al mismo.
            presupuesto = float(config.get("presupuesto_epsilon", cfg.PRESUPUESTO_EPS))
            sigma = compute_sigma_federado(
                _shards_del_experimento(config), presupuesto, delta, total_rounds * epochs, bs)

        lr = self._lr_for_round(config)
        if dp_on and cfg.DP_PARTIAL:
            # DP transfer learning: solo se entrenan fc y GroupNorm (ver dp.py).
            set_finetune_scope(model)
            # LR más alto para la cabeza, proporcional al del experimento: con 1e-3
            # el pico queda en DP_HEAD_LR (5e-2).
            lr = lr * (cfg.DP_HEAD_LR / cfg.LR)
            optimizer = torch.optim.Adam(
                [p for p in model.parameters() if p.requires_grad], lr=lr)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # Sin AMP bajo DP: autocast con los gradientes por muestra de Opacus da problemas.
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
                # BatchMemoryManager parte el lote lógico en lotes físicos que entran en la VRAM.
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
                # ε acumulado desde la ronda 1, no solo el de esta ronda.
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
            # Resumen de la ronda en el log: pérdida, LR, tiempo y VRAM máxima.
            log.info("%s: fit OK | loss=%.4f | lr=%.2e | epochs=%d | batch=%d | t=%.1fs | VRAM_pico=%.2fGB%s",
                     self.node_id, avg_loss, lr, epochs, bs, train_time, peak_vram,
                     f" | eps={epsilon_local:.3f}" if epsilon_local is not None else "")

        metrics = {"loss": avg_loss, "node_id": self.node_id}
        if epsilon_local is not None:
            metrics["epsilon_local"] = float(epsilon_local)
            metrics["sigma"] = float(sigma)   # el agregador guarda el sigma usado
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
        # El agregador promedia estos valores para la curva por ronda.
        rep = multilabel_report(np.concatenate(ys), np.concatenate(ps), PATHOLOGIES)
        auc = rep["auc_macro"] if rep["auc_macro"] is not None else 0.0
        acc = rep["accuracy"]
        log.info("%s: evaluate | loss=%.4f | AUC_val=%.4f | acc=%.4f", self.node_id, avg_loss, auc, acc)
        return avg_loss, len(self.val_loader.dataset), {
            "loss": avg_loss, "node_id": self.node_id, "auc": auc, "accuracy": acc,
        }


def main(node_id: str, server_host: str, server_port: int, daemon: bool = False) -> None:
    set_seeds(cfg.SEED)  # antes de construir el modelo y los loaders
    log.info("%s: semillas fijadas (seed=%d) | pretrained=%s | local_epochs=%d | lr=%s",
             node_id, cfg.SEED, cfg.PRETRAINED, cfg.LOCAL_EPOCHS, cfg.LR)
    # Flower se conecta sin TLS a su sidecar nginx (node_X_proxy), que hace el mTLS
    # con el certificado del nodo contra el agregador. Ver docker/nginx/node_proxy.conf.
    client = FederatedClient(node_id)  # el shard se carga una vez, no en cada reintento
    log.info("%s: conectando a %s:%d (gRPC interno -> sidecar mTLS)%s.",
             node_id, server_host, server_port, " | modo daemon" if daemon else "")
    # En modo daemon el agregador levanta Flower recién cuando el panel inicia una
    # corrida; hasta entonces la conexión falla. Reintento con espera creciente hasta
    # TFG_CONNECT_MAX_WAIT segundos.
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
                return  # modo one-shot: una sola federación y termina
            # En modo daemon vuelve a esperar la próxima corrida.
            log.info("%s: federación finalizada. Esperando la próxima corrida (daemon).", node_id)
            delay, total = 2.0, 0.0   # la espera vuelve a empezar de cero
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
