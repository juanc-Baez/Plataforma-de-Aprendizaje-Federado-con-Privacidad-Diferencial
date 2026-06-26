"""
Nodo Flower (FederatedClient) — entrenamiento local sin DP (baseline).

Implementa NumPyClient:
  - get_parameters: pesos iniciales (init ImageNet preentrenado si cfg.PRETRAINED).
  - fit: recibe pesos globales, entrena cfg.LOCAL_EPOCHS localmente con DP-SGD en
    el futuro; hoy SGD/Adam normal con BCEWithLogitsLoss + pos_weight.
  - evaluate: loss + AUC macro + accuracy sobre el val local (curva por ronda, HU-008).

Desbalance multi-label: se usa pos_weight = n_neg/n_pos por clase (capado) sobre el
shard local. Sin esto el modelo colapsa a "todo negativo" (recall ~0).

Lock de GPU (filelock sobre volumen compartido Docker):
  - Adquirir ANTES de mover el modelo a CUDA; liberar DESPUES de vaciar la cache.
  - Sin el lock, los 3 nodos colapsarian los ~6.6 GB utiles de la RTX 4060.

Sprint 2 agregara: PrivacyEngine (Opacus), BatchMemoryManager, accountant de epsilon.

Uso:
    NODE_ID=node_1 SERVER_HOST=aggregator python -m src.client.client
"""
import argparse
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
from src.common.dp import make_private, cumulative_epsilon, steps_por_epoca, set_finetune_scope
from opacus.utils.batch_memory_manager import BatchMemoryManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

GPU_LOCK  = Path(os.environ.get("GPU_LOCK_PATH", "/tmp/gpu.lock"))
VAL_SPLIT = 0.1   # fraccion del shard local usada para evaluate()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    log.warning("CUDA no disponible — entrenando en CPU (lento).")
    return torch.device("cpu")


def params_to_numpy(model: nn.Module) -> List[np.ndarray]:
    return [p.detach().cpu().numpy() for p in model.parameters()]


def numpy_to_params(model: nn.Module, params: List[np.ndarray]) -> None:
    for p, arr in zip(model.parameters(), params):
        p.data = torch.tensor(arr, dtype=p.dtype)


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

    def _criterion(self) -> nn.Module:
        return nn.BCEWithLogitsLoss(pos_weight=self.pos_weight.to(self.device))

    @staticmethod
    def _lr_for_round(config: Dict) -> float:
        """Cosine decay del LR a lo largo de las rondas (pico=cfg.LR, piso=5%). El
        agregador manda server_round/total_rounds en el config de fit (on_fit_config_fn)."""
        if not cfg.LR_SCHEDULE:
            return cfg.LR
        rnd   = int(config.get("server_round", 1))
        total = max(int(config.get("total_rounds", 1)), 1)
        lr_min = cfg.LR * 0.05
        t = min(max(rnd - 1, 0), total)
        return lr_min + (cfg.LR - lr_min) * 0.5 * (1 + math.cos(math.pi * t / total))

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
        numpy_to_params(model, parameters)
        criterion = self._criterion()

        # DP: sigma lo manda el agregador (on_fit_config_fn) para que TODOS usen el mismo.
        sigma = float(config.get("noise_multiplier", cfg.DP_SIGMA))
        dp_on = cfg.DP_ENABLED and sigma > 0.0
        max_grad_norm = float(config.get("max_grad_norm", cfg.MAX_GRAD_NORM))
        delta = float(config.get("delta", cfg.TARGET_DELTA))
        server_round = int(config.get("server_round", 1))

        lr = self._lr_for_round(config)
        if dp_on and cfg.DP_PARTIAL:
            # DP transfer learning (Tramer & Boneh 2021): congela el backbone y entrena
            # solo head+GN affine (d~17k). Imprescindible: DP full-model (11M) colapsa por
            # el ruido ~sqrt(d). LR de cabeza ALTO (pocos params + ruido lo requieren).
            set_finetune_scope(model)
            lr = lr * (cfg.DP_HEAD_LR / cfg.LR)   # escala el cosine al LR de cabeza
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
                    for _ in range(cfg.LOCAL_EPOCHS):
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
                total_steps = server_round * steps_por_epoca(n_train, cfg.BATCH_SIZE)
                epsilon_local = cumulative_epsilon(
                    sigma, cfg.BATCH_SIZE / n_train, total_steps, delta)
            else:
                for _ in range(cfg.LOCAL_EPOCHS):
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
            # Acta §3: tiempo de entrenamiento y VRAM pico por nodo/ronda.
            log.info("%s: fit OK | loss=%.4f | lr=%.2e | epochs=%d | batch=%d | t=%.1fs | VRAM_pico=%.2fGB%s",
                     self.node_id, avg_loss, lr, cfg.LOCAL_EPOCHS, cfg.BATCH_SIZE, train_time, peak_vram,
                     f" | eps={epsilon_local:.3f}" if epsilon_local is not None else "")

        metrics = {"loss": avg_loss, "node_id": self.node_id}
        if epsilon_local is not None:
            metrics["epsilon_local"] = float(epsilon_local)
        return updated_params, len(self.train_loader.dataset), metrics

    # ------------------------------------------------------------------
    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        model = build_model(pretrained=False)
        numpy_to_params(model, parameters)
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
        # AUC macro + accuracy sobre el val local -> el agregador los promedia por ronda (HU-008).
        rep = multilabel_report(np.concatenate(ys), np.concatenate(ps), PATHOLOGIES)
        auc = rep["auc_macro"] if rep["auc_macro"] is not None else 0.0
        acc = rep["accuracy"]
        log.info("%s: evaluate | loss=%.4f | AUC_val=%.4f | acc=%.4f", self.node_id, avg_loss, auc, acc)
        return avg_loss, len(self.val_loader.dataset), {
            "loss": avg_loss, "node_id": self.node_id, "auc": auc, "accuracy": acc,
        }


def main(node_id: str, server_host: str, server_port: int) -> None:
    set_seeds(cfg.SEED)  # Acta §1.1: reproducibilidad ANTES de construir modelo/loaders
    log.info("%s: semillas fijadas (seed=%d) | pretrained=%s | local_epochs=%d | lr=%s",
             node_id, cfg.SEED, cfg.PRETRAINED, cfg.LOCAL_EPOCHS, cfg.LR)
    # Camino A: el cliente Flower conecta en CLARO a su sidecar nginx local
    # (node_X_proxy). Ese sidecar inicia mTLS presentando el certificado X.509 del
    # nodo al gateway del agregador, que lo valida contra la CA. La seguridad de
    # transporte vive en los proxies, no en Flower. Ver docker/nginx/node_proxy.conf.
    client = FederatedClient(node_id)  # carga el shard una sola vez (no se reconstruye en reintentos)
    log.info("%s: conectando a %s:%d (gRPC interno -> sidecar mTLS).",
             node_id, server_host, server_port)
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
            return  # la federacion termino normalmente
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
    args = parser.parse_args()
    main(args.node_id, args.server_host, args.server_port)
