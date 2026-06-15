"""
Nodo Flower — Sprint 1 (entrenamiento local sin DP).

Implementa NumPyClient con los tres metodos que Flower requiere:
  - get_parameters: devuelve pesos del modelo como lista de numpy arrays.
  - fit: recibe pesos, entrena 1 epoch localmente, devuelve pesos actualizados.
  - evaluate: Sprint 1 devuelve loss local sobre un subconjunto de validacion.

Lock de GPU (filelock sobre volumen compartido Docker):
  - Adquirir ANTES de mover el modelo a CUDA.
  - Liberar DESPUES de vacilar la cache y mover resultados a CPU.
  - Sin el lock, los 3 nodos colapsarian los ~6.6 GB utiles de la RTX 4060.

Sprint 2 agregara: PrivacyEngine (Opacus), BatchMemoryManager, accountant de epsilon.

Uso:
    NODE_ID=node_1 SERVER_HOST=aggregator python -m src.client.client
"""
import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
import torch
import torch.nn as nn
from filelock import FileLock
from torch.utils.data import DataLoader, random_split

from src.common.dataset import ChestXrayDataset
from src.common.model import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

CERTS_DIR   = Path(__file__).parent.parent.parent / "certs"
GPU_LOCK    = Path(os.environ.get("GPU_LOCK_PATH", "/tmp/gpu.lock"))

# Hiperparametros de entrenamiento local (Sprint 1, sin DP).
# En Sprint 2: lr y batch_size pueden cambiar segun las restricciones de Opacus.
LR          = 1e-3
BATCH_SIZE  = 32
LOCAL_EPOCHS = 1
VAL_SPLIT   = 0.1   # fraccion del shard local usada para evaluate()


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
        self.node_id  = node_id
        self.device   = get_device()

        dataset = ChestXrayDataset(node_id)
        n_val   = max(1, int(len(dataset) * VAL_SPLIT))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        self.train_loader = DataLoader(
            train_ds, batch_size=BATCH_SIZE, shuffle=True,
            num_workers=2, pin_memory=(self.device.type == "cuda"),
        )
        self.val_loader = DataLoader(
            val_ds, batch_size=BATCH_SIZE, shuffle=False,
            num_workers=2, pin_memory=(self.device.type == "cuda"),
        )
        self.criterion = nn.BCEWithLogitsLoss()
        log.info(
            "%s: %d train, %d val | device=%s",
            node_id, n_train, n_val, self.device,
        )

    # ------------------------------------------------------------------
    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        model = build_model()
        return params_to_numpy(model)

    # ------------------------------------------------------------------
    def fit(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[List[np.ndarray], int, Dict]:
        model = build_model()
        numpy_to_params(model, parameters)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)

        log.info("%s: esperando lock de GPU...", self.node_id)
        with FileLock(str(GPU_LOCK)):
            log.info("%s: lock de GPU adquirido, moviendo modelo a %s.", self.node_id, self.device)
            model.to(self.device)
            model.train()
            total_loss = 0.0
            n_batches  = 0

            for _ in range(LOCAL_EPOCHS):
                for imgs, labels in self.train_loader:
                    imgs, labels = imgs.to(self.device), labels.to(self.device)
                    optimizer.zero_grad()
                    loss = self.criterion(model(imgs), labels)
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    n_batches  += 1

            avg_loss = total_loss / max(n_batches, 1)
            updated_params = params_to_numpy(model)  # pesos a CPU antes de soltar
            model.cpu()
            torch.cuda.empty_cache()
            log.info("%s: entrenamiento OK | loss=%.4f | lock liberado.", self.node_id, avg_loss)

        return updated_params, len(self.train_loader.dataset), {"loss": avg_loss}

    # ------------------------------------------------------------------
    def evaluate(
        self, parameters: List[np.ndarray], config: Dict
    ) -> Tuple[float, int, Dict]:
        model = build_model()
        numpy_to_params(model, parameters)

        with FileLock(str(GPU_LOCK)):
            model.to(self.device)
            model.eval()
            total_loss = 0.0
            n_batches  = 0
            with torch.no_grad():
                for imgs, labels in self.val_loader:
                    imgs, labels = imgs.to(self.device), labels.to(self.device)
                    total_loss += self.criterion(model(imgs), labels).item()
                    n_batches  += 1
            model.cpu()
            torch.cuda.empty_cache()

        avg_loss = total_loss / max(n_batches, 1)
        log.info("%s: evaluate | loss=%.4f", self.node_id, avg_loss)
        return avg_loss, len(self.val_loader.dataset), {"loss": avg_loss}


def load_certs() -> Tuple[bytes, bytes, bytes]:
    node_id = os.environ.get("NODE_ID", "node_1")
    ca   = (CERTS_DIR / "ca.crt").read_bytes()
    cert = (CERTS_DIR / f"{node_id}.crt").read_bytes()
    key  = (CERTS_DIR / f"{node_id}.key").read_bytes()
    return ca, cert, key


def main(node_id: str, server_host: str, server_port: int) -> None:
    ca, cert, key = load_certs()
    client = FederatedClient(node_id)
    log.info("%s: conectando a %s:%d con mTLS.", node_id, server_host, server_port)
    fl.client.start_client(
        server_address=f"{server_host}:{server_port}",
        client=client.to_client(),
        root_certificates=ca,
        certificate_chain=cert,
        private_key=key,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nodo Flower con GPU lock y mTLS")
    parser.add_argument("--node-id",     type=str, default=os.environ.get("NODE_ID", "node_1"))
    parser.add_argument("--server-host", type=str, default=os.environ.get("SERVER_HOST", "localhost"))
    parser.add_argument("--server-port", type=int, default=int(os.environ.get("SERVER_PORT", "8080")))
    args = parser.parse_args()
    main(args.node_id, args.server_host, args.server_port)
