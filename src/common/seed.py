"""
Fijado de semillas para reproducibilidad (Acta de Baseline §1.1).

Sin esto, dos corridas del mismo codigo difieren por ruido de inicializacion y la
diferencia DP vs no-DP deja de ser atribuible a la privacidad. Llamar set_seeds()
al ARRANQUE de todo proceso que entrene o evalue (cliente y evaluador), ANTES de
construir el modelo o los DataLoaders.

NOTA: este modulo importa torch -> usarlo solo en procesos que ya tienen torch
(imagen del cliente/evaluador). El agregador (FedAvg) no entrena y NO debe
importarlo (su imagen no trae torch).
"""
import os
import random

import numpy as np
import torch

DEFAULT_SEED = 42


def set_seeds(seed: int = DEFAULT_SEED) -> None:
    """Fija las semillas de Python, NumPy y PyTorch (CPU y CUDA) + cuDNN determinista."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Determinismo de cuDNN: reproducible a costa de algo de velocidad (correcto para baseline).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """worker_init_fn para DataLoader con num_workers>0: re-siembra cada worker."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
