"""
Utilidades torch compartidas entre el cliente y el evaluador (evita duplicar
get_device / conversión de parámetros en dos módulos).

Importa torch -> SOLO usar en imágenes con torch (cliente, evaluador, scripts).
NUNCA en el agregador (imagen sin torch).
"""
import logging
from typing import List

import numpy as np
import torch
import torch.nn as nn

log = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Device de cómputo. Avisa si CUDA no está disponible (atrapa la build CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    log.warning("CUDA no disponible — usando CPU (lento).")
    return torch.device("cpu")


def params_to_numpy(model: nn.Module) -> List[np.ndarray]:
    """Parámetros del modelo como lista de ndarrays (orden de model.parameters())."""
    return [p.detach().cpu().numpy() for p in model.parameters()]


def apply_params(model: nn.Module, params: List[np.ndarray]) -> None:
    """Carga una lista de ndarrays en el modelo, en el orden de model.parameters()."""
    for p, arr in zip(model.parameters(), params):
        p.data = torch.tensor(arr, dtype=p.dtype)
