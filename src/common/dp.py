"""
Utilidades de Privacidad Diferencial (Opacus) — lado cliente.

Diseno de accounting FEDERADO (decision central, ver acta DP):
  - sigma (noise_multiplier) FIJO para todo el entrenamiento, calculado una vez para
    que el cliente PEOR caso (mayor sample_rate q=B/n -> shard mas chico) llegue al
    presupuesto epsilon en el numero de rondas previsto. NO se usa
    make_private_with_epsilon por ronda (gastaria el presupuesto entero cada ronda).
  - Cada cliente entrena con ese sigma fijo (DP-SGD real) y calcula su epsilon
    ACUMULADA analiticamente: cuenta total = server_round * pasos_por_epoca, con su
    propio q. Reporta epsilon_local; el server toma el max como epsilon del sistema.
  - Modelo de privacidad: sample-level subsampled-Gaussian por cliente (a declarar
    explicito en la memoria por honestidad). epsilon del sistema = max sobre clientes
    (garantia por-muestra peor caso).

IMPORTANTE: importa torch/opacus -> SOLO en imagenes con torch (cliente, evaluador,
scripts). NUNCA en el agregador (imagen sin torch). El agregador recibe epsilon ya
calculada del cliente via las metricas de fit.
"""
from typing import Tuple

from opacus import PrivacyEngine
from opacus.accountants import create_accountant
from opacus.accountants.utils import get_noise_multiplier

# PRV = accountant por default de PrivacyEngine en Opacus 1.6 (mas ajustado que RDP).
# Usar el MISMO en todos lados (sigma, epsilon reportada) para que el epsilon analitico
# coincida con privacy_engine.get_epsilon() y no se sobre-ruidee el modelo.
ACCOUNTANT = "prv"


def steps_por_epoca(n_muestras: int, batch_size: int) -> int:
    """Pasos (optimizer.step) en una epoca con sampling de Opacus ~ ceil(n/B)."""
    return max(1, -(-n_muestras // batch_size))  # ceil division


def cumulative_epsilon(sigma: float, sample_rate: float, total_steps: int,
                       delta: float) -> float:
    """epsilon acumulada para DP-SGD con (sigma, q, T pasos) via el accountant de Opacus
    (PRV). Pasos identicos componen a una sola entrada de T pasos -> equivale a un
    accountant persistido a lo largo de las rondas (verificado vs get_epsilon)."""
    acc = create_accountant(ACCOUNTANT)
    acc.history = [(sigma, sample_rate, int(total_steps))]
    return float(acc.get_epsilon(delta=delta))


def compute_sigma(budget_epsilon: float, delta: float, sample_rate: float,
                  total_steps: int) -> float:
    """sigma tal que (q, T pasos) alcanza budget_epsilon bajo el MISMO accountant (PRV)."""
    return float(get_noise_multiplier(
        target_epsilon=budget_epsilon, target_delta=delta,
        sample_rate=sample_rate, steps=int(total_steps), accountant=ACCOUNTANT,
    ))


def set_finetune_scope(model) -> int:
    """DP transfer learning (Tramer & Boneh 2021, De 2022): congela el backbone
    (convs ImageNet) y deja entrenable SOLO la cabeza (fc) + los parametros affine de
    GroupNorm. Reduce d de 11.2M a ~20k -> el ruido DP (~sqrt(d)) pasa a regimen
    aprendible. Devuelve el numero de parametros entrenables. Llamar ANTES de make_private.

    Importante: usar el MISMO scope en la condicion sin-DP (baseline de capacidad
    reducida) para que la comparacion aisle el costo de la privacidad."""
    import torch.nn as nn
    for p in model.parameters():
        p.requires_grad = False
    trainable = 0
    for m in model.modules():
        if isinstance(m, nn.GroupNorm):
            for p in m.parameters():
                p.requires_grad = True
                trainable += p.numel()
    fc = getattr(model, "fc", None)
    if fc is not None:
        for p in fc.parameters():
            p.requires_grad = True
            trainable += p.numel()
    return trainable


def make_private(model, optimizer, data_loader, sigma: float, max_grad_norm: float):
    """Envuelve modelo/optimizador/loader con DP-SGD de sigma fijo. Devuelve
    (model, optimizer, data_loader, privacy_engine). Entrenar bajo BatchMemoryManager."""
    pe = PrivacyEngine()
    model, optimizer, data_loader = pe.make_private(
        module=model, optimizer=optimizer, data_loader=data_loader,
        noise_multiplier=sigma, max_grad_norm=max_grad_norm,
    )
    return model, optimizer, data_loader, pe
