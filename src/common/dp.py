"""
Privacidad diferencial del lado del nodo, con Opacus.

Sigma es el mismo en todas las rondas: se elige para que el nodo que más
privacidad gasta llegue al presupuesto ε justo en la última. No uso
make_private_with_epsilon por ronda porque gastaría el presupuesto entero en cada
una. Cada nodo informa su ε acumulado y el agregador se queda con el máximo.

Importa torch y opacus, por eso el agregador no lo usa.
"""
from typing import Tuple

from opacus import PrivacyEngine
from opacus.accountants import create_accountant
from opacus.accountants.utils import get_noise_multiplier

# PRV es el accountant por defecto de Opacus 1.6 y es más ajustado que RDP. Uso el
# mismo para calcular sigma y para informar ε, así coincide con
# privacy_engine.get_epsilon() y no se agrega más ruido del necesario.
ACCOUNTANT = "prv"


def steps_por_epoca(n_muestras: int, batch_size: int) -> int:
    """Pasos (optimizer.step) en una epoca con sampling de Opacus ~ ceil(n/B)."""
    return max(1, -(-n_muestras // batch_size))  # ceil division


def cumulative_epsilon(sigma: float, sample_rate: float, total_steps: int,
                       delta: float) -> float:
    """ε acumulado de DP-SGD para (sigma, q, T pasos) con el accountant PRV. Como
    todos los pasos son iguales, entran como una sola entrada de T pasos; da lo
    mismo que un accountant que se va actualizando ronda a ronda."""
    acc = create_accountant(ACCOUNTANT)
    acc.history = [(sigma, sample_rate, int(total_steps))]
    return float(acc.get_epsilon(delta=delta))


def compute_sigma(budget_epsilon: float, delta: float, sample_rate: float,
                  total_steps: int) -> float:
    """Sigma con el que (q, T pasos) llega a budget_epsilon, con el mismo accountant."""
    return float(get_noise_multiplier(
        target_epsilon=budget_epsilon, target_delta=delta,
        sample_rate=sample_rate, steps=int(total_steps), accountant=ACCOUNTANT,
    ))


def compute_sigma_federado(shard_sizes: dict, budget_epsilon: float, delta: float,
                           rounds: int, batch_size: int) -> float:
    """Sigma con el que el nodo que más gasta llega a budget_epsilon en `rounds`
    rondas, por búsqueda binaria. Todos los nodos parten del mismo manifest y el
    cálculo es determinista, así que obtienen el mismo sigma sin comunicarse.
    scripts/compute_sigma.py usa esta misma función.

    shard_sizes: {node_id: n_train} de los nodos que entrenan."""
    info = {
        n: (batch_size / sz, steps_por_epoca(sz, batch_size) * rounds)
        for n, sz in shard_sizes.items()
    }

    def max_eps(sigma: float) -> float:
        return max(cumulative_epsilon(sigma, q, total_steps, delta)
                   for q, total_steps in info.values())

    lo, hi = 0.3, 10.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if max_eps(mid) > budget_epsilon:
            lo = mid
        else:
            hi = mid
    return hi


def set_finetune_scope(model) -> int:
    """DP transfer learning: congela el backbone preentrenado y deja entrenables solo
    la capa fc y los parámetros afines de GroupNorm, unos 17 mil de 11,2 millones. El
    ruido de DP crece con la cantidad de parámetros, y con el modelo completo no
    aprendía. Llamar antes de make_private. Devuelve la cantidad de parámetros
    entrenables.

    Para comparar con una corrida sin DP hay que usar el mismo alcance, así la
    diferencia se debe solo a la privacidad."""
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
