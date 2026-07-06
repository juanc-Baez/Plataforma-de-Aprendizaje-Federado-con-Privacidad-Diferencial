"""
Tests del accounting de privacidad diferencial (dp.py). Verifican el invariante
del que dependen los resultados del Anexo B: el ε analítico que el cliente reporta
(`cumulative_epsilon`) coincide con el del accountant de Opacus, y `compute_sigma`
es su inversa (dado un presupuesto, el σ que devuelve alcanza ese ε).

No requieren GPU: PRVAccountant / get_noise_multiplier son cálculo en CPU.
"""
import pytest

from src.common.dp import (ACCOUNTANT, compute_sigma, compute_sigma_federado,
                           cumulative_epsilon, steps_por_epoca)


def test_steps_por_epoca_es_ceil():
    assert steps_por_epoca(100, 32) == 4      # ceil(100/32)
    assert steps_por_epoca(64, 64) == 1
    assert steps_por_epoca(0, 32) == 1        # mínimo 1


def test_cumulative_epsilon_coincide_con_accountant_opacus():
    """cumulative_epsilon debe dar lo mismo que un PRVAccountant poblado a mano."""
    from opacus.accountants import create_accountant
    sigma, q, steps, delta = 1.2259, 0.05, 300, 1e-5
    eps_ours = cumulative_epsilon(sigma, q, steps, delta)
    acc = create_accountant(ACCOUNTANT)
    acc.history = [(sigma, q, steps)]
    eps_ref = acc.get_epsilon(delta=delta)
    assert eps_ours == pytest.approx(eps_ref, rel=1e-9)


def test_compute_sigma_es_inversa_de_cumulative_epsilon():
    """El σ que devuelve compute_sigma, aplicado en cumulative_epsilon, alcanza el
    presupuesto objetivo (dentro de la tolerancia del solver de Opacus)."""
    budget, delta, q, steps = 8.0, 1e-5, 0.05, 300
    sigma = compute_sigma(budget, delta, q, steps)
    eps = cumulative_epsilon(sigma, q, steps, delta)
    assert eps == pytest.approx(budget, abs=0.15)
    assert eps <= budget + 0.05   # nunca excede el presupuesto de forma relevante


def test_epsilon_crece_con_mas_pasos():
    """Más pasos con el mismo σ ⇒ más presupuesto consumido (monotonía)."""
    q, delta, sigma = 0.05, 1e-5, 1.2
    e1 = cumulative_epsilon(sigma, q, 100, delta)
    e2 = cumulative_epsilon(sigma, q, 300, delta)
    assert e2 > e1


def test_compute_sigma_federado_respeta_presupuesto_del_peor_caso():
    """El sigma devuelto debe hacer que NINGÚN cliente supere el presupuesto, y que
    el peor caso (shard más chico -> mayor q) quede cerca del límite (ajustado)."""
    shard_sizes = {"node_1": 9171, "node_2": 3000, "node_3": 6004}
    budget, delta, rounds, batch = 8.0, 1e-5, 30, 64
    sigma = compute_sigma_federado(shard_sizes, budget, delta, rounds, batch)

    epsilons = {}
    for n, sz in shard_sizes.items():
        q = batch / sz
        steps = steps_por_epoca(sz, batch) * rounds
        epsilons[n] = cumulative_epsilon(sigma, q, steps, delta)

    assert all(e <= budget + 0.05 for e in epsilons.values())
    peor = max(epsilons, key=epsilons.get)
    assert epsilons[peor] == pytest.approx(budget, abs=0.15)
    # node_2 es el shard mas chico (mayor q) -> debería ser el peor caso.
    assert peor == "node_2"


def test_compute_sigma_federado_coincide_con_calculo_manual_single_shard():
    """Con un solo shard, compute_sigma_federado debe coincidir con compute_sigma
    (mismo problema, sin selección de peor caso)."""
    n, budget, delta, rounds, batch = 5000, 8.0, 1e-5, 20, 64
    sigma_federado = compute_sigma_federado({"node_1": n}, budget, delta, rounds, batch)
    steps = steps_por_epoca(n, batch) * rounds
    sigma_manual = compute_sigma(budget, delta, batch / n, steps)
    assert sigma_federado == pytest.approx(sigma_manual, abs=0.01)


def test_compute_sigma_federado_mas_rondas_exige_mas_ruido():
    """Para el mismo presupuesto, mas rondas (mas pasos) -> sigma mayor (mas ruido)."""
    shard_sizes = {"node_1": 9171, "node_2": 3000, "node_3": 6004}
    sigma_10 = compute_sigma_federado(shard_sizes, 8.0, 1e-5, 10, 64)
    sigma_30 = compute_sigma_federado(shard_sizes, 8.0, 1e-5, 30, 64)
    assert sigma_30 > sigma_10


def test_compute_sigma_federado_determinista():
    """Todos los nodos leen el MISMO manifest -> deben derivar el MISMO sigma sin
    coordinacion de red (invariante clave del diseño de accounting federado)."""
    shard_sizes = {"node_1": 9171, "node_2": 3000, "node_3": 6004}
    s1 = compute_sigma_federado(shard_sizes, 8.0, 1e-5, 30, 64)
    s2 = compute_sigma_federado(dict(shard_sizes), 8.0, 1e-5, 30, 64)
    assert s1 == s2
