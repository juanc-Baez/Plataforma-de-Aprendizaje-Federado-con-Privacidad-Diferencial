"""
Tests del wiring DP en el agregador (server.py). Verifican que `build_strategy`
lee dp_enabled/presupuesto_epsilon/delta/max_grad_norm del EXPERIMENTO (columna
presupuesto_epsilon + hiperparametros JSON), no de variables de entorno globales
(config.DP_ENABLED/DP_SIGMA/PRESUPUESTO_EPS) — bug corregido: antes, el checkbox
"Habilitar privacidad diferencial" del panel se persistía en la base pero nunca
llegaba al runtime del entrenamiento.

No requieren GPU ni Flower corriendo: FedAvg se instancia pero nunca arranca un
servidor real; solo se inspecciona la config que produciría para cada ronda.
"""
import numpy as np
from flwr.common import ndarrays_to_parameters

from src.common.db import MetricsRepository
from src.server.node_registry import NodeRegistry
from src.server.server import Aggregator, build_strategy


def _repo_and_registry():
    repo = MetricsRepository()
    return repo, NodeRegistry(repo)


def test_build_strategy_activa_dp_segun_el_experimento():
    """Un experimento creado con dp_enabled=True + presupuesto_epsilon=8.0 (como lo
    hace vista_configurar en el panel) debe producir un fit_config con DP activo,
    sin depender de TFG_DP/TFG_DP_SIGMA en el entorno."""
    repo, registry = _repo_and_registry()
    run_id = repo.guardar_experimento(
        nombre="exp-dp",
        hiperparametros={"num_rounds": 30, "dp_enabled": True, "max_grad_norm": 1.0,
                         "delta": 1e-5},
        presupuesto_epsilon=8.0,
    )
    exp = repo.obtener_experimento(run_id)
    strategy = build_strategy(repo, registry, run_id, min_clients=3, total_rounds=30, exp=exp)

    cfg = strategy.on_fit_config_fn(1)
    assert cfg["dp_enabled"] is True
    assert cfg["presupuesto_epsilon"] == 8.0
    assert cfg["max_grad_norm"] == 1.0
    assert cfg["delta"] == 1e-5
    assert cfg["noise_multiplier"] == 0.0   # sin override -> el cliente lo deriva solo
    assert isinstance(strategy, Aggregator)
    assert strategy.presupuesto_epsilon == 8.0


def test_build_strategy_sin_dp_no_manda_config_dp():
    """Un experimento con dp_enabled=False (checkbox desmarcado en el panel) NO debe
    incluir campos de DP en el fit_config, sin importar presupuesto_epsilon."""
    repo, registry = _repo_and_registry()
    run_id = repo.guardar_experimento(
        nombre="exp-sin-dp",
        hiperparametros={"num_rounds": 10, "dp_enabled": False},
        presupuesto_epsilon=10.0,
    )
    exp = repo.obtener_experimento(run_id)
    strategy = build_strategy(repo, registry, run_id, min_clients=3, total_rounds=10, exp=exp)

    cfg = strategy.on_fit_config_fn(1)
    assert "dp_enabled" not in cfg
    assert "noise_multiplier" not in cfg
    assert set(cfg) == {"server_round", "total_rounds"}


def test_build_strategy_respeta_override_manual_de_sigma():
    """Si hiperparametros trae un noise_multiplier > 0 (override manual, p.ej. para
    reproducir un sigma conocido de la Acta con TFG_DP_SIGMA), se reenvía tal cual
    en vez de señalizar auto-cómputo (0.0)."""
    repo, registry = _repo_and_registry()
    run_id = repo.guardar_experimento(
        nombre="exp-sigma-fijo",
        hiperparametros={"num_rounds": 30, "dp_enabled": True, "noise_multiplier": 1.2259},
        presupuesto_epsilon=8.0,
    )
    exp = repo.obtener_experimento(run_id)
    strategy = build_strategy(repo, registry, run_id, min_clients=3, total_rounds=30, exp=exp)

    cfg = strategy.on_fit_config_fn(1)
    assert cfg["noise_multiplier"] == 1.2259


def test_aggregator_corta_por_presupuesto_del_experimento_no_global():
    """El corte por presupuesto usa self.presupuesto_epsilon (del experimento), NO
    config.PRESUPUESTO_EPS (env var). Simula la llegada de epsilon_local reportado
    por un cliente y verifica que el corte dispare al presupuesto CORRECTO."""
    repo, registry = _repo_and_registry()
    run_id = repo.guardar_experimento(
        nombre="exp-budget-bajo",
        hiperparametros={"num_rounds": 30, "dp_enabled": True},
        presupuesto_epsilon=2.0,   # bien por debajo del default global (8.0)
    )
    repo.registrar_nodo("node_1", "SHA256:aa")
    repo.iniciar(run_id)
    exp = repo.obtener_experimento(run_id)
    strategy = build_strategy(repo, registry, run_id, min_clients=1, total_rounds=30, exp=exp)

    assert strategy.presupuesto_epsilon == 2.0
    assert strategy.budget_exceeded is False

    class _FitRes:
        def __init__(self, metrics, num_examples):
            self.metrics = metrics
            self.num_examples = num_examples
            self.parameters = ndarrays_to_parameters([np.array([1.0, 2.0])])

    class _ClientProxy:
        cid = "c1"

    results = [(_ClientProxy(), _FitRes(
        {"node_id": "node_1", "loss": 0.3, "epsilon_local": 2.05, "sigma": 0.9}, 100))]
    strategy.aggregate_fit(1, results, [])

    assert strategy.budget_exceeded is True   # 2.05 >= 2.0 - 0.05
    assert repo.obtener_experimento(run_id)["noise_multiplier"] == 0.9
