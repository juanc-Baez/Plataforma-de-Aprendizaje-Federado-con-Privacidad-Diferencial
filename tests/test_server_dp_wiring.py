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
    assert set(cfg) == {"server_round", "total_rounds", "batch_size", "learning_rate",
                        "local_epochs"}


def test_build_strategy_manda_lote_y_lr_del_experimento():
    """Regresión: el lote y el LR elegidos en el panel (experiments.hiperparametros)
    deben viajar a los nodos en el fit_config. Antes los nodos usaban siempre
    TFG_BATCH_SIZE del entorno (64) e ignoraban el panel, con DP mucho más ruidoso."""
    repo, registry = _repo_and_registry()
    run_id = repo.guardar_experimento(
        nombre="exp-lote",
        hiperparametros={"num_rounds": 30, "dp_enabled": True, "batch_size": 256,
                         "learning_rate": 2e-3, "local_epochs": 2},
        presupuesto_epsilon=8.0,
    )
    exp = repo.obtener_experimento(run_id)
    strategy = build_strategy(repo, registry, run_id, min_clients=3, total_rounds=30, exp=exp)

    cfg = strategy.on_fit_config_fn(1)
    assert cfg["batch_size"] == 256
    assert cfg["learning_rate"] == 2e-3
    assert cfg["local_epochs"] == 2


def test_lr_del_cliente_parte_del_lr_del_experimento():
    """El schedule coseno del nodo arranca en el LR que manda el agregador."""
    from src.client.client import FederatedClient
    lr = FederatedClient._lr_for_round({"learning_rate": 2e-3, "server_round": 1,
                                         "total_rounds": 30})
    assert lr == 2e-3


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


# ---------------------------------------------------------------------------
# Selección de nodos del experimento (panel -> agregador)
# ---------------------------------------------------------------------------
class _FakeProxy:
    """ClientProxy mínimo: cid efímero + node_id vía get_properties."""
    def __init__(self, cid, node_id):
        self.cid, self.node_id = cid, node_id

    def get_properties(self, ins, timeout, group_id):
        from flwr.common import Code, GetPropertiesRes, Status
        return GetPropertiesRes(status=Status(Code.OK, ""), properties={"node_id": self.node_id})


class _FakeManager:
    def __init__(self, proxies):
        self.proxies = {p.cid: p for p in proxies}

    def all(self):
        return self.proxies

    def num_available(self):
        return len(self.proxies)

    def wait_for(self, num_clients, timeout):
        return False


def _strategy_con_nodos(nodos):
    repo, registry = _repo_and_registry()
    run_id = repo.guardar_experimento(
        nombre="exp-sel", hiperparametros={"num_rounds": 5, "dp_enabled": True, "nodos": nodos},
        presupuesto_epsilon=8.0)
    exp = repo.obtener_experimento(run_id)
    return build_strategy(repo, registry, run_id, min_clients=3, total_rounds=5, exp=exp)


def test_agregador_entrena_solo_con_los_nodos_elegidos():
    """Con 4 nodos conectados y 2 elegidos en el panel, la ronda se reparte solo a
    esos 2; el resto queda conectado pero ocioso."""
    strategy = _strategy_con_nodos(["node_1", "node_3"])
    cm = _FakeManager([_FakeProxy(f"c{i}", f"node_{i}") for i in (1, 2, 3, 4)])
    params = ndarrays_to_parameters([np.zeros(2)])

    fit = strategy.configure_fit(1, params, cm)
    assert sorted(c.node_id for c, _ in fit) == ["node_1", "node_3"]
    assert fit[0][1].config["nodos"] == "node_1,node_3"   # para el sigma del cliente
    ev = strategy.configure_evaluate(1, params, cm)
    assert sorted(c.node_id for c, _ in ev) == ["node_1", "node_3"]


def test_agregador_espera_a_un_nodo_elegido_que_no_esta_conectado():
    """Si falta un nodo elegido, no arranca la ronda con los que hay: espera. Al pedir
    la detención desde el panel, deja de esperar y no reparte trabajo."""
    strategy = _strategy_con_nodos(["node_1", "node_4"])
    cm = _FakeManager([_FakeProxy("c1", "node_1"), _FakeProxy("c2", "node_2")])
    llamadas = {"n": 0}

    def wait_for(num_clients, timeout):
        llamadas["n"] += 1
        if llamadas["n"] == 2:                  # el operador detiene mientras espera
            strategy.repo.solicitar_detencion(strategy.run_id)
        return False
    cm.wait_for = wait_for

    fit = strategy.configure_fit(1, ndarrays_to_parameters([np.zeros(2)]), cm)
    assert fit == []
    assert llamadas["n"] >= 2


def test_sigma_del_cliente_usa_solo_los_shards_del_experimento():
    """El peor caso para sigma se busca entre los nodos que entrenan: sin node_2 (el
    shard más chico) el sigma baja."""
    from src.client.client import _shards_del_experimento, _manifest_train_sizes
    todos = _manifest_train_sizes()
    sel = _shards_del_experimento({"nodos": "node_1,node_3"})
    assert set(sel) == {"node_1", "node_3"}
    assert sel["node_1"] == todos["node_1"]
    assert _shards_del_experimento({}) == todos          # sin selección: todos
