"""
Agregador Flower — FedAvg + persistencia auditable (HU-004 + HU-006).

Mapea a la clase `Aggregator` del diagrama de clases: coordina rondas FedAvg
(`agregar_fedavg`), y al cerrar cada ronda (`finalizar_ronda`) persiste las
metricas via `MetricsRepository` (relacion `Aggregator ..> MetricsRepository`).
El padron de nodos se siembra con `NodeRegistry` (HU-002 parcial).

Ciclo de vida del experimento (EXPERIMENTS.estado):
  - lee la config con get_latest_configured() (la deja el form HU-001; si no hay,
    crea una por defecto para poder correr end-to-end).
  - iniciar_experimento() -> en_curso al arrancar.
  - finalizar_experimento() -> completado al agotar las rondas.
  - detener_experimento(..., fallido) si la federacion aborta.

Seguridad (Camino A): el agregador corre gRPC EN CLARO en la red interna. El mTLS
X.509 lo termina el sidecar nginx `aggregator_proxy` (ssl_verify_client on). Ver
docker/nginx/aggregator_proxy.conf.

Estado de los campos por ronda en esta etapa:
  - loss_global + metricas por nodo (loss_local, num_samples, participated): SI.
  - auc_global / accuracy_global: las completa `ModelEvaluator` (HU-011 / Sprint 3).
  - epsilon_acumulado: lo completa el accountant de Opacus (HU-005 / Sprint 2).

Uso (dentro del contenedor o directo):
    python -m src.server.server --rounds 2 --min-clients 3 --port 9092
"""
import argparse
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import numpy as np
from flwr.common import Metrics, parameters_to_ndarrays

from src.common import config, db
from src.common.db import MetricsRepository
from src.server.node_registry import NodeRegistry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SERVER] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """
    Agrega metricas de los clientes ponderando por cantidad de ejemplos. Ignora
    valores no numericos (p. ej. 'node_id', que el cliente reporta como string).
    """
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {}
    agg: Dict[str, float] = {}
    for n, m in metrics:
        for k, v in m.items():
            if isinstance(v, (int, float)):
                agg[k] = agg.get(k, 0.0) + (n / total) * float(v)
    return agg


class Aggregator(fl.server.strategy.FedAvg):
    """
    Estrategia FedAvg que persiste cada ronda (clase `Aggregator` del diagrama).
    Al cerrar `aggregate_fit` (agregar_fedavg) guarda la ronda de forma atomica
    via MetricsRepository, incluyendo el detalle por nodo y los nodos que NO
    participaron (participated=0, HU-009 AC3).
    """

    def __init__(self, repo: MetricsRepository, registry: NodeRegistry,
                 run_id: str, **kwargs):
        super().__init__(**kwargs)
        self.repo = repo
        self.registry = registry
        self.run_id = run_id
        self.latest_parameters = None  # modelo global final (para el ModelEvaluator)
        # DP: tracking del presupuesto epsilon (lo reportan los clientes via metrics).
        self.epsilon_acumulado = None
        self.budget_exceeded = False
        self.noise_multiplier_persistido = False

    def aggregate_fit(self, server_round, results, failures):
        if failures:
            log.warning("Ronda %d: %d clientes fallaron.", server_round, len(failures))
        log.info("Ronda %d: agregando pesos de %d clientes.", server_round, len(results))
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None and aggregated[0] is not None:
            self.latest_parameters = aggregated[0]  # ultima ronda = modelo final

        # Detalle por nodo (los que SI participaron en esta ronda).
        node_metrics: List[Dict] = []
        losses: List[Tuple[int, float]] = []
        eps_locales: List[float] = []
        for client_proxy, fit_res in results:
            m = fit_res.metrics or {}
            node_id = str(m.get("node_id", client_proxy.cid))
            self.registry.ensure_registered(node_id)  # defensa FK
            loss_local = float(m["loss"]) if "loss" in m else None
            eps_local = float(m["epsilon_local"]) if "epsilon_local" in m else None
            num = int(fit_res.num_examples)
            node_metrics.append({
                "node_id": node_id, "loss_local": loss_local,
                "epsilon_local": eps_local,
                "num_samples": num, "participated": 1,
            })
            if loss_local is not None:
                losses.append((num, loss_local))
            if eps_local is not None:
                eps_locales.append(eps_local)

        # epsilon del SISTEMA = max sobre clientes (garantia por-muestra peor caso).
        epsilon_acumulado = max(eps_locales) if eps_locales else None
        if epsilon_acumulado is not None:
            self.epsilon_acumulado = epsilon_acumulado
            if not self.noise_multiplier_persistido:
                db.set_noise_multiplier(self.run_id, config.DP_SIGMA)
                self.noise_multiplier_persistido = True
            # Tolerancia 0.05: sigma se calibra para que eps llegue AL presupuesto en la
            # ultima ronda, pero el accountant queda marginalmente por debajo del objetivo
            # (p.ej. 7.996) por el redondeo del tamano de shard (n_train = n - int(0.1n)).
            # Se considera el presupuesto alcanzado dentro de esa tolerancia (eps <= budget).
            if epsilon_acumulado >= config.PRESUPUESTO_EPS - 0.05:
                self.budget_exceeded = True

        # Nodos del padron que NO participaron esta ronda (HU-009 AC3, sin interpolar).
        presentes = {nm["node_id"] for nm in node_metrics}
        for nodo in self.repo.listar_nodos():
            if nodo["node_id"] not in presentes:
                node_metrics.append({"node_id": nodo["node_id"], "participated": 0})

        # Perdida global = promedio ponderado de las perdidas locales (FedAvg).
        tot = sum(n for n, _ in losses)
        loss_global = sum(n * l for n, l in losses) / tot if tot else None

        try:
            self.repo.guardar_ronda(
                self.run_id, server_round,
                auc_global=None, accuracy_global=None,
                loss_global=loss_global, epsilon_acumulado=epsilon_acumulado,
                node_metrics=node_metrics,
            )
            log.info("Ronda %d persistida | loss_global=%s | eps=%s | nodos=%d",
                     server_round,
                     f"{loss_global:.4f}" if loss_global is not None else "n/a",
                     f"{epsilon_acumulado:.3f}" if epsilon_acumulado is not None else "n/a",
                     len(node_metrics))
        except Exception as exc:  # HU-006 AC4: rollback ya ocurrio; marcar fallida
            log.error("Ronda %d: fallo de persistencia (%s). Marcando fallida.",
                      server_round, exc)
            self.repo.marcar_ronda_fallida(self.run_id, server_round)

        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        if aggregated:
            loss, metrics = aggregated
            auc = metrics.get("auc")
            acc = metrics.get("accuracy")
            # Rellena auc_global/accuracy_global de la ronda (HU-007/008, curva del panel).
            self.repo.actualizar_eval_ronda(self.run_id, server_round, auc, acc)
            log.info("Ronda %d: eval loss=%.4f | AUC_val=%s | acc=%s", server_round, loss,
                     f"{auc:.4f}" if auc is not None else "n/a",
                     f"{acc:.4f}" if acc is not None else "n/a")
        return aggregated


def build_strategy(repo: MetricsRepository, registry: NodeRegistry,
                   run_id: str, min_clients: int, total_rounds: int) -> fl.server.strategy.Strategy:
    def fit_config(server_round: int) -> Dict:
        # Manda la ronda + el total al cliente para su schedule de LR (cosine decay).
        c = {"server_round": server_round, "total_rounds": total_rounds}
        if config.DP_ENABLED:
            # sigma FIJO para que TODOS los clientes usen el mismo (accounting coherente).
            c.update({"noise_multiplier": config.DP_SIGMA,
                      "max_grad_norm": config.MAX_GRAD_NORM,
                      "delta": config.TARGET_DELTA})
        return c

    return Aggregator(
        repo=repo, registry=registry, run_id=run_id,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        on_fit_config_fn=fit_config,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )


def _resolver_experimento(repo: MetricsRepository, rounds_cli: int) -> Tuple[str, int]:
    """
    Toma el experimento 'configurado' mas reciente (lo deja el form HU-001). Si no
    hay ninguno, crea uno por defecto para poder correr end-to-end sin el form.
    Devuelve (run_id, num_rounds).
    """
    exp = db.get_latest_configured()
    if exp is None:
        hp = {"num_rounds": rounds_cli, **config.training_hyperparams()}
        nombre = "Federado FedAvg (autogenerado)"
        budget = 10.0
        if config.DP_ENABLED:
            hp.update(config.dp_hyperparams())
            nombre = "Federado FedAvg + DP (autogenerado)"
            budget = config.PRESUPUESTO_EPS
        run_id = repo.guardar_experimento(
            nombre=nombre, hiperparametros=hp, presupuesto_epsilon=budget,
        )
        log.info("Sin experimento configurado; creado '%s' por defecto%s.", run_id,
                 " (DP)" if config.DP_ENABLED else "")
        exp = repo.obtener_experimento(run_id)
    run_id = exp["run_id"]
    rounds = int(exp["hiperparametros"].get("num_rounds", rounds_cli))
    return run_id, rounds


def main(rounds: int, min_clients: int, host: str, port: int) -> None:
    repo = MetricsRepository()  # init_db() idempotente

    run_id, rounds = _resolver_experimento(repo, rounds)

    # NodeRegistry: sembrar el padron del consorcio desde los certs (HU-002 parcial).
    registry = NodeRegistry(repo)
    certs_dir = Path(os.environ.get("TFG_CERTS_DIR", "/app/certs"))
    if certs_dir.exists():
        n = registry.seed_from_certs(certs_dir)
        log.info("NodeRegistry: %d nodos en el padron (desde %s).", n, certs_dir)
    else:
        log.warning("Certs no encontrados en %s; los nodos se registran lazy.", certs_dir)

    db.iniciar_experimento(run_id)
    log.info("Experimento '%s' -> en_curso | rondas=%d | min_clientes=%d | gRPC %s:%d",
             run_id, rounds, min_clients, host, port)

    strategy = build_strategy(repo, registry, run_id, min_clients, rounds)
    try:
        fl.server.start_server(
            server_address=f"{host}:{port}",
            config=fl.server.ServerConfig(num_rounds=rounds),
            strategy=strategy,
        )
    except Exception as exc:
        log.error("Federacion abortada: %s", exc)
        db.detener_experimento(run_id, f"error: {exc}", estado=db.ESTADO_FALLIDO)
        raise

    _guardar_modelo_final(strategy, run_id)
    if getattr(strategy, "budget_exceeded", False):
        eps = strategy.epsilon_acumulado
        motivo = f"presupuesto epsilon agotado (eps={eps:.3f} >= {config.PRESUPUESTO_EPS})"
        db.detener_experimento(run_id, motivo, estado=db.ESTADO_DETENIDO_PRIVACIDAD)
        log.info("Federacion detenida por presupuesto epsilon (eps=%.3f >= %.1f). "
                 "Experimento '%s' -> detenido_privacidad.", eps, config.PRESUPUESTO_EPS, run_id)
    else:
        db.finalizar_experimento(run_id)
        log.info("Federacion completada en %d rondas. Experimento '%s' -> completado.",
                 rounds, run_id)


def _guardar_modelo_final(strategy, run_id: str) -> None:
    """
    Guarda el modelo global final como .npz en el volumen de modelos, para que el
    ModelEvaluator (imagen del cliente, con torch) lo levante y evalue sobre el test.
    El agregador no tiene torch; serializa los ndarrays de Flower directo.
    """
    params = getattr(strategy, "latest_parameters", None)
    if params is None:
        log.warning("Sin parametros finales para guardar (¿0 rondas exitosas?).")
        return
    arrays = parameters_to_ndarrays(params)
    models_dir = Path(os.environ.get("TFG_MODELS_DIR", "/app/models"))
    models_dir.mkdir(parents=True, exist_ok=True)
    npz_path = models_dir / f"{run_id}_params.npz"
    np.savez(npz_path, **{f"p{i:05d}": a for i, a in enumerate(arrays)})
    log.info("Modelo global final guardado: %s (%d tensores).", npz_path, len(arrays))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agregador Flower con FedAvg + persistencia")
    parser.add_argument("--rounds",      type=int, default=2,          help="Rondas (fallback si no hay config)")
    parser.add_argument("--min-clients", type=int, default=3,          help="Minimo de nodos requeridos")
    parser.add_argument("--host",        type=str, default="0.0.0.0",  help="Interfaz de escucha")
    parser.add_argument("--port",        type=int, default=9092,       help="Puerto gRPC interno")
    args = parser.parse_args()
    main(args.rounds, args.min_clients, args.host, args.port)
