"""
Agregador Flower — coordina el entrenamiento federado (FedAvg) y persiste el
historial de cada ronda.

Coordina las rondas FedAvg y, al cerrar cada una, persiste las metricas via
`MetricsRepository` (global + detalle por nodo). El padron de nodos se siembra
con `NodeRegistry` a partir de los certificados del consorcio.

Ciclo de vida del experimento (EXPERIMENTS.estado):
  - lee la configuracion mas reciente con get_latest_configured() (la deja el
    formulario del panel; si no hay ninguna, crea una por defecto para poder
    correr end-to-end sin el panel).
  - iniciar_experimento() -> en_curso al arrancar.
  - finalizar_experimento() -> completado al agotar las rondas.
  - detener_experimento(..., fallido) si la federacion aborta.

Seguridad: el agregador corre gRPC EN CLARO en la red interna. El mTLS X.509
lo termina el sidecar nginx `aggregator_proxy` (ssl_verify_client on) —
Flower no soporta autenticacion de clientes por certificado, asi que esa
responsabilidad se delega al proxy. Ver docker/nginx/aggregator_proxy.conf.

Campos por ronda que este archivo completa:
  - loss_global + metricas por nodo (loss_local, num_samples, participated).
  - auc_global / accuracy_global: los completa `ModelEvaluator` tras la
    federacion, sobre el test global (mas confiable que el promedio de
    validaciones locales).
  - epsilon_accumulated: lo reportan los clientes cuando el experimento usa
    privacidad diferencial (ver dp.py).

Uso (dentro del contenedor o directo):
    python -m src.server.server --rounds 2 --min-clients 3 --port 9092
"""
import argparse
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
from flwr.common import (EvaluateIns, FitIns, GetPropertiesIns, Metrics,
                         parameters_to_ndarrays)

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
    Estrategia FedAvg que persiste cada ronda. Al cerrar `aggregate_fit` guarda
    la ronda de forma atomica via MetricsRepository, incluyendo el detalle por
    nodo y los nodos que NO participaron (participated=0, sin interpolar).
    """

    def __init__(self, repo: MetricsRepository, registry: NodeRegistry,
                 run_id: str, presupuesto_epsilon: float = 10.0,
                 nodos: Optional[List[str]] = None, **kwargs):
        super().__init__(**kwargs)
        # Nodos que el operador eligio para ESTE experimento. None = todos los
        # conectados (experimentos sin seleccion, p.ej. el modo one-shot por terminal).
        self.nodos = list(nodos) if nodos else None
        self._node_id_por_cid: Dict[str, str] = {}
        self.repo = repo
        self.registry = registry
        self.run_id = run_id
        self.presupuesto_epsilon = presupuesto_epsilon  # del experimento, NO de config global
        self.latest_parameters = None  # modelo global final (para el ModelEvaluator)
        # DP: tracking del presupuesto epsilon (lo reportan los clientes via metrics).
        self.epsilon_accumulated = None
        self.budget_exceeded = False
        self.noise_multiplier_persistido = False
        self._stop_reason = None   # 'presupuesto' (ε) | 'operador' (panel) — unifican el corte

    def _debe_cortar(self) -> bool:
        """Corte de la federacion: presupuesto ε agotado (DP) o detencion pedida
        desde el panel. Las dos causas convergen aca en un unico chequeo."""
        if self.budget_exceeded:
            self._stop_reason = self._stop_reason or "presupuesto"
            return True
        if self.repo.debe_detener(self.run_id):
            self._stop_reason = self._stop_reason or "operador"
            return True
        return False

    def _node_id(self, client) -> Optional[str]:
        """node_id institucional de una conexion Flower (el cid es efimero: cambia en
        cada reconexion). Se pregunta una vez por conexion via get_properties."""
        if client.cid not in self._node_id_por_cid:
            try:
                res = client.get_properties(GetPropertiesIns(config={}), timeout=30,
                                            group_id=None)
                self._node_id_por_cid[client.cid] = str(res.properties.get("node_id", ""))
            except Exception as exc:  # noqa: BLE001 — conexion caida: se reintenta luego
                log.warning("No se pudo identificar al cliente %s: %s", client.cid, exc)
                return None
        return self._node_id_por_cid[client.cid]

    def _clientes_del_experimento(self, client_manager) -> list:
        """Proxies de los nodos elegidos para el experimento. Espera hasta que esten
        TODOS conectados (un nodo conectado pero no elegido queda ocioso). Devuelve []
        si mientras tanto se pide cortar."""
        faltantes_avisados = None
        while True:
            if self._debe_cortar():
                return []
            por_nodo = {}
            for c in list(client_manager.all().values()):
                nid = self._node_id(c)
                if nid in self.nodos:
                    por_nodo[nid] = c
            faltan = [n for n in self.nodos if n not in por_nodo]
            if not faltan:
                return [por_nodo[n] for n in self.nodos]
            if faltan != faltantes_avisados:
                log.info("Esperando que se conecten los nodos del experimento: %s",
                         ", ".join(faltan))
                faltantes_avisados = faltan
            # Despierta ante una conexion nueva o cada 10 s (re-chequea el corte).
            client_manager.wait_for(client_manager.num_available() + 1, timeout=10)

    def configure_fit(self, server_round, parameters, client_manager):
        # Si hay que cortar, no se entrega trabajo a los clientes -> Flower no entrena
        # esa ronda (halt real, mid-run). Sirve para el corte por ε y por operador.
        if self._debe_cortar():
            log.info("Ronda %d: corte por %s -> sin entrenamiento.", server_round, self._stop_reason)
            return []
        if self.nodos is None:
            return super().configure_fit(server_round, parameters, client_manager)
        clientes = self._clientes_del_experimento(client_manager)
        config_fit = self.on_fit_config_fn(server_round) if self.on_fit_config_fn else {}
        fit_ins = FitIns(parameters, config_fit)
        return [(c, fit_ins) for c in clientes]

    def configure_evaluate(self, server_round, parameters, client_manager):
        if self._debe_cortar():
            return []
        if self.nodos is None:
            return super().configure_evaluate(server_round, parameters, client_manager)
        clientes = self._clientes_del_experimento(client_manager)
        config_ev = (self.on_evaluate_config_fn(server_round)
                     if self.on_evaluate_config_fn else {})
        ev_ins = EvaluateIns(parameters, config_ev)
        return [(c, ev_ins) for c in clientes]

    def aggregate_fit(self, server_round, results, failures):
        if not results and self._stop_reason:
            # Ronda no-op tras el corte (configure_fit devolvio []): no persistir vacia.
            return None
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
        sigmas: List[float] = []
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
            if "sigma" in m:
                sigmas.append(float(m["sigma"]))

        # epsilon del SISTEMA = max sobre clientes (garantia por-muestra peor caso).
        epsilon_accumulated = max(eps_locales) if eps_locales else None
        if epsilon_accumulated is not None:
            self.epsilon_accumulated = epsilon_accumulated
            if not self.noise_multiplier_persistido and sigmas:
                # Persiste el sigma REAL aplicado (reportado por los clientes; puede
                # venir de un override manual o derivado dinamicamente del presupuesto
                # de ESTE experimento — ver client.py:fit()), no un valor global fijo.
                self.repo.guardar_noise_multiplier(self.run_id, sigmas[0])
                self.noise_multiplier_persistido = True
            # Tolerancia 0.05: sigma se calibra para que eps llegue AL presupuesto en la
            # ultima ronda, pero el accountant queda marginalmente por debajo del objetivo
            # (p.ej. 7.996) por el redondeo del tamano de shard (n_train = n - int(0.1n)).
            # Se considera el presupuesto alcanzado dentro de esa tolerancia (eps <= budget).
            if epsilon_accumulated >= self.presupuesto_epsilon - 0.05:
                self.budget_exceeded = True

        # Nodos del experimento (o del padron, si no hubo seleccion) que NO participaron
        # esta ronda: se registran explicitos en vez de dejarlos ausentes, para no tener
        # que interpolar despues.
        presentes = {nm["node_id"] for nm in node_metrics}
        esperados = self.nodos or [n["node_id"] for n in self.repo.listar_nodos()]
        for node_id in esperados:
            if node_id not in presentes:
                node_metrics.append({"node_id": node_id, "participated": 0})

        # Perdida global = promedio ponderado de las perdidas locales (FedAvg).
        tot = sum(n for n, _ in losses)
        loss_global = sum(n * l for n, l in losses) / tot if tot else None

        try:
            self.repo.guardar_ronda(
                self.run_id, server_round,
                auc_global=None, accuracy_global=None,
                loss_global=loss_global, epsilon_accumulated=epsilon_accumulated,
                node_metrics=node_metrics,
            )
            log.info("Ronda %d persistida | loss_global=%s | eps=%s | nodos=%d",
                     server_round,
                     f"{loss_global:.4f}" if loss_global is not None else "n/a",
                     f"{epsilon_accumulated:.3f}" if epsilon_accumulated is not None else "n/a",
                     len(node_metrics))
        except Exception as exc:  # el rollback ya ocurrio dentro de guardar_ronda; marcar fallida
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
            # Rellena auc_global/accuracy_global de la ronda para la curva del panel.
            self.repo.actualizar_eval_ronda(self.run_id, server_round, auc, acc)
            log.info("Ronda %d: eval loss=%.4f | AUC_val=%s | acc=%s", server_round, loss,
                     f"{auc:.4f}" if auc is not None else "n/a",
                     f"{acc:.4f}" if acc is not None else "n/a")
        return aggregated


def build_strategy(repo: MetricsRepository, registry: NodeRegistry, run_id: str,
                   min_clients: int, total_rounds: int, exp: Dict) -> fl.server.strategy.Strategy:
    """
    Construye la estrategia FedAvg del agregador. La configuracion de privacidad
    diferencial (si la corrida usa DP-SGD, el presupuesto epsilon, delta y la norma
    de recorte) se lee del experimento (`exp`): la columna `presupuesto_epsilon` y
    el JSON `hiperparametros`. En el modo one-shot, `_resolver_experimento` puebla
    esos mismos campos desde variables de entorno al crear el experimento por defecto.
    """
    hp = exp.get("hiperparametros") or {}
    dp_enabled = bool(hp.get("dp_enabled", False))
    presupuesto_epsilon = float(exp.get("presupuesto_epsilon") or config.PRESUPUESTO_EPS)
    max_grad_norm = float(hp.get("max_grad_norm", config.MAX_GRAD_NORM))
    delta = float(hp.get("delta", config.TARGET_DELTA))
    # noise_multiplier > 0 en hiperparametros = override manual (reproducir un sigma
    # conocido, calculado externamente y fijado por variable de entorno). 0/ausente
    # = el cliente lo deriva dinamicamente del presupuesto (dp.compute_sigma_federado).
    noise_multiplier_override = float(hp.get("noise_multiplier", 0.0))
    # Lote y LR del EXPERIMENTO (lo que el operador eligio en el panel, o el entorno en
    # el modo one-shot). Viajan a los nodos en cada ronda: lo registrado en
    # experiments.hiperparametros es lo que efectivamente se entrena.
    batch_size = int(hp.get("batch_size", config.BATCH_SIZE))
    learning_rate = float(hp.get("learning_rate", config.LR))
    local_epochs = int(hp.get("local_epochs", config.LOCAL_EPOCHS))
    # Nodos elegidos en el panel. Si hay seleccion, la federacion espera exactamente
    # esos nodos (min_clients = cuantos son) y sigma se calcula solo sobre sus shards.
    nodos = list(hp.get("nodos") or []) or None
    if nodos:
        min_clients = len(nodos)

    def fit_config(server_round: int) -> Dict:
        # Manda la ronda + el total al cliente para su schedule de LR (cosine decay).
        c = {"server_round": server_round, "total_rounds": total_rounds,
             "batch_size": batch_size, "learning_rate": learning_rate,
             "local_epochs": local_epochs}
        if nodos:
            # Flower solo admite escalares en el config -> lista separada por comas.
            c["nodos"] = ",".join(nodos)
        if dp_enabled:
            c.update({
                "dp_enabled": True,
                "noise_multiplier": noise_multiplier_override,
                "presupuesto_epsilon": presupuesto_epsilon,
                "max_grad_norm": max_grad_norm,
                "delta": delta,
            })
        return c

    return Aggregator(
        repo=repo, registry=registry, run_id=run_id,
        presupuesto_epsilon=presupuesto_epsilon,
        nodos=nodos,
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
    Toma el experimento 'configurado' mas reciente (lo deja el formulario del
    panel). Si no hay ninguno, crea uno por defecto para poder correr end-to-end
    sin pasar por el panel. Devuelve (run_id, num_rounds).
    """
    exp = repo.obtener_ultimo_configurado()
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


def _seed_registry(repo: MetricsRepository) -> NodeRegistry:
    """Siembra el padron del consorcio desde los certificados. Se corre una sola vez al arrancar."""
    registry = NodeRegistry(repo)
    certs_dir = Path(os.environ.get("TFG_CERTS_DIR", "/app/certs"))
    if certs_dir.exists():
        n = registry.seed_from_certs(certs_dir)
        log.info("NodeRegistry: %d nodos en el padron (desde %s).", n, certs_dir)
    else:
        log.warning("Certs no encontrados en %s; los nodos se registran lazy.", certs_dir)
    return registry


def _correr_experimento(repo: MetricsRepository, registry: NodeRegistry, run_id: str,
                        rounds: int, min_clients: int, host: str, port: int) -> None:
    """Corre UNA federacion completa para run_id. Compartido por one-shot y daemon."""
    repo.iniciar(run_id)
    exp = repo.obtener_experimento(run_id)
    log.info("Experimento '%s' -> en_curso | rondas=%d | min_clientes=%d | gRPC %s:%d",
             run_id, rounds, min_clients, host, port)
    strategy = build_strategy(repo, registry, run_id, min_clients, rounds, exp)
    try:
        fl.server.start_server(
            server_address=f"{host}:{port}",
            config=fl.server.ServerConfig(num_rounds=rounds),
            strategy=strategy,
        )
    except Exception as exc:
        log.error("Federacion abortada: %s", exc)
        repo.detener(run_id, f"error: {exc}", estado=db.ESTADO_FALLIDO)
        return

    _guardar_modelo_final(strategy, run_id)
    reason = getattr(strategy, "_stop_reason", None)
    if reason == "operador":
        repo.detener(run_id, "detenido por el operador desde el panel",
                     estado=db.ESTADO_DETENIDO_OPERADOR)
        log.info("Experimento '%s' -> detenido_operador (corte desde el panel).", run_id)
    elif getattr(strategy, "budget_exceeded", False):
        eps = strategy.epsilon_accumulated
        motivo = f"presupuesto epsilon agotado (eps={eps:.3f} ~ budget {strategy.presupuesto_epsilon})"
        repo.detener(run_id, motivo, estado=db.ESTADO_DETENIDO_PRIVACIDAD)
        log.info("Experimento '%s' -> detenido_privacidad (eps=%.3f).", run_id, eps)
    else:
        repo.finalizar(run_id)
        log.info("Federacion completada en %d rondas. Experimento '%s' -> completado.",
                 rounds, run_id)


def main(rounds: int, min_clients: int, host: str, port: int,
         daemon: bool = False, poll: float = 3.0) -> None:
    repo = MetricsRepository()  # init_db() idempotente
    registry = _seed_registry(repo)

    if not daemon:
        # Modo one-shot (CLI / corridas directas baseline/DP): resuelve o crea y corre una vez.
        run_id, rounds = _resolver_experimento(repo, rounds)
        _correr_experimento(repo, registry, run_id, rounds, min_clients, host, port)
        return

    # Modo DAEMON: espera que el panel marque solicitar_inicio=1 sobre algun experimento.
    log.info("Agregador en MODO DAEMON: esperando ordenes de inicio del panel (poll=%.1fs).", poll)
    while True:
        exp = repo.obtener_inicio_pendiente()
        if exp is None:
            time.sleep(poll)
            continue
        run_id = exp["run_id"]
        if not repo.consumir_inicio(run_id):
            continue  # otro proceso tomo la orden (consumo atomico, sin doble disparo)
        rounds_exp = int(exp["hiperparametros"].get("num_rounds", rounds))
        log.info("Orden de inicio recibida: run_id='%s' | rondas=%d.", run_id, rounds_exp)
        _correr_experimento(repo, registry, run_id, rounds_exp, min_clients, host, port)
        log.info("Experimento '%s' finalizado. Volviendo a esperar ordenes.", run_id)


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
    parser.add_argument("--daemon",      action="store_true",          help="Modo reactivo: espera ordenes del panel (solicitar_inicio)")
    parser.add_argument("--poll",        type=float, default=3.0,      help="Intervalo de polleo del daemon (s)")
    args = parser.parse_args()
    main(args.rounds, args.min_clients, args.host, args.port, args.daemon, args.poll)
