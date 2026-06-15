"""
Agregador Flower — Sprint 1 (FedAvg sin DP).

Responsabilidades en Sprint 1:
  - Coordinar rondas FedAvg: distribuir pesos, recibir actualizaciones, agregar.
  - Autenticar los 3 nodos via mTLS (X.509 firmados por la CA del consorcio).
  - Loggear inicio/fin de cada ronda con metricas de loss del cliente.

Sprint 2 agregara: accountant de epsilon, deteccion de presupuesto, SQLite.
Sprint 3 agregara: evaluacion global del modelo en cada ronda.

Uso (dentro del contenedor o directo):
    python -m src.server.server --rounds 2 --min-clients 3
"""
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import flwr as fl
from flwr.common import Metrics, Parameters, Scalar

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SERVER] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

CERTS_DIR = Path(__file__).parent.parent.parent / "certs"


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    """Agrega metricas de los clientes ponderando por cantidad de ejemplos."""
    total = sum(n for n, _ in metrics)
    if total == 0:
        return {}
    agg: Dict[str, float] = {}
    for n, m in metrics:
        for k, v in m.items():
            agg[k] = agg.get(k, 0.0) + (n / total) * float(v)
    return agg


class LoggingFedAvg(fl.server.strategy.FedAvg):
    """FedAvg con logging detallado por ronda. Sprint 2 extendera esta clase para DP."""

    def aggregate_fit(
        self,
        server_round: int,
        results,
        failures,
    ):
        if failures:
            log.warning("Ronda %d: %d clientes fallaron.", server_round, len(failures))
        log.info("Ronda %d: agregando pesos de %d clientes.", server_round, len(results))
        aggregated = super().aggregate_fit(server_round, results, failures)
        log.info("Ronda %d: agregacion completada.", server_round)
        return aggregated

    def aggregate_evaluate(
        self,
        server_round: int,
        results,
        failures,
    ):
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        if aggregated:
            loss, metrics = aggregated
            log.info("Ronda %d: loss=%.4f | metricas=%s", server_round, loss, metrics)
        return aggregated


def build_strategy(min_clients: int) -> fl.server.strategy.Strategy:
    return LoggingFedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )


def load_certs() -> Tuple[bytes, bytes, bytes]:
    """Lee los certificados mTLS del servidor desde certs/."""
    ca   = (CERTS_DIR / "ca.crt").read_bytes()
    cert = (CERTS_DIR / "server.crt").read_bytes()
    key  = (CERTS_DIR / "server.key").read_bytes()
    return ca, cert, key


def main(rounds: int, min_clients: int, host: str, port: int) -> None:
    ca, cert, key = load_certs()
    strategy = build_strategy(min_clients)

    log.info(
        "Iniciando agregador en %s:%d | rondas=%d | min_clientes=%d | mTLS=ON",
        host, port, rounds, min_clients,
    )

    fl.server.start_server(
        server_address=f"{host}:{port}",
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
        certificates=(ca, cert, key),
    )

    log.info("Federacion completada en %d rondas.", rounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Agregador Flower con FedAvg y mTLS")
    parser.add_argument("--rounds",      type=int, default=2,          help="Numero de rondas de federacion")
    parser.add_argument("--min-clients", type=int, default=3,          help="Minimo de nodos requeridos")
    parser.add_argument("--host",        type=str, default="0.0.0.0",  help="Interfaz de escucha")
    parser.add_argument("--port",        type=int, default=8080,       help="Puerto gRPC")
    args = parser.parse_args()
    main(args.rounds, args.min_clients, args.host, args.port)
