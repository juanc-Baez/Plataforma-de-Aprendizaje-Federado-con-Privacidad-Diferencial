"""
Supervisor de nodos — verifica y recupera los contenedores de los nodos a pedido del panel.

Mismo patron reactivo que el agregador y el evaluador: el panel NUNCA invoca Docker.
El operador pulsa "Verificar nodos" -> el panel inserta una solicitud en node_checks ->
este daemon la toma, revisa el estado de cada nodo (y de su proxy mTLS) y arranca de
nuevo los que esten detenidos. El resultado queda en la DB para que el panel lo muestre.

Motivo: en equipos con poca RAM (p.ej. WSL2 con ~8 GB) el kernel puede matar un nodo
por falta de memoria; el agregador queda esperando al 3er cliente y la federacion no
avanza. Un nodo reiniciado en modo daemon (TFG_CLIENT_DAEMON=1) se reconecta solo.

Acceso a Docker: API HTTP del Engine sobre el socket unix (solo biblioteca estandar).
El socket da control total del Docker del host, por eso el alcance esta acotado en
codigo: solo se listan/arrancan contenedores de ESTE proyecto compose cuyo servicio
sea un nodo o su proxy (node_N / node_N_proxy). Nunca se detiene ni borra nada.
"""
import http.client
import json
import logging
import os
import re
import socket
import time
import urllib.parse
from typing import Dict, List, Optional

from src.common.db import MetricsRepository

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [SUPERVISOR] %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DOCKER_SOCK = os.environ.get("DOCKER_SOCK", "/var/run/docker.sock")
_SERVICIO_NODO = re.compile(r"^node_\d+(_proxy)?$")


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float = 20.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self._path)


def _docker(method: str, path: str):
    conn = _UnixHTTPConnection(DOCKER_SOCK)
    try:
        conn.request(method, path)
        resp = conn.getresponse()
        body = resp.read()
        data = json.loads(body) if body and resp.getheader("Content-Type", "").startswith(
            "application/json") else None
        return resp.status, data
    finally:
        conn.close()


def _proyecto_compose() -> Optional[str]:
    """Nombre del proyecto compose: env explicita o la etiqueta del propio contenedor."""
    if os.environ.get("TFG_COMPOSE_PROJECT"):
        return os.environ["TFG_COMPOSE_PROJECT"]
    status, data = _docker("GET", f"/containers/{socket.gethostname()}/json")
    if status == 200 and data:
        return (data.get("Config", {}).get("Labels") or {}).get("com.docker.compose.project")
    return None


def _contenedores_nodos(proyecto: str) -> List[Dict]:
    filtros = json.dumps({"label": [f"com.docker.compose.project={proyecto}"]})
    status, data = _docker("GET", "/containers/json?all=1&filters=" + urllib.parse.quote(filtros))
    if status != 200:
        raise RuntimeError(f"Docker respondio {status} al listar contenedores")
    return [c for c in data
            if _SERVICIO_NODO.match(c["Labels"].get("com.docker.compose.service", ""))]


def verificar_y_recuperar(proyecto: str) -> Dict:
    """Revisa cada nodo y su proxy; arranca los detenidos. Devuelve un resumen por nodo."""
    nodos: Dict[str, Dict] = {}
    for c in _contenedores_nodos(proyecto):
        servicio = c["Labels"]["com.docker.compose.service"]
        node_id = servicio.removesuffix("_proxy")
        info = nodos.setdefault(node_id, {"node_id": node_id, "accion": "ninguna",
                                          "sin_memoria": False, "error": None})
        if c["State"] == "running":
            continue

        _, det = _docker("GET", f"/containers/{c['Id']}/json")
        if det and det.get("State", {}).get("OOMKilled"):
            info["sin_memoria"] = True
        status, _ = _docker("POST", f"/containers/{c['Id']}/start")
        if status in (204, 304):
            info["accion"] = "reiniciado"
            log.info("%s estaba '%s' -> reiniciado%s", servicio, c["State"],
                     " (cerrado por falta de memoria)" if info["sin_memoria"] else "")
        else:
            info["accion"] = "error"
            info["error"] = f"no se pudo reiniciar {servicio} (Docker {status})"
            log.error(info["error"])
    return {"nodos": sorted(nodos.values(), key=lambda n: n["node_id"])}


def main(poll: float = 2.0) -> None:
    repo = MetricsRepository()
    proyecto = _proyecto_compose()
    if not proyecto:
        raise SystemExit("No se pudo determinar el proyecto compose (TFG_COMPOSE_PROJECT).")
    log.info("Supervisor de nodos activo (proyecto=%s, poll=%.1fs).", proyecto, poll)
    while True:
        check_id = repo.tomar_verificacion_pendiente()
        if check_id is None:
            time.sleep(poll)
            continue
        log.info("Verificacion #%d solicitada desde el panel.", check_id)
        try:
            repo.completar_verificacion(check_id, verificar_y_recuperar(proyecto))
        except Exception as e:  # noqa: BLE001 — el resultado fallido se informa al panel
            log.exception("Verificacion #%d fallo", check_id)
            repo.completar_verificacion(check_id, {"error": str(e)}, ok=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Supervisor de nodos (daemon)")
    parser.add_argument("--poll", type=float, default=2.0,
                        help="Intervalo de polleo de solicitudes (s)")
    main(parser.parse_args().poll)
