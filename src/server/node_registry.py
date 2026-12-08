"""
Padrón de nodos del consorcio: guarda cada nodo con la huella SHA-256 de su
certificado. La verificación del certificado en la conexión no se hace acá sino en
el sidecar nginx del agregador.
"""
import logging
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes

from src.common.db import MetricsRepository, NodeAlreadyExists

log = logging.getLogger(__name__)


class NodeRegistry:
    """Padron de nodos del consorcio. Persiste en la tabla `nodes` (registro global)."""

    def __init__(self, repo: MetricsRepository):
        self.repo = repo

    @staticmethod
    def _fingerprint(cert_path: Path) -> str:
        """Huella SHA-256 del certificado X.509 (formato 'SHA256:aa:bb:...')."""
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        return "SHA256:" + cert.fingerprint(hashes.SHA256()).hex(":")

    def registrar_nodo(self, node_id: str, cert_path: Path) -> str:
        """Da de alta un nodo con la huella de su certificado."""
        fp = self._fingerprint(cert_path)
        try:
            self.repo.registrar_nodo(node_id, fp)
            log.info("Nodo '%s' registrado | %s", node_id, fp)
        except NodeAlreadyExists:
            log.info("Nodo '%s' ya estaba registrado.", node_id)
        return fp

    def ensure_registered(self, node_id: str, fingerprint: str = "pendiente") -> None:
        """
        Garantiza que el nodo exista en el padron antes de persistir sus metricas
        (defensa para el FK). Si ya existe, no pisa su huella real.
        """
        try:
            self.repo.registrar_nodo(node_id, fingerprint)
        except NodeAlreadyExists:
            pass

    def seed_from_certs(self, certs_dir: Path) -> int:
        """
        Siembra el padron desde los certs del consorcio: cada `node_*.crt` se da de
        alta con node_id = nombre del archivo (node_1, node_2, ...). Devuelve cuantos
        nodos quedaron en el padron.
        """
        for cert_path in sorted(certs_dir.glob("node_*.crt")):
            self.registrar_nodo(cert_path.stem, cert_path)
        return len(self.repo.listar_nodos())
