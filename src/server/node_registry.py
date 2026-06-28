"""
NodeRegistry — autoridad de registro del consorcio (clase del diagrama de clases).

Responsabilidad: registrar la identidad X.509 de cada nodo institucional (HU-002),
guardando la huella (fingerprint) de su certificado para trazabilidad y para
satisfacer el FK de `node_round_metrics.node_id -> nodes.node_id`.

IMPORTANTE: la AUTENTICACION mTLS en si —la verificacion del handshake TLS contra
la CA— la TERMINA nginx (`aggregator_proxy`, ssl_verify_client on), NO este modulo.
Aca solo se registra/da-de-alta la identidad. Por eso `autenticar_mtls` del diagrama
se materializa en el proxy, no en codigo Python: este registry es el lado de
gobernanza (padron + huella).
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
        """Da de alta un nodo con la huella de su certificado (HU-002 AC1)."""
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
