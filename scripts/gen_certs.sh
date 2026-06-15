#!/usr/bin/env bash
# gen_certs.sh — Genera la PKI mTLS para el consorcio federado.
#
# Produce en certs/ (excluido de git por .gitignore):
#   ca.key / ca.crt          Autoridad Certificadora del consorcio
#   server.key / server.crt  Agregador Flower
#   node_1..3.key / .crt     Nodos cliente
#
# Uso:
#   bash scripts/gen_certs.sh
#
# Prerequisito: openssl instalado (viene por defecto en Ubuntu).
# Correr UNA SOLA VEZ. Si se regeneran los certs hay que redistribuirlos.

set -euo pipefail

CERTS_DIR="$(cd "$(dirname "$0")/.." && pwd)/certs"
mkdir -p "$CERTS_DIR"
cd "$CERTS_DIR"

DAYS=3650        # 10 años — suficiente para el prototipo
BITS=4096
SUBJ_PREFIX="/C=AR/ST=Cordoba/L=Cordoba/O=ConsorcioDiagnosticoFederado"

echo "==> Generando PKI en $CERTS_DIR"

# ---------- Autoridad Certificadora (CA) ----------
echo "--> CA: clave privada + certificado autofirmado"
openssl genrsa -out ca.key $BITS 2>/dev/null
openssl req -new -x509 -days $DAYS \
    -key ca.key \
    -out ca.crt \
    -subj "${SUBJ_PREFIX}/CN=CA-Consorcio"

# ---------- Funcion para generar entidad firmada por la CA ----------
gen_entity() {
    local NAME="$1"
    local CN="$2"
    local SAN="$3"     # Subject Alternative Name (requerido por gRPC)

    echo "--> ${NAME}: clave + CSR + cert firmado por CA"

    openssl genrsa -out "${NAME}.key" $BITS 2>/dev/null

    # CSR con SAN en extension (obligatorio para TLS moderno y gRPC)
    openssl req -new \
        -key "${NAME}.key" \
        -out "${NAME}.csr" \
        -subj "${SUBJ_PREFIX}/CN=${CN}"

    openssl x509 -req -days $DAYS \
        -in  "${NAME}.csr" \
        -CA  ca.crt \
        -CAkey ca.key \
        -CAcreateserial \
        -out "${NAME}.crt" \
        -extfile <(printf "subjectAltName=${SAN}\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth") \
        2>/dev/null

    rm -f "${NAME}.csr"
}

# ---------- Servidor (agregador) ----------
# SAN incluye el nombre del servicio Docker ("aggregator") y localhost para pruebas locales
gen_entity "server" "aggregator" "DNS:aggregator,DNS:localhost,IP:127.0.0.1"

# ---------- Nodos cliente ----------
gen_entity "node_1" "node-1" "DNS:node_1,DNS:localhost"
gen_entity "node_2" "node-2" "DNS:node_2,DNS:localhost"
gen_entity "node_3" "node-3" "DNS:node_3,DNS:localhost"

# ---------- Verificacion ----------
echo ""
echo "==> Verificando cadena de confianza:"
for NAME in server node_1 node_2 node_3; do
    if openssl verify -CAfile ca.crt "${NAME}.crt" > /dev/null 2>&1; then
        echo "    [OK] ${NAME}.crt"
    else
        echo "    [FALLO] ${NAME}.crt"
        exit 1
    fi
done

# Permisos: claves privadas solo legibles por el owner
chmod 600 ./*.key

echo ""
echo "==> PKI generada correctamente en $CERTS_DIR"
echo "    NUNCA commitear certs/ al repo (ya en .gitignore)."
echo "    Para revocar: regenerar todos los certs y redistribuir."
ls -lh "$CERTS_DIR"
