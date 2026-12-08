#!/usr/bin/env bash
# Genera los certificados del consorcio en certs/ (que no se sube a git):
#   ca.key / ca.crt          autoridad certificadora
#   server.key / server.crt  agregador
#   node_1..3.key / .crt     nodos
#
# Uso:
#   bash scripts/gen_certs.sh
#
# Se corre una sola vez: si se vuelven a generar, hay que repartirlos de nuevo.

set -euo pipefail

CERTS_DIR="$(cd "$(dirname "$0")/.." && pwd)/certs"
mkdir -p "$CERTS_DIR"
cd "$CERTS_DIR"

DAYS=3650        # 10 años de validez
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
    local SAN="$3"     # nombres alternativos; gRPC los exige

    echo "--> ${NAME}: clave + CSR + cert firmado por CA"

    openssl genrsa -out "${NAME}.key" $BITS 2>/dev/null

    # Pedido de firma; el SAN se agrega al firmar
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
# El SAN lleva el nombre del servicio Docker (aggregator) y localhost para probar local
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

# Las claves privadas solo las puede leer el dueño
chmod 600 ./*.key

echo ""
echo "==> PKI generada correctamente en $CERTS_DIR"
echo "    NUNCA commitear certs/ al repo (ya en .gitignore)."
echo "    Para revocar: regenerar todos los certs y redistribuir."
ls -lh "$CERTS_DIR"
