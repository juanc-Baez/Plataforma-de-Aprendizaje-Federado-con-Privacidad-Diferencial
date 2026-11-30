#!/usr/bin/env bash
# agregar_nodo.sh — Suma una institución nueva al consorcio, sin tocar las existentes.
#
#   1. Certificado X.509 del nodo, firmado por la CA EXISTENTE (no regenera la PKI:
#      los certificados de los demás nodos siguen siendo válidos).
#   2. Shard de datos con pacientes no usados (scripts/agregar_shard.py): los shards
#      y el test de los nodos existentes quedan idénticos.
#   3. docker/docker-compose.<nodo>.yml con el nodo y su sidecar mTLS (nginx).
#
# Uso:
#   bash scripts/agregar_nodo.sh node_4 [imagenes]      # imagenes: default 5000
#
# Después:
#   docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml \
#     -f docker/docker-compose.node_4.yml up -d --build --no-deps node_4 node_4_proxy
#   Panel -> Gobernanza -> Registrar nodo (node_4 + certs/node_4.crt)
#   Panel -> Configuración -> tildar node_4
#
# Para revertir: bash scripts/quitar_nodo.sh node_4

set -euo pipefail

NODE="${1:-}"
IMAGENES="${2:-5000}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CERTS="$ROOT/certs"
COMPOSE="$ROOT/docker/docker-compose.${NODE}.yml"

if [[ ! "$NODE" =~ ^node_[0-9]+$ ]]; then
    echo "Uso: bash scripts/agregar_nodo.sh node_<numero> [imagenes]" >&2; exit 1
fi
[[ -f "$CERTS/ca.key" && -f "$CERTS/ca.crt" ]] || { echo "Falta la CA en certs/ (correr gen_certs.sh una vez)." >&2; exit 1; }
[[ -e "$CERTS/${NODE}.crt" ]] && { echo "Ya existe certs/${NODE}.crt." >&2; exit 1; }
[[ -e "$COMPOSE" ]] && { echo "Ya existe $(basename "$COMPOSE")." >&2; exit 1; }

PY="$ROOT/.venv/bin/python"; [[ -x "$PY" ]] || PY=python3

# ---------- 2. Shard de datos (primero: si falla, no deja certificados sueltos) ----------
echo "==> Shard de datos"
"$PY" "$ROOT/scripts/agregar_shard.py" "$NODE" --imagenes "$IMAGENES"

# ---------- 1. Certificado firmado por la CA existente ----------
echo "==> Certificado X.509 de ${NODE} (CA existente)"
SUBJ="/C=AR/ST=Cordoba/L=Cordoba/O=ConsorcioDiagnosticoFederado/CN=${NODE//_/-}"
cd "$CERTS"
openssl genrsa -out "${NODE}.key" 4096 2>/dev/null
openssl req -new -key "${NODE}.key" -out "${NODE}.csr" -subj "$SUBJ"
openssl x509 -req -days 3650 -in "${NODE}.csr" -CA ca.crt -CAkey ca.key -CAcreateserial \
    -out "${NODE}.crt" \
    -extfile <(printf "subjectAltName=DNS:${NODE},DNS:localhost\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth,clientAuth") \
    2>/dev/null
rm -f "${NODE}.csr"
openssl verify -CAfile ca.crt "${NODE}.crt" >/dev/null && echo "    [OK] ${NODE}.crt firmado por la CA del consorcio"
echo "    Huella: $(openssl x509 -in "${NODE}.crt" -noout -fingerprint -sha256 | cut -d= -f2)"

# ---------- 3. Servicio Docker (nodo + sidecar mTLS) ----------
echo "==> $(basename "$COMPOSE")"
cat > "$COMPOSE" <<EOF
# Generado por scripts/agregar_nodo.sh — institución adicional del consorcio: ${NODE}.
# Misma definición que node_1..3 (docker-compose.yml) en modo daemon. Usar junto a
# los otros archivos de compose:
#   docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml \\
#     -f docker/docker-compose.${NODE}.yml up -d --build --no-deps ${NODE} ${NODE}_proxy
services:
  ${NODE}:
    build:
      context: ..
      dockerfile: docker/Dockerfile.client
    environment:
      NODE_ID: ${NODE}
      SERVER_HOST: ${NODE}_proxy
      SERVER_PORT: "8080"
      GPU_LOCK_PATH: /tmp/gpu.lock
      TFG_CLIENT_DAEMON: "1"
    volumes:
      - ../data:/app/data:ro
      - gpu_lock:/tmp
    networks:
      - fl_net
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    depends_on:
      - ${NODE}_proxy
    restart: "no"

  ${NODE}_proxy:
    image: nginx:1.27-alpine
    volumes:
      - ./nginx/node_proxy.conf:/etc/nginx/nginx.conf:ro
      - ../certs/ca.crt:/etc/nginx/certs/ca.crt:ro
      - ../certs/${NODE}.crt:/etc/nginx/certs/node.crt:ro
      - ../certs/${NODE}.key:/etc/nginx/certs/node.key:ro
    networks:
      - fl_net
    depends_on:
      - aggregator_proxy
    restart: "no"
EOF

cat <<EOF

==> ${NODE} listo. Pasos siguientes:
  1) Levantar el nodo:
     docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml \\
       -f docker/docker-compose.${NODE}.yml up -d --build --no-deps ${NODE} ${NODE}_proxy
  2) Panel -> Gobernanza -> Registrar nodo: "${NODE}" + certs/${NODE}.crt
  3) Panel -> Configuración: tildar ${NODE} en "Nodos participantes"
EOF
