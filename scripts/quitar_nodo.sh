#!/usr/bin/env bash
# quitar_nodo.sh — Revierte scripts/agregar_nodo.sh para un nodo agregado.
#
#   - Baja y borra los contenedores del nodo y su sidecar.
#   - Quita su shard del manifest y su archivo de compose.
#   - Borra su certificado y clave de certs/.
#
# No toca los nodos de la partición original (node_1..3) ni la base de datos: el
# padrón y el historial de experimentos en los que participó se conservan
# (trazabilidad). Desde el panel simplemente deja de estar disponible para elegirlo.
#
# Uso: bash scripts/quitar_nodo.sh node_4

set -euo pipefail

NODE="${1:-}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE="$ROOT/docker/docker-compose.${NODE}.yml"

if [[ ! "$NODE" =~ ^node_[0-9]+$ ]]; then
    echo "Uso: bash scripts/quitar_nodo.sh node_<numero>" >&2; exit 1
fi
if [[ "$NODE" =~ ^node_[123]$ ]]; then
    echo "${NODE} es un nodo de la partición original: no se quita." >&2; exit 1
fi

if [[ -f "$COMPOSE" ]]; then
    docker compose -f "$ROOT/docker/docker-compose.yml" -f "$ROOT/docker/docker-compose.daemon.yml" \
        -f "$COMPOSE" rm -sf "$NODE" "${NODE}_proxy" || true
    rm -f "$COMPOSE"
fi

PY="$ROOT/.venv/bin/python"; [[ -x "$PY" ]] || PY=python3
"$PY" "$ROOT/scripts/agregar_shard.py" "$NODE" --quitar || true

rm -f "$ROOT/certs/${NODE}.crt" "$ROOT/certs/${NODE}.key"
echo "==> ${NODE} quitado (el padrón y el historial en la base se conservan)."
