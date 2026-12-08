#!/usr/bin/env bash
# Levanta y controla el sistema completo (panel, agregador, nodos, evaluador y
# supervisor) con las imágenes ya construidas, sin internet.
#
# Uso: bash scripts/demo.sh [up|estado|mtls|logs|down]
#
# Si cambia el código de src/, reconstruir antes. Las dependencias quedan en caché,
# así que solo hace falta internet si cambian requirements.txt o los Dockerfile:
#   docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml \
#     --profile tools build

set -euo pipefail

cd "$(dirname "$0")/.."
DC=(docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml --profile tools)

case "${1:-up}" in
    up)
        "${DC[@]}" up -d --no-build
        echo "Esperando al panel..."
        for _ in $(seq 1 60); do
            if curl -fs http://localhost:8501/_stcore/health >/dev/null 2>&1; then
                echo "Panel listo: http://localhost:8501"
                "${DC[@]}" ps --format '{{.Service}}\t{{.Status}}'
                exit 0
            fi
            sleep 1
        done
        echo "El panel no respondio en 60 s. Revisar: bash scripts/demo.sh logs" >&2
        exit 1
        ;;
    estado) "${DC[@]}" ps -a --format '{{.Service}}\t{{.Status}}' ;;
    mtls)   "${DC[@]}" logs --no-log-prefix aggregator_proxy | grep 'verify=' | tail -n 6 ;;
    logs)   "${DC[@]}" logs -f --tail 30 aggregator evaluator supervisor dashboard ;;
    down)   "${DC[@]}" stop ;;
    *)      echo "Uso: bash scripts/demo.sh [up|estado|mtls|logs|down]" >&2; exit 1 ;;
esac
