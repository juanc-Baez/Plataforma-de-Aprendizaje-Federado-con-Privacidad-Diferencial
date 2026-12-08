#!/usr/bin/env bash
# Prueba de la HU-003 (OE1): un certificado que no firmó la autoridad del consorcio
# se rechaza en el sidecar del agregador y el rechazo queda registrado.
# Usa un certificado autofirmado descartable: no lee ni modifica certs/.
# Requisito: el sistema levantado (bash scripts/demo.sh up).
set -u
cd "$(dirname "$0")/.." || exit 1

servicio() { docker ps -q --filter "label=com.docker.compose.service=$1" | head -n1; }
proxy=$(servicio aggregator_proxy)
panel=$(servicio dashboard)
if [ -z "$proxy" ] || [ -z "$panel" ]; then
  echo "El sistema no está levantado. Corré primero: bash scripts/demo.sh up"
  exit 1
fi

red=$(docker inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{println $k}}{{end}}' "$proxy" | head -n1)
ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{println .IPAddress}}{{end}}' "$proxy" | head -n1)
puerto=$(docker exec "$proxy" nginx -T 2>/dev/null | grep -E '^[[:space:]]*listen[[:space:]][^;]*ssl' | head -n1 | awk '{print $2}' | sed 's/.*://')
if [ -z "$puerto" ]; then
  echo "No encontré el puerto TLS del sidecar del agregador."
  exit 1
fi

cn="nodo-ajeno-$(date +%H%M%S)"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if ! openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj "/CN=$cn" \
     -keyout "$tmp/ajeno.key" -out "$tmp/ajeno.crt" >/dev/null 2>&1; then
  echo "No pude generar el certificado de prueba con openssl."
  exit 1
fi

echo "Conecto al sidecar del agregador ($ip:$puerto) con un certificado autofirmado, CN=$cn."
desde=$(date -u +%Y-%m-%dT%H:%M:%SZ)
respuesta=$(docker run --rm --network "$red" \
  -e CRT="$(cat "$tmp/ajeno.crt")" -e KEY="$(cat "$tmp/ajeno.key")" \
  --entrypoint python "$(docker inspect -f '{{.Image}}' "$panel")" -c '
import os, socket, ssl, sys
open("/tmp/a.crt", "w").write(os.environ["CRT"])
open("/tmp/a.key", "w").write(os.environ["KEY"])
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
ctx.load_cert_chain("/tmp/a.crt", "/tmp/a.key")
try:
    s = ctx.wrap_socket(socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=10),
                        server_hostname="aggregator")
    v = s.version()
    s.sendall(b"GET / HTTP/1.1\r\nHost: aggregator\r\nConnection: close\r\n\r\n")
except (ssl.SSLError, OSError) as e:
    print("conexión rechazada: " + str(e))
    sys.exit(0)
r = b""
try:
    while True:
        d = s.recv(4096)
        if not d:
            break
        r += d
except (ssl.SSLError, OSError) as e:
    if not r:
        print(v + ", conexión cortada por el sidecar: " + str(e))
        sys.exit(0)
t = r.decode(errors="replace")
primera = t.splitlines()[0] if t else "conexión cerrada sin respuesta"
extra = " (The SSL certificate error)" if "SSL certificate error" in t else ""
print(v + ", " + primera + extra)
' "$ip" "$puerto" 2>&1)
echo "Respuesta del sidecar: $respuesta"

sleep 1
linea=$(docker logs --since "$desde" "$proxy" 2>&1 | grep -E "$cn|verify=FAILED" | tail -n1)
if [ -z "$linea" ]; then
  linea=$(docker exec "$proxy" sh -c 'find /var/log/nginx -type f -name "*.log" -exec tail -n 200 {} +' 2>/dev/null \
          | grep -E "$cn|verify=FAILED" | tail -n1)
fi
if [ -z "$linea" ]; then
  echo "No encontré la línea en el registro. Estas son las directivas de registro del sidecar:"
  docker exec "$proxy" nginx -T 2>/dev/null | grep -E '^[[:space:]]*(access_log|log_format)'
  exit 1
fi
echo "Registro del sidecar: $linea"

mkdir -p docs
{
  echo "# $(date '+%d/%m/%Y %H:%M') · certificado autofirmado CN=$cn, no firmado por la autoridad del consorcio"
  echo "# Respuesta al cliente: $respuesta"
  echo "$linea"
  echo
} >> docs/evidencia_oe1_rechazo.txt
echo "Guardado en docs/evidencia_oe1_rechazo.txt"
