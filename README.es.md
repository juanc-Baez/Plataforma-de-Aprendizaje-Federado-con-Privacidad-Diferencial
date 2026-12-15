# Plataforma de Aprendizaje Federado con Privacidad Diferencial

[English](README.md) · **Español**

Prototipo de TFG (Ing. en Software): permite a instituciones de salud entrenar
colaborativamente un modelo de diagnóstico sobre radiografías de tórax (NIH ChestX-ray14,
14 patologías multi-label) **sin transferir datos de pacientes** — solo viajan parámetros del
modelo, cifrados con mTLS X.509 — y con **privacidad diferencial verificable** (presupuesto ε≤10).

https://drive.google.com/file/d/1lTr-TuGEzhH6EWUYK3aFurH4JRAYZWWi/view?usp=sharing

## Qué hace el prototipo

Este repositorio implementa el artefacto tecnológico del proyecto: la plataforma que
permite entrenar el modelo de forma colaborativa entre nodos, sin transferir datos.
El proyecto de tesis en sí (marco teórico, relevamiento, diseño metodológico, análisis
de costos y riesgos, conclusiones) es más amplio que este código; lo que sigue describe
puntualmente las capacidades del prototipo.

| Capacidad | Qué hace | Estado |
|---|---|---|
| Gobernanza del consorcio | Autenticación de nodos por **mTLS X.509** (≥3 nodos) | ✅ `verify=SUCCESS` 3 nodos |
| Motor de entrenamiento | **FL (FedAvg) + DP-SGD** (Flower + Opacus), **ε≤10 por accountant** | ✅ |
| Panel de monitoreo y operación | Precisión/pérdida por ronda, consumo de ε, detalle por nodo, roles | ✅ |
| Evaluación cuantitativa | 3 nodos Docker non-IID, **brecha aislamiento/federación/privacidad cuantificada** | ✅ ver Resultados |

## Resultados (test global, 25.596 imágenes)

| Régimen de entrenamiento | AUC macro | Estado | ε final |
|---|---|---|---|
| Aislado (node_2, datos escasos) | 0.596 | — | — |
| Federado **sin** privacidad diferencial | **0.660** | completado | — |
| Federado **con** privacidad diferencial (ε≤8) | **0.547** | detenido_privacidad | 7.996 |

- **Valor de la colaboración:** la federación mejora sobre el aislamiento, con el mayor beneficio
  para el nodo de datos escasos (node_2: 0.596 → 0.650, +0.054).
- **Costo de la privacidad:** −0.112 de AUC macro (0.660 → 0.547). El presupuesto se respetó y el
  sistema **se detuvo automáticamente** al agotarlo. El costo no es uniforme: las patologías raras
  se penalizan más (Hernia 0.356 vs Effusion 0.623).
- **Alcance de la evaluación:** esta evaluación buscaba *cuantificar* el trade-off, no entregar un
  modelo clínicamente desplegable. A esta escala (20k imgs, ε≤8) la privacidad cuesta caro;
  la literatura ubica el punto favorable en volúmenes de datos mayores. (Detalle en `docs/acta_oe4_dp.md`.)

## Arquitectura

```
node_X (Flower client) → node_X_proxy (nginx, presenta node_X.crt)
    ──mTLS X.509──> aggregator_proxy (nginx, ssl_verify_client) → aggregator (Flower)
panel Streamlit ──(SQLite, flags reactivos)──> aggregator (daemon)
```

- **mTLS via sidecars nginx:** Flower corre en claro dentro de cada frontera de confianza;
  el mTLS X.509 se termina en proxies nginx (la API de Flower no expone client-auth X.509).
- **Modelo:** ResNet-18, GroupNorm (Opacus-compat), 1 canal, 14 salidas, init ImageNet + `pos_weight`.
- **DP-SGD (transfer learning, Tramèr & Boneh 2021):** sobre el modelo completo (11M params) el ruido
  ~√d hace inviable ε≤8; se congela el backbone y se entrena bajo DP **solo head + GroupNorm affine
  (~17k params)**. Lote lógico 256 / físico 8 (`BatchMemoryManager`); accountant **PRV**.
- **Patrón reactivo (panel ↔ servicios):** el panel escribe flags en la DB (`solicitar_inicio`/
  `solicitar_detencion`/`solicitar_evaluacion`); el agregador y el evaluador en modo `--daemon` los
  pollean y ejecutan. El panel nunca invoca Docker directamente.
- **Persistencia:** SQLite auditable (`experiments`, `rounds`, `node_round_metrics`, `model_evaluations`,
  `nodes`, `users`), WAL para lectura concurrente del panel.

## Stack

python 3.10 · torch 2.6 (cu124) · torchvision 0.21 · opacus 1.6 · flwr 1.30 (modo despliegue, sin Ray) ·
cryptography 46 (PKI X.509) · streamlit 1.58 + bcrypt (panel) · SQLite. Versiones pineadas en `requirements.txt`.

## Cómo correr

### Requisitos
- **Sistema:** WSL2 (Windows) o Ubuntu 22.04+ (Linux)
- **Docker Engine** + NVIDIA Container Toolkit (GPU requerida; se verificará al ejecutar)
- **OpenSSL** (para generar certificados)

### Primer arranque — Preparación (una sola vez)

```bash
# 1) Generar PKI mTLS — crea certs/ (excluido de git, NO compartir .key)
bash scripts/gen_certs.sh

# 2) Descargar dataset (NIH ChestX-ray14, 112k imágenes)
#    Desde Kaggle: https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized
#    Guardar en data/images-224/ . Particionar:
python scripts/partition.py
#    Genera data/manifest.json (versionado en git)
```

### Ejecución

```bash
# A. Federación directa — baseline sin privacidad diferencial (línea base)
cd ~/tfg
FL_ROUNDS=30 docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit

# B. Federación con privacidad diferencial (ε≤8)
cd ~/tfg
FL_ROUNDS=30 TFG_DP=1 TFG_DP_SIGMA=1.2259 TFG_BATCH_SIZE=256 TFG_DP_HEAD_LR=0.05 TFG_EPS_BUDGET=8 \
  docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit
# Nota: TFG_DP_SIGMA es opcional. Si se omite, cada nodo deriva el mismo σ en
# tiempo de ejecución a partir del presupuesto y el tamaño real del shard
# (misma fórmula que scripts/compute_sigma.py). Fijarlo a mano solo para
# reproducir un σ ya conocido.

# C. Evaluar modelo final sobre test global (ver acta en docs/acta_oe4_dp.md)
docker compose -f docker/docker-compose.yml run --rm evaluator

# D. Sistema completo interactivo — panel operacional + agregador daemon
#    (Recomendado para ver el demo: monitoreo en vivo de convergencia y consumo de ε)
cd ~/tfg
docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml up --build

#    Luego abrir: http://localhost:8501
#    Login inicial: usuario "operador". La contraseña inicial se toma de
#    TFG_ADMIN_PASSWORD; si no se define, el panel genera una y la muestra en
#    `docker compose -f docker/docker-compose.yml logs dashboard`. Se pide
#    cambiarla en el primer ingreso.
#    Operador: Configurar (con o sin DP) → Iniciar (el daemon arranca los 3 nodos)
#    → Monitoreo en vivo → Evaluación del modelo (solicita la evaluación desde el
#    panel; para que se ejecute sola, levantar el evaluador en modo daemon):
docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml \
  --profile tools up --build -d evaluator
```

Scripts de la evaluación cruzada (aislamiento vs. federación): `scripts/partition_test.py`
(test por nodo), `scripts/train_mono_nodo.py` (mono-nodo), `scripts/evaluar_cruzada.py`
(matriz aislamiento vs federación).

## Estructura

```
src/common/   model.py · dataset.py · db.py · metrics.py · seed.py · config.py · dp.py ·
              auth.py · torch_utils.py
src/server/   server.py (Aggregator + daemon) · node_registry.py · evaluator.py (+ daemon)
src/client/   client.py (FederatedClient: GPU lock, DP-SGD, retry/reconexión)
src/dashboard/ app.py (panel: login + roles + monitoreo + operación)
docker/       Dockerfile.{server,client,dashboard} · docker-compose.yml (+ override .daemon.yml) · nginx/
scripts/      partition.py · compute_sigma.py · train_mono_nodo.py · evaluar_cruzada.py · smoke_dp.py
tests/        pytest — accounting DP, persistencia, auth, wiring del agregador (CI en .github/workflows)
docs/         actas (baseline, cruzada, DP) · resultado_evaluacion_cruzada.json
```
