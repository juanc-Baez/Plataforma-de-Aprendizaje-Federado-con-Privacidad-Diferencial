# Plataforma de Aprendizaje Federado con Privacidad Diferencial

Prototipo de TFG (Ing. en Software, UES21): permite a instituciones de salud entrenar
colaborativamente un modelo de diagnóstico sobre radiografías de tórax (NIH ChestX-ray14,
14 patologías multi-label) **sin transferir datos de pacientes** — solo viajan parámetros del
modelo, cifrados con mTLS X.509 — y con **privacidad diferencial verificable** (presupuesto ε≤10).

## Qué demuestra (objetivos)

| OE | Qué | Estado |
|---|---|---|
| OE1 | Gobernanza del consorcio + autenticación de nodos por **mTLS X.509** (≥3 nodos) | ✅ `verify=SUCCESS` 3 nodos |
| OE2 | Motor **FL (FedAvg) + DP-SGD** (Flower + Opacus), **ε≤10 por accountant** | ✅ |
| OE3 | **Panel de monitoreo** (precisión/pérdida por ronda, consumo de ε, detalle por nodo) + operación (HU-012) | ✅ |
| OE4 | Evaluación sobre 3 nodos Docker non-IID, **brecha cuantificada** | ✅ ver Resultados |
| OE5 | Cuantificar el trade-off privacidad–utilidad | ✅ |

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
- **Lectura honesta:** el objetivo del prototipo era *cuantificar* el trade-off, no entregar un
  modelo clínicamente desplegable. A esta escala (20k imgs, ε≤8) la privacidad cuesta caro;
  la literatura ubica el punto favorable en volúmenes de datos mayores. (Detalle en `docs/acta_oe4_dp.md`.)

## Arquitectura

```
node_X (Flower client) → node_X_proxy (nginx, presenta node_X.crt)
    ──mTLS X.509──> aggregator_proxy (nginx, ssl_verify_client) → aggregator (Flower)
panel Streamlit ──(SQLite, flags reactivos)──> aggregator (daemon)
```

- **Camino A (mTLS via sidecars nginx):** Flower corre en claro dentro de cada frontera de confianza;
  el mTLS X.509 se termina en proxies nginx (la API de Flower no expone client-auth X.509).
- **Modelo:** ResNet-18, GroupNorm (Opacus-compat), 1 canal, 14 salidas, init ImageNet + `pos_weight`.
- **DP-SGD (transfer learning, Tramèr & Boneh 2021):** sobre el modelo completo (11M params) el ruido
  ~√d hace inviable ε≤8; se congela el backbone y se entrena bajo DP **solo head + GroupNorm affine
  (~17k params)**. Lote lógico 256 / físico 8 (`BatchMemoryManager`); accountant **PRV**.
- **Patrón reactivo (panel ↔ agregador):** el panel escribe flags en la DB (`solicitar_inicio`/
  `solicitar_detencion`); el agregador en modo `--daemon` los pollea y ejecuta. El panel no orquesta Docker.
- **Persistencia:** SQLite auditable (`experiments`, `rounds`, `node_round_metrics`, `model_evaluations`,
  `nodes`, `users`), WAL para lectura concurrente del panel.

## Stack

python 3.10 · torch 2.6 (cu124) · torchvision 0.21 · opacus 1.6 · flwr 1.30 (modo despliegue, sin Ray) ·
cryptography 46 (PKI X.509) · streamlit 1.58 + bcrypt (panel) · SQLite. Versiones pineadas en `requirements.txt`.

## Cómo correr

Requisitos: WSL2 + Docker Engine + NVIDIA Container Toolkit (GPU). Dataset en `data/` y PKI en `certs/`
(generada con `scripts/gen_certs.sh`).

```bash
# 1) Federación directa (one-shot). Baseline sin DP:
FL_ROUNDS=30 docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit

# 1b) Federación con privacidad diferencial (ε≤8):
FL_ROUNDS=30 TFG_DP=1 TFG_DP_SIGMA=1.2259 TFG_BATCH_SIZE=256 TFG_DP_HEAD_LR=0.05 TFG_EPS_BUDGET=8 \
  docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit
#   (σ se calcula con scripts/compute_sigma.py)

# 2) Evaluar el modelo final sobre el test global:
docker compose -f docker/docker-compose.yml run --rm \
  -e TFG_RUN_ID=<run_id> -e TFG_MODEL_TAG=federado_DP_eps8 evaluator

# 3) Sistema reactivo completo (panel + agregador daemon) — operación desde el panel:
docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml up --build
#   Panel: http://localhost:8501  (login inicial: operador / Cambiar123! → fuerza cambio)
#   Operador: Configurar entrenamiento → Control ▶ Iniciar → el daemon arranca; progreso en vivo.

# Panel solo-monitoreo en el host (sin escribir): streamlit run src/dashboard/app.py
```

Scripts de evaluación (OE4/P2): `scripts/partition_test.py` (test por nodo), `scripts/train_mono_nodo.py`
(mono-nodo), `scripts/evaluar_cruzada.py` (matriz aislamiento vs federación).

## Estructura

```
src/common/   model.py · dataset.py · db.py · metrics.py · seed.py · config.py · dp.py · auth.py
src/server/   server.py (Aggregator + daemon) · node_registry.py · evaluator.py
src/client/   client.py (FederatedClient: GPU lock, DP-SGD, retry)
src/dashboard/ app.py (panel: login + roles + monitoreo + operación)
docker/       Dockerfile.{server,client,dashboard} · docker-compose.yml (+ override .daemon.yml) · nginx/
scripts/      partition.py · compute_sigma.py · train_mono_nodo.py · evaluar_cruzada.py · smoke_dp.py
docs/         actas (baseline, cruzada, OE4/DP) · plan_fase6_panel.md · guion_video.md · diagrama_clases
```

