# Federated Learning Platform with Differential Privacy

[![tests](https://github.com/juanc-Baez/Plataforma-de-Aprendizaje-Federado-con-Privacidad-Diferencial/actions/workflows/tests.yml/badge.svg)](https://github.com/juanc-Baez/Plataforma-de-Aprendizaje-Federado-con-Privacidad-Diferencial/actions/workflows/tests.yml)

**English** · [Español](README.es.md)

Final degree project (Software Engineering, Universidad Siglo 21). A prototype that lets
healthcare institutions jointly train a diagnostic model on chest X-rays (NIH ChestX-ray14,
14 multi-label pathologies) **without sharing patient data**: only model parameters travel,
over mutual TLS with X.509 certificates, and training runs under **verifiable differential
privacy** with an enforced ε budget.

Additional material (Google Drive, in Spanish):
https://drive.google.com/file/d/1lTr-TuGEzhH6EWUYK3aFurH4JRAYZWWi/view?usp=sharing

Code comments, commit messages and the evaluation reports in `docs/` are in Spanish.

## What the prototype does

This repository is the software artifact of the project. The thesis itself (theoretical
framework, methodology, cost and risk analysis, conclusions) is broader than this code; the
table below lists what the prototype implements.

| Capability | What it does | Status |
|---|---|---|
| Consortium governance | Node authentication with **mTLS X.509** (3 nodes) | ✅ `verify=SUCCESS` on all 3 nodes |
| Training engine | **Federated learning (FedAvg) + DP-SGD** (Flower + Opacus), ε tracked by an accountant and capped at ≤ 10 | ✅ |
| Monitoring and operations panel | Per-round accuracy and loss, ε consumption, per-node detail, role-based access | ✅ |
| Quantitative evaluation | 3 non-IID Docker nodes; **isolation vs. federation vs. privacy gap measured** | ✅ see Results |

## Results (global test set, 25,596 images)

| Training regime | Macro AUC | Status | Final ε |
|---|---|---|---|
| Isolated (node_2, scarce data) | 0.596 | — | — |
| Federated **without** differential privacy (30 FedAvg rounds) | **0.660** | completed | — |
| Federated **with** differential privacy (budget ε ≤ 8) | **0.547** | stopped on privacy budget | 7.996 |

- **Value of collaboration:** federation improves on isolated training, with the largest gain
  for the node with the least data (node_2: 0.596 → 0.650, +0.054). In the 4×4 cross-evaluation,
  the federated model wins or ties on every test partition.
- **Cost of privacy:** −0.112 macro AUC (0.660 → 0.547). The budget was respected and the system
  **stopped on its own** when it ran out. The cost is not uniform: rare pathologies are hit
  hardest (Hernia 0.356 vs. Effusion 0.623).
- **Scope:** the goal was to *quantify* the privacy/utility trade-off, not to deliver a clinically
  deployable model. At this scale (20k training images, ε ≤ 8) privacy is expensive; the
  literature places the favorable regime at much larger data volumes. Details in
  `docs/acta_oe4_dp.md`.

## Architecture

```
node_X (Flower client) → node_X_proxy (nginx, presents node_X.crt)
    ──mTLS X.509──> aggregator_proxy (nginx, ssl_verify_client) → aggregator (Flower)
Streamlit panel ──(SQLite, reactive flags)──> aggregator (daemon)
```

- **mTLS through nginx sidecars:** Flower runs in plain gRPC inside each trust boundary; X.509
  mutual TLS is terminated by nginx proxies, because Flower's API does not expose X.509 client
  authentication.
- **Model:** ResNet-18 with GroupNorm (required by Opacus), 1 input channel, 14 outputs,
  ImageNet initialization and per-class `pos_weight`.
- **DP-SGD with transfer learning (Tramèr & Boneh, 2021):** on the full model (11.2M parameters)
  the noise grows with √d and makes ε ≤ 8 unworkable, so the backbone is frozen and only the
  head plus the GroupNorm affine parameters (~17k) are trained under DP. Logical batch 256,
  physical batch 8 (`BatchMemoryManager`), **PRV** accountant, σ = 1.2259, δ = 1e-5, clipping 1.0.
- **Reactive panel ↔ services pattern:** the panel writes request flags to the database
  (`solicitar_inicio` / `solicitar_detencion` / `solicitar_evaluacion`, i.e. start / stop /
  evaluate); the aggregator and the evaluator run in `--daemon` mode, poll those flags and act
  on them. The panel never calls Docker directly.
- **Persistence:** auditable SQLite (`experiments`, `rounds`, `node_round_metrics`,
  `model_evaluations`, `nodes`, `users`, ...) in WAL mode so the panel can read while training
  writes.
- **Panel security:** bcrypt password hashes, complexity rules, lockout after 5 failed attempts,
  two roles (operator and read-only auditor), forced password change on first login.

## Stack

Python 3.10 · PyTorch 2.6 (CUDA 12.4) · torchvision 0.21 · Opacus 1.6 · Flower 1.30 (deployment
mode, no Ray) · cryptography 46 (X.509 PKI) · Streamlit 1.58 + bcrypt (panel) · SQLite ·
Docker Compose (9 services) · nginx. Versions are pinned in `requirements.txt`.

## Running it

### Requirements
- **OS:** WSL2 (Windows) or Ubuntu 22.04+
- **Docker Engine** + NVIDIA Container Toolkit (a GPU is required)
- **OpenSSL** (to generate the certificates)

### First-time setup

```bash
# 1) Generate the mTLS PKI: creates certs/ (git-ignored; never share the .key files)
bash scripts/gen_certs.sh

# 2) Download the dataset (NIH ChestX-ray14, 112k images) from Kaggle:
#    https://www.kaggle.com/datasets/khanfashee/nih-chest-x-ray-14-224x224-resized
#    Save it under data/images-224/ and partition it (patient-level split):
python scripts/partition.py
#    Produces data/manifest.json (tracked in git)
```

### Running (from the repository root)

```bash
# A. Federated baseline, without differential privacy
FL_ROUNDS=30 docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit

# B. Federated training with differential privacy (ε ≤ 8)
FL_ROUNDS=30 TFG_DP=1 TFG_DP_SIGMA=1.2259 TFG_BATCH_SIZE=256 TFG_DP_HEAD_LR=0.05 TFG_EPS_BUDGET=8 \
  docker compose -f docker/docker-compose.yml up --build --abort-on-container-exit
# TFG_DP_SIGMA is optional. If omitted, every node derives the same σ at runtime from the
# budget and the real shard size (same formula as scripts/compute_sigma.py). Set it only to
# reproduce a known σ.

# C. Evaluate the final model on the global test set (report in docs/acta_oe4_dp.md)
docker compose -f docker/docker-compose.yml run --rm evaluator

# D. Full interactive system: operations panel + aggregator daemon
#    (recommended for a demo: live convergence and ε consumption)
docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml up --build

#    Then open http://localhost:8501
#    First login: user "operador". The initial password is read from TFG_ADMIN_PASSWORD;
#    if it is not set, the panel generates one and prints it to
#    `docker compose -f docker/docker-compose.yml logs dashboard`.
#    It must be changed on first login.
#    Operator flow: configure (with or without DP) → start (the daemon launches the 3 nodes)
#    → live monitoring → model evaluation. Evaluation is requested from the panel; to have
#    it run automatically, start the evaluator in daemon mode:
docker compose -f docker/docker-compose.yml -f docker/docker-compose.daemon.yml \
  --profile tools up --build -d evaluator
```

Cross-evaluation scripts (isolation vs. federation): `scripts/partition_test.py` (per-node test
sets), `scripts/train_mono_nodo.py` (single-node training), `scripts/evaluar_cruzada.py`
(isolation vs. federation matrix).

### Tests

The test suite covers DP accounting, persistence, authentication and the aggregator wiring.
It runs on CPU and does not need the dataset:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install opacus==1.6.0 flwr==1.30.0 bcrypt==5.0.0 numpy==2.2.6 scipy==1.15.3 pillow==12.2.0 pytest
pytest -q
```

CI runs the same suite on every push (`.github/workflows/tests.yml`), with CPU-only PyTorch.

## Repository layout

```
src/common/    model.py · dataset.py · db.py · metrics.py · seed.py · config.py · dp.py ·
               auth.py · torch_utils.py
src/server/    server.py (aggregator + daemon) · node_registry.py · evaluator.py (+ daemon)
src/client/    client.py (FederatedClient: GPU lock, DP-SGD, retry/reconnect)
src/dashboard/ app.py (panel: login, roles, monitoring, operations)
docker/        Dockerfile.{server,client,dashboard} · docker-compose.yml (+ .daemon.yml override) · nginx/
scripts/       partition.py · compute_sigma.py · train_mono_nodo.py · evaluar_cruzada.py · smoke_dp.py
tests/         pytest: DP accounting, persistence, auth, aggregator wiring
docs/          evaluation reports (baseline, cross-evaluation, DP) · resultado_evaluacion_cruzada.json
```

## License

MIT. See [LICENSE](LICENSE).
