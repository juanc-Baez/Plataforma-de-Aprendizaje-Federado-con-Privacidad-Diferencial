"""
Hiperparámetros de entrenamiento — fuente única, sin torch.

Lo importan tanto el cliente (que ENTRENA con estos valores) como el agregador
(que los REGISTRA en experiments.hiperparametros). Así el acta y la base reflejan
exactamente lo que se corrió. Tunear acá (un solo lugar) + `docker compose up --build`
(el COPY de src es rápido, las deps quedan cacheadas) o por variable de entorno.
"""
import os


def _f(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _i(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


def _b(key: str, default: bool) -> bool:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() not in ("0", "false", "no", "")


SEED           = _i("TFG_SEED", 42)              # reproducibilidad
LR             = _f("TFG_LR", 1e-3)              # Adam (pico del schedule)
LR_SCHEDULE    = _b("TFG_LR_SCHEDULE", True)     # cosine decay del LR por ronda (mejor fine-tuning)
BATCH_SIZE     = _i("TFG_BATCH_SIZE", 64)        # batch lógico (DP parte en físicos de 8 con BatchMemoryManager)
AMP            = _b("TFG_AMP", True)             # mixed precision (Tensor Cores RTX 4060): +velocidad, -VRAM
CACHE_IMAGES   = _b("TFG_CACHE_IMAGES", True)    # pre-cargar el shard decodificado en RAM (clave con num_workers=0)
LOCAL_EPOCHS   = _i("TFG_LOCAL_EPOCHS", 1)       # 1 época/ronda: >1 alarga la cola del lock GPU y cruza el timeout gRPC. Compensar con MÁS rondas.
PRETRAINED     = _b("TFG_PRETRAINED", True)      # init ImageNet (palanca grande de AUC + clave para DP)
POS_WEIGHT_CAP = _f("TFG_POS_WEIGHT_CAP", 10.0)  # tope de n_neg/n_pos por clase (50 sobre-predecía positivos -> precision al piso)
NUM_WORKERS    = _i("TFG_NUM_WORKERS", 0)        # 0 OBLIGATORIO en el cliente: gRPC NO es fork-safe; workers que forkean con gRPC activo abortan (SIGABRT).
PIN_MEMORY     = _b("TFG_PIN_MEMORY", False)     # off: menos RAM fijada (el lock de GPU serializa, el overlap no aporta)

# --- Privacidad diferencial (Opacus). OFF por default -> el baseline no cambia. ---
DP_ENABLED       = _b("TFG_DP", False)              # activa DP-SGD en el cliente
DP_SIGMA         = _f("TFG_DP_SIGMA", 0.0)          # noise_multiplier FIJO (lo calcula scripts/compute_sigma.py); 0 = sin ruido
MAX_GRAD_NORM    = _f("TFG_MAX_GRAD_NORM", 1.0)     # clipping C por-muestra
TARGET_DELTA     = _f("TFG_DELTA", 1e-5)            # delta del accountant
PRESUPUESTO_EPS  = _f("TFG_EPS_BUDGET", 8.0)        # presupuesto epsilon (<=10); detiene el entrenamiento al alcanzarlo
MAX_PHYS_BATCH   = _i("TFG_MAX_PHYS_BATCH", 8)      # lote fisico de BatchMemoryManager (cabe en VRAM)
DP_PARTIAL       = _b("TFG_DP_PARTIAL", True)       # DP transfer learning: congela backbone, entrena solo head+GN (Tramer 2021). Imprescindible: full-model DP colapsa por ruido ~sqrt(d)
DP_HEAD_LR       = _f("TFG_DP_HEAD_LR", 5e-2)       # LR alto para la cabeza bajo DP (pocos params + ruido -> necesita LR mayor)


def dp_hyperparams() -> dict:
    """Lo que el agregador registra de la config DP (cuando DP_ENABLED)."""
    return {
        "dp_enabled": DP_ENABLED, "noise_multiplier": DP_SIGMA,
        "max_grad_norm": MAX_GRAD_NORM, "delta": TARGET_DELTA,
        "presupuesto_epsilon": PRESUPUESTO_EPS, "max_physical_batch": MAX_PHYS_BATCH,
    }


def training_hyperparams() -> dict:
    """Lo que el agregador registra en experiments.hiperparametros (JSON)."""
    return {
        "learning_rate": LR,
        "batch_size": BATCH_SIZE,
        "local_epochs": LOCAL_EPOCHS,
        "optimizer": "Adam",
        "pretrained": PRETRAINED,
        "pos_weight_cap": POS_WEIGHT_CAP,
        "loss": "BCEWithLogitsLoss(pos_weight=n_neg/n_pos por clase, capado)",
    }
