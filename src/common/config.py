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


SEED           = _i("TFG_SEED", 42)              # reproducibilidad (Acta §1.1)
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
