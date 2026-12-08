"""
Valores por defecto de los hiperparámetros, sobreescribibles por variable de entorno.

Los usan el nodo para entrenar y el agregador para registrarlos en el experimento,
así la base guarda lo mismo que se corrió. No importa torch. Lo que se elige en el
panel tiene prioridad sobre estos valores.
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


SEED           = _i("TFG_SEED", 42)              # semilla, para que las corridas sean reproducibles
LR             = _f("TFG_LR", 1e-3)              # Adam, pico del coseno
LR_SCHEDULE    = _b("TFG_LR_SCHEDULE", True)     # decaimiento coseno del LR a lo largo de las rondas
BATCH_SIZE     = _i("TFG_BATCH_SIZE", 64)        # lote lógico; con DP se parte en lotes físicos de MAX_PHYS_BATCH
AMP            = _b("TFG_AMP", True)             # precisión mixta: más rápido y menos VRAM
CACHE_IMAGES   = _b("TFG_CACHE_IMAGES", True)    # tener el shard decodificado en RAM (con num_workers=0 se nota)
LOCAL_EPOCHS   = _i("TFG_LOCAL_EPOCHS", 1)       # con más de 1 la espera por la GPU supera el timeout de gRPC; mejor más rondas
PRETRAINED     = _b("TFG_PRETRAINED", True)      # pesos de ImageNet; sube bastante el AUC y con DP es necesario
POS_WEIGHT_CAP = _f("TFG_POS_WEIGHT_CAP", 10.0)  # tope de n_neg/n_pos por clase; con 50 predecía casi todo positivo
NUM_WORKERS    = _i("TFG_NUM_WORKERS", 0)        # en el nodo tiene que ser 0: los workers hacen fork con gRPC activo y el proceso aborta
PIN_MEMORY     = _b("TFG_PIN_MEMORY", False)     # el lock de GPU serializa a los nodos, así que no aporta

# Privacidad diferencial. Apagada por defecto; el panel la activa por experimento.
DP_ENABLED       = _b("TFG_DP", False)              # entrenar con DP-SGD en el modo one-shot
DP_SIGMA         = _f("TFG_DP_SIGMA", 0.0)          # sigma forzado; 0 = cada nodo lo calcula a partir del presupuesto
MAX_GRAD_NORM    = _f("TFG_MAX_GRAD_NORM", 1.0)     # recorte del gradiente por muestra
TARGET_DELTA     = _f("TFG_DELTA", 1e-5)            # delta de la garantía (ε, δ)
PRESUPUESTO_EPS  = _f("TFG_EPS_BUDGET", 8.0)        # máximo 10; al alcanzarlo se deja de entrenar
MAX_PHYS_BATCH   = _i("TFG_MAX_PHYS_BATCH", 8)      # lote físico de BatchMemoryManager, para que entre en la VRAM
DP_PARTIAL       = _b("TFG_DP_PARTIAL", True)       # entrenar solo fc y GroupNorm bajo DP (ver dp.set_finetune_scope)
DP_HEAD_LR       = _f("TFG_DP_HEAD_LR", 5e-2)       # con pocos parámetros y ruido hace falta un LR más alto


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
