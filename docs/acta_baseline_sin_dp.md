# Acta de Baseline — Federado sin DP

**Tag git:** `baseline-sin-dp` (commit `abe70f9`)
**run_id:** `run_20260624_163117`
**Fecha de cierre del acta:** 2026-06-25

Este baseline es el punto de comparación congelado para OE4: el costo de la privacidad
se medirá como `AUC(sin DP) − AUC(con DP)`, y el de la federación/aislamiento contra los
modelos mono-nodo de la evaluación cruzada. **Número autoritativo: AUC macro sobre el test
GLOBAL** (no el AUC de validación por ronda).

## 1. Configuración (la "receta", §1.1–1.2)

| Ítem | Valor |
|---|---|
| Arquitectura | ResNet-18, GroupNorm (BN→GN vía Opacus `ModuleValidator.fix`), 1 canal, 14 salidas |
| Parámetros | 11.177.422 |
| Init | ImageNet preentrenado (`pretrained=True`); conv1 RGB→1 canal promediado |
| Pérdida | `BCEWithLogitsLoss(pos_weight=n_neg/n_pos por clase, capado a 10)` |
| Optimizador | Adam, LR=1e-3 con cosine decay por ronda (piso 5%) |
| Batch | 64 (lógico) · AMP on · `cache_images` on · `num_workers=0` |
| Federación | Flower FedAvg, 3 nodos, 30 rondas, 1 época local/ronda |
| Partición | non-IID por paciente, P_HOME=0.65, JS media=0.054 (manifest `_meta`) |
| Semilla | 42 (`seed.py`: Python/NumPy/torch CPU+CUDA + cuDNN determinista) |
| Privacidad | **NINGUNA** (sin Opacus); `noise_multiplier`, `epsilon_acumulado` = NULL |

> **Nota — checkpoint BiT descartado (timebox Paso 1):** se evaluó reemplazar el backbone
> por BiT (ResNetV2-50x1, GroupNorm+Weight Standardization nativos) buscando un init que
> sobreviviera a Opacus. Pasó todos los gates técnicos (1 canal, `ModuleValidator` 0 incompat.,
> Opacus sobre StdConv2d OK, VRAM con DP = 1.9 GB), pero **no superó el AUC**: ambas variantes
> (`goog_in21k_ft_in1k` y `goog_in21k` 224-nativo) arrancaron igual o peor que el ResNet-18
> (época 1 ≈ 0.51–0.57 vs ~0.59) y empataban/quedaban por debajo de 0.66 a 8 épocas
> centralizado. Causa: los features preentrenados sobre ImageNet-21k natural no transfieren
> a radiografías en gris en este régimen. Se abortó sin tocar el repo.

## 2. Resultado sobre el test GLOBAL (25.596 imágenes, split oficial NIH)

| Métrica | Valor |
|---|---|
| **AUC macro** | **0.6597** |
| Accuracy | 0.8081 |
| Precision macro | 0.1014 |
| Recall macro | 0.2914 |
| F1 macro | 0.1435 |
| Loss | 0.4120 |

### AUC por patología (con positivos en el test)

| Patología | AUC | Positivos | | Patología | AUC | Positivos |
|---|---|---|---|---|---|---|
| Edema | 0.761 | 925 | | Atelectasis | 0.655 | 3255 |
| Hernia (rara) | 0.745 | **86** | | Infiltration | 0.627 | 6088 |
| Effusion (común) | 0.730 | 4648 | | Pneumonia | 0.607 | 477 |
| Fibrosis | 0.722 | 435 | | Emphysema | 0.600 | 1093 |
| Pneumothorax | 0.698 | 2661 | | Cardiomegaly | 0.593 | 1065 |
| Consolidation | 0.684 | 1815 | | Nodule | 0.582 | 1615 |
| Pleural_Thickening | 0.656 | 1143 | | Mass | 0.576 | 1712 |

Las 14 clases tienen positivos en el test global → ningún AUC es None. (En la cruzada,
algunas clases raras como Hernia/Fibrosis pueden faltar en el test de un nodo → su AUC
sale None y el macro promedia solo las válidas.)

### Convergencia (AUC de validación federada por ronda — monitoreo, NO autoritativo)

30/30 rondas con `auc_global` poblado en SQLite. Trayectoria: ronda 1 = 0.583 → ronda 30 = 0.703.
El "0.70" es este AUC de validación por ronda; el **autoritativo es 0.66 sobre el test global**.

## 3. Operacionales (§3)

| Ítem | Valor |
|---|---|
| Tiempo total (30 rondas) | ~1238 s (`fecha_inicio` 16:31:17 → `fecha_fin` 16:51:55, run_20260624) |
| VRAM | RTX 4060, ~6.6 GB útiles; lock de GPU serializa los 3 nodos |
| Stack | `requirements.txt` del commit `abe70f9` (sin opacus activo, sin timm) |

## 4. Artefactos persistidos

- `outputs/tfg.db` — SQLite: `experiments` (estado=completado), `rounds` (30, AUC poblado,
  epsilon NULL), `node_round_metrics`, `model_evaluations` (AUC 0.6597 + por patología).
- `outputs/modelo_federado_sinDP_seed42.pth` (+ `.meta.json`) — pesos finales, nomenclatura
  por condición. (Copia idéntica del original `modelo_baseline_sinDP_seed42.pth` referenciado
  en la DB; se conserva el original para no romper esa referencia.)

## 5. Verificación (puerta del Paso 2 — no se saltea)

- ✅ `rounds.auc_global` poblado en las 30 rondas (0 nulos).
- ✅ `model_evaluations` con AUC global-test + AUC por patología + positivos.
- ✅ `git tag baseline-sin-dp` sobre el commit que contiene la receta.
- ✅ Working tree limpio.
