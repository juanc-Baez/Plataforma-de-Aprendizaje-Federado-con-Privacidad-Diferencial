# Acta — Evaluación cruzada (OE4 / P2: costo del aislamiento, valor de la federación)

**Fecha:** 2026-06-25 · **Artefacto de datos:** `outputs/resultado_evaluacion_cruzada.json`
(copia tracked en `docs/resultado_evaluacion_cruzada.json`)

## Diseño

4 modelos × 4 test sets. Modelos: 3 mono-nodo (cada uno entrenado SOLO con su shard,
receta idéntica al baseline: ResNet-18 GroupNorm preentrenado, 30 épocas, pos_weight,
seed 42) + el federado sin DP. Test sets: `test_node_1/2/3` (el test global ruteado por
nodo con el mismo proceso P_HOME=0.65 que los shards de train) + `test` global.

## Matriz (AUC macro)

| Modelo | test_node_1 | test_node_2 | test_node_3 | test global |
|---|---|---|---|---|
| solo_node_1 | **0.658** | 0.650 | 0.642 | 0.651 |
| solo_node_2 | 0.600 | **0.596** | 0.601 | 0.598 |
| solo_node_3 | 0.631 | 0.648 | **0.652** | 0.642 |
| **federado** | **0.667** | **0.650** | **0.661** | **0.660** |

(negrita en diagonal = test propio de cada mono; el federado gana o empata en toda columna.)

## Hallazgos

**1. La federación domina al aislamiento en todas las distribuciones.** El federado
rinde ≥ todos los mono-nodo en todos los test sets, **incluido el test propio de cada
nodo**. Lift en cancha propia: node_1 +0.010, node_3 +0.009, **node_2 +0.054**.

**2. El costo del aislamiento se manifiesta de DOS formas distintas** (el promedio macro
0.007 las aplana):
- **Domain shift de etiquetas** — node_1 y node_3 (datos suficientes) caen fuera de su
  distribución: node_1 0.658 propio → 0.642 en test_node_3 (−0.016); node_3 0.652 → 0.631 (−0.021).
- **Déficit de capacidad** — node_2 (3.3k imgs) rinde ~0.60 en *todas* las distribuciones:
  no es que generalice, es que tiene pocos datos. La federación lo corrige (+0.054 en su test).

**3. A nivel patología-hogar, la federación mejora las especialidades de cada nodo**
(donde el macro promedia y oculta el efecto):
- node_1: Infiltration +0.025, Pneumonia +0.028, Consolidation +0.017, Edema +0.009.
- node_2: Effusion **+0.081**, Pleural_Thickening **+0.095**, Atelectasis **+0.073** (Cardiomegaly −0.027, excepción).
- node_3: **Hernia (rara) +0.069** (0.764→0.834), Pneumothorax +0.039, Fibrosis +0.032, Nodule +0.024, Mass +0.018.

El mayor beneficio es para el nodo con menos datos y para patologías raras —
exactamente el valor de la diversidad que aporta la federación (P2).

## Encuadre del resultado

El gap OOD es modesto **por diseño**: el non-IID es un sesgo de etiqueta leve (P_HOME=0.65,
JS=0.054) sobre datos de una sola institución (NIH) → no hay domain shift de scanner/hospital
como en Zech 2018. Se reporta el efecto real (mensurable pero leve a nivel macro, claro a
nivel patología-hogar), no uno exagerado. Subir P_HOME daría un gap mayor pero rompería el
realismo "hospital general" (decisión de diseño cerrada; ver el análisis del trade-off
en el comentario de P_HOME en `scripts/partition.py`).

## Caveat metodológico

Algunas clases raras pueden tener pocos/ningún positivo en el test de un nodo; el AUC macro
de `metrics.py` devuelve None para esas y promedia solo las válidas. En esta partición todas
las clases tuvieron positivos en los 3 test_node (Hernia 27/29/30), así que no hubo None.
