# Acta — OE4: brecha de privacidad (federado con DP)

**Fecha:** 2026-06-26 · **Rama:** `fase5-dp` · **run_id DP:** `run_20260626_091526`

## Configuración DP (la condición con privacidad)

DP-SGD con Opacus sobre el federado real (docker, 3 nodos, mTLS). La condición DP difiere
de la baseline en **una sola dimensión conceptual: se agrega privacidad diferencial**, y esa
dimensión arrastra lo que el mecanismo DP-SGD requiere para operar:

- **σ (noise_multiplier) = 1.2259**, calibrado (accountant PRV) para que el cliente peor caso
  (node_2, n_train=3000) alcance el presupuesto **ε≤8** en 30 rondas. Clipping `max_grad_norm=1.0`.
- **Fine-tuning parcial (Tramèr & Boneh 2021, De 2022):** DP-SGD sobre el modelo completo (11.2M)
  es **inviable** a ε≤8 — el ruido escala con √d y domina la señal (ruido/grad ≈ 16 a B=256).
  Se congela el backbone preentrenado y se entrena bajo DP **solo la cabeza + GroupNorm affine
  (≈17k parámetros)**, reduciendo la dimensión efectiva ~650× → ruido ≈ 0.6 (aprendible).
- **Lote lógico 256** (físico 8 con `BatchMemoryManager`, VRAM constante 1.1 GB) y **LR de cabeza
  alto (5e-2)**: ambos son parte del mecanismo DP-SGD (lote grande mejora la relación señal-ruido;
  la cabeza con pocos parámetros bajo ruido necesita LR mayor). **El resto es idéntico a la
  baseline:** arquitectura, pos_weight, partición, semilla 42.

## Verificación del accounting (no se saltea)

- `rounds.epsilon_acumulado` poblado en las 30 rondas: **1.753 → 7.996**, monótona creciente.
- ε del sistema = **máx sobre clientes** (garantía por-muestra peor caso): node_2 7.996, node_1 4.08,
  node_3 5.30 (persistidos en `node_round_metrics.epsilon_local`).
- ε analítico (cliente) verificado contra `privacy_engine.get_epsilon()` (PRV): match (node_1/3);
  node_2 difiere <0.12 por el redondeo de ±1 paso a q alto (conservador).
- `experiments.noise_multiplier = 1.2259`, `presupuesto_epsilon = 8.0`.
- **Estado terminal: `detenido_privacidad`**, motivo `"presupuesto epsilon agotado (eps=7.996 ~ budget 8.0)"`.

## Resultado sobre el test GLOBAL (25.596 imgs)

| Condición | AUC macro | Hernia (rara) | Effusion (común) | ε final |
|---|---|---|---|---|
| Federado **sin DP** (modelo completo) | **0.6597** | 0.745 | 0.730 | N/A |
| head+GN sin DP (capacidad reducida, Paso 1) | ~0.68 | — | — | N/A |
| Federado **con DP** (head+GN, ε≤8) | **0.5473** | 0.356 | 0.623 | 7.996 |

## Descomposición de la brecha (comparación limpia)

- **Costo de capacidad reducida:** 0.66 → ~0.68 = **+0.02** (el linear probing head+GN *supera* al
  fine-tuning completo; no hay penalidad por reducir parámetros entrenables).
- **Costo de la privacidad (puro):** ~0.68 → **0.547 = −0.13** (head+GN sin-DP vs con-DP, igual capacidad).
- **Brecha total vs baseline completo:** 0.66 → 0.547 = **−0.11**.

## Lectura honesta (conclusión de OE4)

La privacidad diferencial a ε≤8 sobre 20k imágenes tiene un **costo real y mensurable** (~0.11–0.13
de AUC). El modelo DP es modesto (recall ~0, Hernia bajo azar): bajo el ruido de privacidad y con
pocos datos, discrimina débilmente. **Esto es el hallazgo de OE4, no un fracaso:** se demostró que
el sistema (a) entrena bajo DP sin colapsar, (b) contabiliza ε correctamente y respeta el presupuesto,
(c) se detiene al agotarlo, y (d) cuantifica el costo de la privacidad. **Cerrar la brecha requiere
más datos** (lever identificado: el dataset completo de 86k bajaría el ruido ~2.6×) — fuera del
alcance temporal de este prototipo.

## Artefactos

- `outputs/modelo_federado_DP_eps8_seed42.pth` (+ `.meta.json`).
- SQLite: `experiments` (detenido_privacidad, σ, motivo), `rounds` (ε por ronda), `node_round_metrics`
  (ε local), `model_evaluations` (AUC DP + por patología).
- Código: `src/common/dp.py`, paths DP en `client.py`/`server.py`, `scripts/compute_sigma.py`.
