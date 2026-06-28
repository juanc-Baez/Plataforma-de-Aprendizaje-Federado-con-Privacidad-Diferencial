# Guión del video — Plataforma FL con Privacidad Diferencial

## Intro
**Sistema de Aprendizaje Federado con Privacidad Diferencial para diagnóstico en imágenes médicas.**

---

## PANTALLA 1: Login
- Usuario: `operador`
- Contraseña: `Cambiar123!`
- **Qué es:** Control de acceso con autenticación bcrypt. Roles: operador (acciones) y auditor (solo lectura).

---

## PANTALLA 2: Cambio de contraseña forzado
- "Es tu primer ingreso. Definí una contraseña nueva."
- **Qué es:** Política de seguridad — el operador inicial no puede tener contraseña por defecto.

---

## PANTALLA 3: Configuración (crear entrenamiento)
**Sección 1: Identificación**
- Nombre: "Federado FedAvg" (identificador legible)
- run_id: autogenerado (identificador único del experimento)
- Descripción: opcional

**Sección 2: Hiperparámetros del modelo**
| Parámetro | Significado |
|---|---|
| **Rondas federadas** | Cuántas iteraciones hará el federado. Cada ronda = todos los nodos entrenan sus datos locales 1 época. |
| **Tasa de aprendizaje (LR)** | Tamaño del paso del optimizador. Valores típicos: 1e-3 (lento, seguro) a 1e-1 (rápido, inestable). |
| **Tamaño de batch** | Cuántas imágenes ve el modelo antes de un paso de gradiente. Batch grande = más VRAM, pero mejor convergencia. |
| **Épocas locales** | Cuántas pasadas hace CADA nodo por sus datos en cada ronda (típico: 1). |

**Sección 3: Privacidad diferencial**
| Parámetro | Significado |
|---|---|
| **Habilitar DP** | Checkbox — si está ON, el entrenamiento añade ruido a los gradientes para garantizar privacidad. |
| **Presupuesto ε (epsilon)** | Presupuesto total de privacidad (0 a 10). Menor = más privado pero menos preciso. Típico: 8. |
| **Delta (δ)** | Probabilidad de falla de la garantía. Fijo en 1e-5 (estándar). |
| **Norma máxima de gradiente (C)** | Clipping — trunca los gradientes para acotar el ruido. Típico: 1.0. |
| **Multiplicador de ruido (σ)** | Cuánto ruido se añade. Se calcula automáticamente para cumplir el presupuesto ε. Mayor σ = mejor privacidad, peor precisión. |

**Sección 4: Nodos participantes**
- Checkboxes de todas las instituciones registradas.
- Cada nodo participa en el entrenamiento federado sin compartir sus datos.

**Botón "Crear entrenamiento"**
- Guarda la configuración en estado "Configurado".
- Listo para ser iniciado desde Monitoreo.

---

## PANTALLA 4: Gobernanza (Nodos del consorcio)
**Qué es:** Padrón de instituciones autorizadas.

**Botones:**
- **+ Registrar nodo:** abre un formulario para agregar una nueva institución.
- **Exportar listado (.csv):** descarga el padrón.

**Tabla:**
| Columna | Significado |
|---|---|
| Nodo | Identificador (node_1, node_2, node_3). |
| Huella del certificado | SHA-256 del X.509 del nodo. Identidad criptográfica única. |
| Fecha de alta | Cuándo se registró. |
| Estado | "Activo" si participó en la última ronda; "Inactivo" si no. |
| Última participación | En qué ronda participó por última vez. |

**Cómo registrar un nodo:**
1. Click en "+ Registrar nodo"
2. Ingresar identificador (ej. "node_4")
3. Subir certificado .crt (X.509 emitido por la CA del consorcio)
4. Sistema extrae automáticamente la huella SHA-256
5. La autenticación mTLS verifica el certificado en cada conexión

**Actividad reciente:**
- Log de las últimas 12 participaciones de nodos.

---

## PANTALLA 5: Monitoreo (entrenamiento en curso)

### Header
- Título y metadatos: run_id, número de nodos, fecha de inicio.
- Badge de estado: "En Ejecución" (verde), "Completado" (azul), "Detenido" (rojo).
- Botón "Refrescar" (actualiza la vista).

### Botones de control (solo operador)
- **Iniciar:** solo activo si el estado es "Configurado". Pasa a "En Ejecución".
- **Detener:** detiene prematuramente el entrenamiento.

### 4 KPIs

| KPI | Significado |
|---|---|
| **Precisión global (AUC)** | Area Under ROC Curve. Métrica multi-label de precisión (0-1; 1=perfecto). Se calcula sobre el conjunto de validación federado. Delta muestra el cambio vs. ronda anterior. |
| **Pérdida global** | Cross-entropy loss (BCE). Indicador de error. Menor = mejor. Delta inverso (rojo si sube = peor). |
| **ε consumido** | Presupuesto de privacidad usado hasta ahora. Solo visible si DP está habilitado. Muestra % vs. presupuesto total. |
| **Nodos última ronda** | Cuántos nodos participaron en la última ronda (robustez de la federación). |

---

## PANTALLA 5.1: Tab "Convergencia"
**Dos gráficos:**
1. **AUC por ronda:** línea azul mostrando cómo sube la precisión conforme avanzan las rondas.
2. **Pérdida por ronda:** línea naranja mostrando cómo baja el error.

**Tabla expandible:** detalle numérico de todas las rondas (número, AUC, loss, ε acumulado, estado).

---

## PANTALLA 5.2: Tab "Privacidad diferencial"
**Solo visible si DP está habilitado.**

**Gráfico: Consumo de ε por ronda**
- Línea morada mostrando ε acumulado conforme avanza el entrenamiento.
- Línea roja: límite del presupuesto (ej. ε ≤ 8).
- Línea naranja punteada: advertencia 80% del presupuesto.
- Cuando ε toca el límite, el sistema detiene el entrenamiento automáticamente.

**Card: Estado de privacidad**
- Barra de progreso del presupuesto consumido.
- Color: verde (<80%), naranja (80-99%), rojo (≥100%).
- Métrica: σ (noise_multiplier) usado en el entrenamiento.
- Caption: "% consumido" y "rondas restantes".

---

## PANTALLA 5.3: Tab "Nodos"
**Selector:** elige un nodo para inspeccionar.

**Card: Identidad del nodo**
- Nombre (node_1, node_2, node_3).
- Huella del certificado (truncada).
- Fecha de alta.
- Participación: "X / Y rondas".

**Gráfico: Pérdida local por ronda**
- Cómo evolucionó el error en los datos locales de ese nodo.

**Gráfico: ε local acumulado (si DP)**
- Cómo consumió presupuesto ese nodo específicamente.
- Max de todos los nodos = ε global (worst-case model).

---

## PANTALLA 5.4: Tab "Evaluación del modelo"
**Requisito:** entrenamiento completado + servicio evaluador ejecutado.

**Metadatos:**
| Campo | Qué es |
|---|---|
| Arquitectura | ResNet-18 (11M parámetros, entrada 224×224 en escala de grises). |
| Parámetros | Número total de pesos entrenables. |
| Fecha de evaluación | Cuándo se corrió la evaluación en el test global. |
| Botón "Descargar pesos" | Descarga el .pth (modelo entrenado). |

**4 métricas de evaluación (calculadas en test global):**
- **AUC macro:** promedio de AUC sobre las 14 patologías.
- **Precisión macro:** promedio de precision (TP/(TP+FP)).
- **Recall macro:** promedio de recall (TP/(TP+FN)).
- **F1 macro:** media armónica de precision y recall.

**Barras AUC por patología:**
- Una barra por cada patología (Infiltration, Cardiomegaly, etc.).
- Altura = AUC de esa patología (0-1).
- Ordenadas de mayor a menor.

**Tabla: Comparación de condiciones**
- Aislado (datos propios) | AUC | ε
- Aislado (datos ajenos) | AUC | ε
- Federado sin privacidad | AUC | —
- Federado con privacidad | AUC | ≤8

Esta tabla responde la pregunta central: **¿Cuál es el costo de la federación? ¿Cuál es el costo de la privacidad?**

---

## Flujo del video recomendado

1. **Login** → cambio de contraseña (1 min)
2. **Configuración** → crear un entrenamiento SIN DP (mostrar el toggle nuevo) (2 min)
3. **Gobernanza** → mostrar padrón vacío, explicar registro de nodo (cómo funciona mTLS) (1 min)
4. **Monitoreo** → entrenamiento en curso:
   - Header y KPIs (1 min)
   - Tab Convergencia: gráficos de AUC y loss (1 min)
   - Tab Privacidad: explicar que está vacío porque no usamos DP en este run (30 seg)
5. **[Salto a entrenamiento con DP completado]** → mostrar:
   - Tab Privacidad: curva ε tocando el presupuesto (1 min)
   - Tab Nodos: detallar la participación de un nodo (1 min)
   - Tab Evaluación: tabla de comparación OE4 (2 min)

**Duración total:** 10-12 minutos.

---

## Notas técnicas para el video

- **Loss vs AUC:** Loss es el valor crudo de error (BCE); AUC es la métrica normalizada e interpretable (0-1, estándar en medicina).
- **DP-SGD:** agrega ruido gaussiano a los gradientes. El ruido impide que un atacante invierta el modelo para recuperar datos de entrenamiento.
- **Federado:** cada nodo entrena CON SUS DATOS LOCALES; solo viajan PARÁMETROS al agregador, nunca imágenes.
- **mTLS:** cada conexión de un nodo es verificada contra un certificado X.509. Garantiza que solo nodos autorizados puedan participar.
