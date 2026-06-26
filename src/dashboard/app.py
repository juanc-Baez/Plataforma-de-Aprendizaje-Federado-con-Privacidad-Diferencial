"""
Panel de monitoreo (OE3) — Streamlit, lectura READ-ONLY del SQLite auditable.

Paneles:
  1. Resumen del experimento (estado, presupuesto epsilon, ruido, motivo).
  2. Convergencia por ronda (AUC de validacion federada + perdida).
  3. HU-09 Privacidad: epsilon acumulado vs presupuesto por ronda (grafico central de OE3).
  4. Detalle por nodo (participacion + num_samples + perdida local).
  5. Tabla comparativa OE4 (aislamiento vs federacion vs privacidad).

Uso:  streamlit run src/dashboard/app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import db  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs"
BASELINE_RUN = "run_20260624_163117"   # baseline federado sin DP (tag baseline-sin-dp)

st.set_page_config(page_title="FL + DP — Monitoreo (OE3)", layout="wide")
st.title("Aprendizaje Federado con Privacidad Diferencial — Panel de monitoreo")


def _meta(tag: str) -> dict | None:
    p = OUT / f"modelo_{tag}_seed42.meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def _cross() -> dict | None:
    p = OUT / "resultado_evaluacion_cruzada.json"
    if not p.exists():
        p = Path(__file__).resolve().parents[2] / "docs" / "resultado_evaluacion_cruzada.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------------- Selector de experimento ----------------
exps = db.list_experiments()
if not exps:
    st.warning("No hay experimentos en la base. Corré la federación primero.")
    st.stop()
labels = {f"{e['run_id']}  ·  {e['estado']}": e["run_id"] for e in exps}
sel = st.sidebar.selectbox("Experimento", list(labels))
run_id = labels[sel]
exp = db.get_experiment(run_id)
rounds = db.get_rounds(run_id)
nodes = db.get_node_metrics(run_id)
ev = db.get_evaluation(run_id)
hp = exp.get("hiperparametros", {}) if exp else {}
es_dp = exp and exp.get("noise_multiplier") is not None

# ---------------- 1. Resumen ----------------
st.header("1. Resumen del experimento")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Estado", exp["estado"])
c2.metric("Presupuesto ε", f"{exp['presupuesto_epsilon']:.1f}")
c3.metric("Ruido (σ)", f"{exp['noise_multiplier']:.3f}" if exp["noise_multiplier"] else "— (sin DP)")
c4.metric("AUC test (macro)", f"{ev['auc_global']:.4f}" if ev and ev.get("auc_global") else "—")
eps_final = max((r["epsilon_acumulado"] for r in rounds if r["epsilon_acumulado"] is not None), default=None)
c5.metric("ε final", f"{eps_final:.3f}" if eps_final is not None else "—")
if exp.get("motivo_finalizacion"):
    st.error(f"⏹  Motivo de finalización: **{exp['motivo_finalizacion']}**")

# ---------------- 2. Convergencia ----------------
st.header("2. Convergencia por ronda")
if rounds:
    df = pd.DataFrame(rounds).set_index("numero_ronda")
    cc1, cc2 = st.columns(2)
    if df["auc_global"].notna().any():
        cc1.subheader("AUC de validación federada")
        cc1.line_chart(df[["auc_global"]])
    if df["loss_global"].notna().any():
        cc2.subheader("Pérdida global")
        cc2.line_chart(df[["loss_global"]])

# ---------------- 3. HU-09 Privacidad ----------------
st.header("3. Privacidad diferencial — consumo de ε (HU-09)")
if es_dp and any(r["epsilon_acumulado"] is not None for r in rounds):
    import altair as alt
    de = pd.DataFrame([{"ronda": r["numero_ronda"], "epsilon": r["epsilon_acumulado"]}
                       for r in rounds if r["epsilon_acumulado"] is not None])
    budget = exp["presupuesto_epsilon"]
    base = alt.Chart(de).mark_line(point=True, color="#d62728").encode(
        x=alt.X("ronda:Q", title="Ronda"),
        y=alt.Y("epsilon:Q", title="ε acumulado", scale=alt.Scale(domain=[0, budget * 1.1])),
        tooltip=["ronda", "epsilon"])
    rule = alt.Chart(pd.DataFrame({"y": [budget]})).mark_rule(
        color="black", strokeDash=[6, 4]).encode(y="y:Q")
    st.altair_chart(base + rule, use_container_width=True)
    st.caption(f"Línea punteada = presupuesto ε≤{budget:.0f} (OG). El accountant (PRV) reporta "
               f"ε por ronda; al alcanzar el presupuesto el experimento se detiene "
               f"(`detenido_privacidad`).")
else:
    st.info("Este experimento no usa privacidad diferencial (ε no acumulado).")

# ---------------- 4. Detalle por nodo ----------------
st.header("4. Detalle por nodo")
if nodes:
    dn = pd.DataFrame(nodes)
    resumen = (dn.groupby("node_id")
                 .agg(rondas_participadas=("participated", "sum"),
                      num_samples=("num_samples", "max"),
                      loss_local_final=("loss_local", "last"),
                      eps_local_final=("epsilon_local", "last"))
                 .reset_index())
    st.dataframe(resumen, use_container_width=True, hide_index=True)

# ---------------- 5. Tabla OE4 ----------------
st.header("5. OE4 — costo del aislamiento, valor de la federación, costo de la privacidad")
cross = _cross()
filas = []
if cross:
    a = cross["analisis"]
    filas.append({"Condición": "Mono-nodo (promedio in-distribution)",
                  "AUC macro": a["mono_in_dist_promedio"], "ε final": "N/A"})
    filas.append({"Condición": "Mono-nodo (promedio out-distribution)",
                  "AUC macro": a["mono_out_dist_promedio"], "ε final": "N/A"})
base_meta = _meta("federado_sinDP") or _meta("baseline_sinDP")
if base_meta:
    filas.append({"Condición": "Federado sin DP (modelo completo)",
                  "AUC macro": round(base_meta["metrics"]["auc_macro"], 4), "ε final": "N/A"})
dp_meta = _meta("federado_DP_eps8")
if dp_meta:
    filas.append({"Condición": "Federado con DP (head+GN, ε≤8)",
                  "AUC macro": round(dp_meta["metrics"]["auc_macro"], 4),
                  "ε final": f"{eps_final:.2f}" if eps_final else "≤8"})
if filas:
    st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)
    # AUC por patología rara (Hernia) vs común (Effusion), por condición
    st.subheader("Efecto sobre patología rara (Hernia) vs común (Effusion)")
    pat_rows = []
    for cond, m in [("Federado sin DP", base_meta), ("Federado con DP", dp_meta)]:
        if m:
            ap = m["auc_por_patologia"]
            pat_rows.append({"Condición": cond,
                             "Hernia (rara, 86 pos)": ap.get("Hernia"),
                             "Effusion (común, 4648 pos)": ap.get("Effusion")})
    if pat_rows:
        st.dataframe(pd.DataFrame(pat_rows), use_container_width=True, hide_index=True)
else:
    st.info("Faltan artefactos de evaluación (corré la cruzada y la evaluación DP).")

st.caption("Lectura read-only del SQLite auditable (WAL). Datos reales del prototipo.")
