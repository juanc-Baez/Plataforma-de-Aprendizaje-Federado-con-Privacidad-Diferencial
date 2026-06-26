"""
Panel de operación y monitoreo (OE3 + HU-012).

- Autenticación con roles (auth.py): operador (acciones) y auditor (solo lectura).
- Monitoreo (read-only): convergencia, ε vs presupuesto (HU-09), detalle por nodo, tabla OE4.
- Operador: configurar entrenamiento (HU-001), gobernanza de nodos (HU-002),
  control Iniciar/Detener (HU-004/005) vía flags reactivos (el agregador daemon los ejecuta).

Uso:  streamlit run src/dashboard/app.py
(En producción corre como servicio docker con la DB montada rw; ver docker-compose.)
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import db, auth  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs"

st.set_page_config(page_title="FL + DP — Panel de operación", layout="wide")
db.init_db()
auth.seed_operador_inicial()   # idempotente: crea operador/Cambiar123! la 1ra vez


# ====================== helpers de datos ======================
def _meta(tag: str) -> dict | None:
    p = OUT / f"modelo_{tag}_seed42.meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def _cross() -> dict | None:
    for p in (OUT / "resultado_evaluacion_cruzada.json",
              Path(__file__).resolve().parents[2] / "docs" / "resultado_evaluacion_cruzada.json"):
        if p.exists():
            return json.loads(p.read_text())
    return None


# ====================== autenticación ======================
def vista_login() -> None:
    st.title("Plataforma de Aprendizaje Federado con Privacidad Diferencial")
    st.subheader("Ingreso al panel de operación")
    with st.form("login"):
        u = st.text_input("Usuario")
        p = st.text_input("Contraseña", type="password")
        if st.form_submit_button("Ingresar"):
            r = auth.autenticar(u.strip(), p)
            if r.ok:
                st.session_state.update(usuario=u.strip(), rol=r.rol, must_change=r.must_change)
                st.rerun()
            else:
                st.error(r.error)
    st.caption("Primer ingreso: usuario `operador`, contraseña `Cambiar123!` (deberá cambiarla).")


def vista_cambio_password() -> None:
    st.title("Cambio de contraseña obligatorio")
    st.info("Es tu primer ingreso. Definí una contraseña nueva para continuar.")
    with st.form("cambio"):
        n1 = st.text_input("Nueva contraseña", type="password")
        n2 = st.text_input("Repetir contraseña", type="password")
        st.caption("Mínimo 8 caracteres, con mayúscula, minúscula, número y carácter especial.")
        if st.form_submit_button("Guardar"):
            if n1 != n2:
                st.error("Las contraseñas no coinciden.")
            else:
                ok, msg = auth.cambiar_password(st.session_state["usuario"], n1)
                (st.error if not ok else st.success)(msg)
                if ok:
                    st.session_state["must_change"] = False
                    st.rerun()


# ====================== monitoreo (read-only, ambos roles) ======================
def vista_monitoreo() -> None:
    st.header("Monitoreo de experimentos")
    exps = db.list_experiments()
    if not exps:
        st.warning("No hay experimentos en la base.")
        return
    labels = {f"{e['run_id']}  ·  {e['estado']}": e["run_id"] for e in exps}
    run_id = labels[st.selectbox("Experimento", list(labels))]
    exp = db.get_experiment(run_id)
    rounds = db.get_rounds(run_id)
    nodes = db.get_node_metrics(run_id)
    ev = db.get_evaluation(run_id)
    es_dp = exp.get("noise_multiplier") is not None
    eps_final = max((r["epsilon_acumulado"] for r in rounds
                     if r["epsilon_acumulado"] is not None), default=None)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Estado", exp["estado"])
    c2.metric("Presupuesto ε", f"{exp['presupuesto_epsilon']:.1f}")
    c3.metric("Ruido (σ)", f"{exp['noise_multiplier']:.3f}" if exp["noise_multiplier"] else "— sin DP")
    c4.metric("AUC test", f"{ev['auc_global']:.4f}" if ev and ev.get("auc_global") else "—")
    c5.metric("ε final", f"{eps_final:.3f}" if eps_final is not None else "—")
    if exp.get("motivo_finalizacion"):
        st.error(f"⏹  Motivo de finalización: **{exp['motivo_finalizacion']}**")

    if rounds:
        df = pd.DataFrame(rounds).set_index("numero_ronda")
        a, b = st.columns(2)
        if df["auc_global"].notna().any():
            a.subheader("AUC de validación por ronda"); a.line_chart(df[["auc_global"]])
        if df["loss_global"].notna().any():
            b.subheader("Pérdida global por ronda"); b.line_chart(df[["loss_global"]])

    st.subheader("Privacidad diferencial — consumo de ε (HU-09)")
    eps_rows = [{"ronda": r["numero_ronda"], "epsilon": r["epsilon_acumulado"]}
                for r in rounds if r["epsilon_acumulado"] is not None]
    if es_dp and eps_rows:
        import altair as alt
        de = pd.DataFrame(eps_rows); budget = exp["presupuesto_epsilon"]
        line = alt.Chart(de).mark_line(point=True, color="#d62728").encode(
            x=alt.X("ronda:Q", title="Ronda"),
            y=alt.Y("epsilon:Q", title="ε acumulado", scale=alt.Scale(domain=[0, budget * 1.1])))
        rule = alt.Chart(pd.DataFrame({"y": [budget]})).mark_rule(
            color="black", strokeDash=[6, 4]).encode(y="y:Q")
        st.altair_chart(line + rule, width="stretch")
        st.caption(f"Línea punteada = presupuesto ε≤{budget:.0f}. Al alcanzarlo el sistema se "
                   f"detiene (estado *detenido_privacidad*).")
    else:
        st.info("Este experimento no usa privacidad diferencial.")

    if nodes:
        st.subheader("Detalle por nodo")
        dn = pd.DataFrame(nodes)
        resumen = (dn.groupby("node_id").agg(
            rondas=("participated", "sum"), num_samples=("num_samples", "max"),
            loss_local=("loss_local", "last"), epsilon_local=("epsilon_local", "last"))
            .reset_index())
        st.dataframe(resumen, width="stretch", hide_index=True)

    _tabla_oe4(eps_final)


def _tabla_oe4(eps_final) -> None:
    st.subheader("OE4 — aislamiento vs federación vs privacidad")
    cross = _cross(); base = _meta("federado_sinDP") or _meta("baseline_sinDP"); dp = _meta("federado_DP_eps8")
    filas = []
    if cross:
        a = cross["analisis"]
        filas += [{"Condición": "Mono-nodo (in-distribution)", "AUC macro": a["mono_in_dist_promedio"], "ε": "N/A"},
                  {"Condición": "Mono-nodo (out-distribution)", "AUC macro": a["mono_out_dist_promedio"], "ε": "N/A"}]
    if base:
        filas.append({"Condición": "Federado sin DP", "AUC macro": round(base["metrics"]["auc_macro"], 4), "ε": "N/A"})
    if dp:
        filas.append({"Condición": "Federado con DP (ε≤8)", "AUC macro": round(dp["metrics"]["auc_macro"], 4),
                      "ε": f"{eps_final:.2f}" if eps_final else "≤8"})
    if filas:
        st.dataframe(pd.DataFrame(filas), width="stretch", hide_index=True)
        if base and dp:
            pr = [{"Condición": c, "Hernia (rara)": m["auc_por_patologia"].get("Hernia"),
                   "Effusion (común)": m["auc_por_patologia"].get("Effusion")}
                  for c, m in [("sin DP", base), ("con DP", dp)]]
            st.dataframe(pd.DataFrame(pr), width="stretch", hide_index=True)


# ====================== operador: D1 configurar (HU-001) ======================
def vista_configurar() -> None:
    st.header("Configurar entrenamiento (HU-001)")
    with st.form("config"):
        nombre = st.text_input("Nombre del experimento", "Federado FedAvg + DP")
        col = st.columns(3)
        eps = col[0].number_input("Presupuesto ε (≤10)", 1.0, 10.0, 8.0, 0.5)
        rondas = col[1].number_input("Rondas", 1, 100, 30)
        batch = col[2].number_input("Batch lógico", 8, 1024, 256, 8)
        col2 = st.columns(3)
        lr = col2[0].number_input("Learning rate", 1e-4, 1e-1, 5e-2, format="%.4f")
        epochs = col2[1].number_input("Épocas locales", 1, 5, 1)
        dp_on = col2[2].checkbox("Privacidad diferencial", value=True)
        if st.form_submit_button("Crear configuración"):
            hp = {"num_rounds": int(rondas), "learning_rate": float(lr),
                  "batch_size": int(batch), "local_epochs": int(epochs), "dp_enabled": dp_on}
            try:
                run_id = db.create_experiment(nombre=nombre, hiperparametros=hp,
                                              presupuesto_epsilon=float(eps))
                st.success(f"Configuración creada: **{run_id}** (estado: configurado). "
                           f"Iniciala desde la vista *Control*.")
            except Exception as exc:
                st.error(f"No se pudo crear: {exc}")
    st.subheader("Experimentos configurados")
    cfg = [e for e in db.list_experiments() if e["estado"] == "configurado"]
    if cfg:
        st.dataframe(pd.DataFrame([{"run_id": e["run_id"], "nombre": e["nombre"],
                                    "ε": e["presupuesto_epsilon"]} for e in cfg]),
                     width="stretch", hide_index=True)


# ====================== operador: D2 gobernanza de nodos (HU-002) ======================
def vista_nodos() -> None:
    st.header("Gobernanza del consorcio — padrón de nodos (HU-002)")
    st.caption("El alta registra la **huella X.509** de un certificado YA emitido por la CA "
               "(`gen_certs.sh`). No emite el certificado ni habilita por sí sola la conexión "
               "mTLS: el nodo conecta solo si presenta su `.crt` firmado por la CA.")
    nodos = db.list_nodes()
    if nodos:
        st.dataframe(pd.DataFrame([{"node_id": n["node_id"],
                                    "huella": n["fingerprint_certificado"][:40] + "…",
                                    "alta": n["fecha_alta"]} for n in nodos]),
                     width="stretch", hide_index=True)
    with st.form("alta_nodo"):
        node_id = st.text_input("node_id (p.ej. node_4)")
        cert = st.file_uploader("Certificado .crt del nodo (emitido por la CA)", type=["crt", "pem"])
        if st.form_submit_button("Registrar en el padrón"):
            if not node_id or cert is None:
                st.error("Completá node_id y subí el .crt.")
            else:
                huella = "SHA256:" + hashlib.sha256(cert.read()).hexdigest()
                try:
                    db.register_node(node_id.strip(), huella)
                    st.success(f"Nodo **{node_id}** registrado en el padrón.")
                    st.rerun()
                except db.NodeAlreadyExists:
                    st.error(f"El nodo '{node_id}' ya está registrado.")


# ====================== operador: E3 control Iniciar/Detener (HU-004/005) ======================
def vista_control() -> None:
    st.header("Control de entrenamiento (HU-004/005)")
    st.caption("Los botones **señalizan** al agregador (escriben un flag); el agregador daemon "
               "ejecuta la corrida. El panel no orquesta Docker.")
    exps = db.list_experiments()
    if not exps:
        st.warning("No hay experimentos. Configurá uno primero."); return
    labels = {f"{e['run_id']} · {e['estado']}": e["run_id"] for e in exps}
    run_id = labels[st.selectbox("Experimento", list(labels))]
    exp = db.get_experiment(run_id)
    a, b = st.columns(2)
    if a.button("▶ Iniciar", disabled=exp["estado"] != "configurado", width="stretch"):
        db.solicitar_inicio(run_id); st.success("Inicio solicitado. El agregador lo tomará."); st.rerun()
    if b.button("⏹ Detener", disabled=exp["estado"] != "en_curso", width="stretch"):
        db.solicitar_detencion(run_id); st.warning("Detención solicitada."); st.rerun()
    st.metric("Estado actual", exp["estado"])
    rounds = db.get_rounds(run_id)
    if rounds:
        st.line_chart(pd.DataFrame(rounds).set_index("numero_ronda")[["loss_global"]])
    if st.button("↻ Refrescar"):
        st.rerun()


# ====================== router ======================
if "usuario" not in st.session_state:
    vista_login(); st.stop()
if st.session_state.get("must_change"):
    vista_cambio_password(); st.stop()

rol = st.session_state["rol"]
st.sidebar.success(f"👤 {st.session_state['usuario']}  ·  {rol}")
if st.sidebar.button("Cerrar sesión"):
    st.session_state.clear(); st.rerun()

opciones = ["Monitoreo"]
if rol == "operador":
    opciones += ["Configurar entrenamiento", "Gobernanza de nodos", "Control"]
vista = st.sidebar.radio("Vista", opciones)
{"Monitoreo": vista_monitoreo, "Configurar entrenamiento": vista_configurar,
 "Gobernanza de nodos": vista_nodos, "Control": vista_control}[vista]()
