"""
Panel web (Streamlit) para configurar, iniciar y seguir los entrenamientos, ver la
evaluación y administrar el padrón de nodos. No llama a Docker: deja los pedidos en
la base y los atienden el agregador, el evaluador y el supervisor.
"""
import json
import sys
import tempfile
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import altair as alt
from cryptography import x509
from cryptography.hazmat.primitives import hashes
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common import db, auth  # noqa: E402
from src.common.db import MetricsRepository  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs"

# La base guarda las fechas en UTC; el panel las muestra en hora argentina (UTC-3,
# sin horario de verano).
HORA_ARG = timezone(timedelta(hours=-3))


def _hora_local(iso: str, formato: str = "%H:%M") -> str:
    """Fecha ISO en UTC de la base, pasada a hora argentina con el formato indicado."""
    try:
        return datetime.fromisoformat(iso).astimezone(HORA_ARG).strftime(formato)
    except (TypeError, ValueError):
        return ""

st.set_page_config(
    page_title="Plataforma FL · Panel",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={},
)

# Ocultar botón Deploy y decoración de Streamlit, y el aviso «Press Enter to…» de
# los campos (en los de contraseña se superpone con el botón de mostrar/ocultar)
st.markdown("""
<style>
[data-testid="stAppDeployButton"] {display:none !important;}
[data-testid="stToolbarActions"]  {display:none !important;}
[data-testid="stDecoration"]      {display:none !important;}
[data-testid="InputInstructions"] {display:none !important;}
.stAppDeployButton                {display:none !important;}
#MainMenu                         {visibility:hidden;}
footer                            {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

repo = MetricsRepository()   # __init__ llama a init_db() (idempotente)
auth.seed_operador_inicial()


# ── helpers ───────────────────────────────────────────────────────────────────

def _meta(tag: str) -> dict | None:
    p = OUT / f"modelo_{tag}_seed42.meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def _cross() -> dict | None:
    for p in (
        OUT / "resultado_evaluacion_cruzada.json",
        Path(__file__).resolve().parents[2] / "docs" / "resultado_evaluacion_cruzada.json",
    ):
        if p.exists():
            return json.loads(p.read_text())
    return None


def _estado_color(estado: str) -> str:
    if estado == "en_curso":          return "#43A047"
    if estado == "completado":        return "#1E88E5"
    if "detenido" in estado:          return "#E53935"
    if estado == "fallido":           return "#E53935"
    return "#9E9E9E"


def _estado_label(estado: str) -> str:
    return {
        "en_curso":            "En Ejecución",
        "completado":          "Completado",
        "configurado":         "Configurado",
        "detenido_privacidad": "Detenido · presupuesto ε",
        "detenido_operador":   "Detenido por operador",
        "fallido":             "Fallido",
    }.get(estado, estado)


def _badge(estado: str) -> None:
    color = _estado_color(estado)
    st.markdown(
        f'<span style="background:{color};color:#fff;padding:4px 14px;'
        f'border-radius:4px;font-size:0.82rem;font-weight:600">'
        f'{_estado_label(estado)}</span>',
        unsafe_allow_html=True,
    )


def _estado_nodo(node_id: str, rounds_list: list, node_metrics: list) -> str:
    if not rounds_list:
        return "sin_datos"
    ult = max(r["numero_ronda"] for r in rounds_list)
    for nm in node_metrics:
        if nm["node_id"] == node_id and nm["numero_ronda"] == ult:
            return "activo" if nm.get("participated") else "inactivo"
    return "sin_datos"


# ── autenticación ─────────────────────────────────────────────────────────────

def vista_login() -> None:
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        st.markdown("## 🅰 Plataforma")
        st.markdown("Aprendizaje Federado con Privacidad Diferencial")
        st.caption("Acceso restringido al personal autorizado")
        st.markdown("---")
        with st.form("login"):
            u = st.text_input("Usuario")
            p = st.text_input("Contraseña", type="password")
            if st.form_submit_button("Ingresar", use_container_width=True):
                if not u.strip():
                    st.error("Ingresá tu usuario.")
                else:
                    r = auth.autenticar(u.strip(), p)
                    if r.ok:
                        st.session_state.update(
                            usuario=u.strip(), rol=r.rol, must_change=r.must_change
                        )
                        st.rerun()
                    else:
                        st.error(r.error)


def vista_cambio_password() -> None:
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        st.markdown("## Cambio de contraseña")
        st.info("Es tu primer ingreso. Definí una contraseña nueva para continuar.")
        with st.form("cambio"):
            n1 = st.text_input("Nueva contraseña", type="password")
            n2 = st.text_input("Repetir contraseña", type="password")
            st.caption("Mínimo 8 caracteres · mayúscula · minúscula · número · símbolo")
            if st.form_submit_button("Guardar y continuar", use_container_width=True):
                if n1 != n2:
                    st.error("Las contraseñas no coinciden.")
                else:
                    ok, msg = auth.cambiar_password(st.session_state["usuario"], n1)
                    if ok:
                        st.session_state["must_change"] = False
                        st.rerun()
                    else:
                        st.error(msg)


# ── monitoreo ─────────────────────────────────────────────────────────────────

def vista_monitoreo() -> None:
    rol = st.session_state["rol"]
    exps = repo.listar_experimentos()
    if not exps:
        st.title("Monitoreo")
        st.info("No hay entrenamientos registrados aún. Creá uno desde **Configuración**.")
        return

    labels = {
        f"{e['run_id']}  ·  {_estado_label(e['estado'])}": e["run_id"]
        for e in exps
    }

    # selector en sidebar
    with st.sidebar:
        st.markdown("---")
        st.caption("ENTRENAMIENTO ACTIVO")
        sel = st.selectbox("run", list(labels), label_visibility="collapsed")
        run_id = labels[sel]
        exp = repo.obtener_experimento(run_id)
        _badge(exp["estado"])
        rounds_prev = repo.obtener_rondas(run_id)
        total_r = int(exp["hiperparametros"].get("num_rounds") or 0)
        if rounds_prev:
            st.caption(f"Ronda {len(rounds_prev)} / {total_r or '?'}")
        eps_p = exp.get("presupuesto_epsilon")
        if eps_p:
            st.caption(f"Presupuesto ε: {eps_p:.1f}")

    exp        = repo.obtener_experimento(run_id)
    rounds     = repo.obtener_rondas(run_id)
    node_mets  = repo.obtener_metricas_nodo(run_id)
    ev         = repo.obtener_evaluacion(run_id)
    nodos_all  = repo.listar_nodos()
    # Nodos elegidos en Configuración; los experimentos viejos no los guardaban y
    # se muestra todo el padrón.
    nodos_exp  = exp["hiperparametros"].get("nodos") or [n["node_id"] for n in nodos_all]
    estado     = exp["estado"]
    presupuesto = float(exp.get("presupuesto_epsilon") or 10.0)
    # Si tiene DP sale de la configuración, porque σ se guarda recién al cerrar la
    # ronda 1. Las corridas viejas sin dp_enabled se miran por σ.
    es_dp      = bool(exp["hiperparametros"].get(
        "dp_enabled", exp.get("noise_multiplier") is not None))

    # ── header ────────────────────────────────────────────────────────────────
    h_l, h_r = st.columns([3, 1])
    with h_l:
        st.title("Monitoreo del entrenamiento")
        fecha = _hora_local(exp.get("fecha_inicio"), "%Y-%m-%d %H:%M")
        st.caption(f"{run_id}  ·  {len(nodos_exp)} nodos ({', '.join(nodos_exp)})  ·  iniciado {fecha}")
    with h_r:
        st.markdown("<div style='padding-top:12px'>", unsafe_allow_html=True)
        _badge(estado)
        st.markdown("</div>", unsafe_allow_html=True)
        if st.button("Refrescar", use_container_width=True):
            st.rerun()

    if rol == "operador":
        b1, b2, b3 = st.columns([1, 1, 3])
        if b1.button("Iniciar", disabled=estado != "configurado",
                     use_container_width=True, type="primary"):
            repo.solicitar_inicio(run_id)
            st.success("Inicio solicitado. El sistema lo ejecutará en segundos.")
            st.rerun()
        if b2.button("Detener", disabled=estado != "en_curso",
                     use_container_width=True):
            repo.solicitar_detencion(run_id)
            st.warning("Detención solicitada.")
            st.rerun()
    else:
        b3 = st   # el auditor no tiene Iniciar ni Detener; exportar ocupa el ancho normal

    if rounds:
        # Descarga del historial del experimento como un .db aparte.
        with tempfile.TemporaryDirectory() as tmp:
            hist_path = repo.exportar_historial(run_id, dest=Path(tmp) / f"{run_id}.db")
            b3.download_button(
                "Exportar historial (.db)",
                hist_path.read_bytes(),
                file_name=hist_path.name,
                use_container_width=True,
            )
        if estado not in ("completado", "detenido_privacidad", "detenido_operador"):
            st.caption("El entrenamiento no finalizó: el historial exportado es parcial.")

    if exp.get("motivo_finalizacion"):
        st.error(f"Motivo de finalización: {exp['motivo_finalizacion']}")

    if estado == "en_curso" and rol == "operador":
        _verificacion_nodos()

    st.markdown("---")

    # ── KPIs ─────────────────────────────────────────────────────────────────
    df_r = pd.DataFrame(rounds).set_index("numero_ronda") if rounds else pd.DataFrame()
    ultima_auc = delta_auc = None
    ultima_loss = delta_loss = None
    eps_actual = None
    nodos_ult = 0

    if not df_r.empty:
        auc_s = df_r["auc_global"].dropna()
        if not auc_s.empty:
            ultima_auc = float(auc_s.iloc[-1])
            if len(auc_s) >= 2:
                delta_auc = ultima_auc - float(auc_s.iloc[-2])
        loss_s = df_r["loss_global"].dropna()
        if not loss_s.empty:
            ultima_loss = float(loss_s.iloc[-1])
            if len(loss_s) >= 2:
                delta_loss = ultima_loss - float(loss_s.iloc[-2])
        eps_s = df_r["epsilon_accumulated"].dropna()
        if not eps_s.empty:
            eps_actual = float(eps_s.iloc[-1])
        if rounds:
            ult_n = max(r["numero_ronda"] for r in rounds)
            nodos_ult = sum(
                1 for nm in node_mets
                if nm["numero_ronda"] == ult_n and nm.get("participated")
            )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "AUC macro (validación)",
        f"{ultima_auc:.3f}" if ultima_auc is not None else "—",
        f"{delta_auc:+.3f}" if delta_auc is not None else None,
    )
    k2.metric(
        "Pérdida global",
        f"{ultima_loss:.3f}" if ultima_loss is not None else "—",
        f"{delta_loss:+.3f}" if delta_loss is not None else None,
        delta_color="inverse",
    )
    if es_dp:
        eps_kpi = eps_actual if eps_actual is not None else 0.0
        pct = eps_kpi / presupuesto * 100
        k3.metric("ε consumido", f"{eps_kpi:.2f}",
                  f"{pct:.0f}% del presupuesto ({presupuesto:.1f})")
    else:
        k3.metric("ε consumido", "— sin DP")
    k4.metric(
        "Nodos última ronda",
        f"{nodos_ult} / {len(nodos_exp)}",
        "Todos activos" if nodos_ult == len(nodos_exp) > 0 else None,
    )

    st.markdown("---")

    # ── tabs ─────────────────────────────────────────────────────────────────
    tab_conv, tab_dp, tab_nodos, tab_eval = st.tabs([
        "Convergencia",
        "Privacidad diferencial",
        "Nodos",
        "Evaluación del modelo",
    ])

    # TAB 1: Convergencia
    with tab_conv:
        if df_r.empty:
            st.info("Sin rondas registradas aún.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Precisión (AUC) por ronda")
                d = df_r[["auc_global"]].dropna().reset_index()
                if not d.empty:
                    ch = (alt.Chart(d)
                          .mark_line(point=True, color="#1E88E5")
                          .encode(
                              x=alt.X("numero_ronda:Q", title="Ronda"),
                              y=alt.Y("auc_global:Q", title="AUC",
                                      scale=alt.Scale(zero=False)),
                              tooltip=["numero_ronda", "auc_global"],
                          ).properties(height=240))
                    st.altair_chart(ch, use_container_width=True)
                else:
                    st.info("Sin datos de precisión por ronda aún.")
            with c2:
                st.subheader("Pérdida por ronda")
                d = df_r[["loss_global"]].dropna().reset_index()
                if not d.empty:
                    ch = (alt.Chart(d)
                          .mark_line(point=True, color="#FB8C00")
                          .encode(
                              x=alt.X("numero_ronda:Q", title="Ronda"),
                              y=alt.Y("loss_global:Q", title="Loss",
                                      scale=alt.Scale(zero=False)),
                              tooltip=["numero_ronda", "loss_global"],
                          ).properties(height=240))
                    st.altair_chart(ch, use_container_width=True)
                else:
                    st.info("Sin datos de pérdida por ronda aún.")

            # tabla resumen de rondas
            with st.expander("Ver tabla de rondas"):
                cols_show = [c for c in
                             ["numero_ronda", "auc_global", "loss_global",
                              "epsilon_accumulated", "estado"]
                             if c in df_r.columns or c == "numero_ronda"]
                st.dataframe(
                    df_r.reset_index()[cols_show],
                    use_container_width=True, hide_index=True
                )

    # TAB 2: Privacidad
    with tab_dp:
        eps_rows = [
            {"ronda": r["numero_ronda"], "ε acumulado": r["epsilon_accumulated"]}
            for r in rounds if r.get("epsilon_accumulated") is not None
        ]
        if not es_dp:
            st.info("Este entrenamiento no utiliza privacidad diferencial.")
        elif not eps_rows:
            st.info(f"Privacidad diferencial activa (presupuesto ε {presupuesto:.1f}). "
                    "El consumo y σ se muestran al cerrar la primera ronda.")
        else:
            c_ch, c_card = st.columns([2, 1])
            with c_ch:
                st.subheader("Consumo de privacidad por ronda")
                de = pd.DataFrame(eps_rows)
                adv80 = presupuesto * 0.8
                linea = (alt.Chart(de)
                         .mark_line(point=True, color="#7B1FA2")
                         .encode(
                             x=alt.X("ronda:Q", title="Ronda"),
                             y=alt.Y("ε acumulado:Q",
                                     scale=alt.Scale(domain=[0, presupuesto * 1.1])),
                             tooltip=["ronda", "ε acumulado"],
                         ))
                rule_b = (alt.Chart(pd.DataFrame({"y": [presupuesto]}))
                          .mark_rule(color="#E53935", strokeDash=[6, 4], strokeWidth=2)
                          .encode(y="y:Q"))
                rule_80 = (alt.Chart(pd.DataFrame({"y": [adv80]}))
                           .mark_rule(color="#FB8C00", strokeDash=[4, 4])
                           .encode(y="y:Q"))
                st.altair_chart(
                    (linea + rule_b + rule_80).properties(height=300),
                    use_container_width=True,
                )
                st.caption(
                    f"Línea roja = presupuesto ε ≤ {presupuesto:.1f}  ·  "
                    f"Línea naranja = advertencia 80%"
                )
            with c_card:
                st.subheader("Estado de privacidad")
                if eps_actual is not None:
                    pct = eps_actual / presupuesto * 100
                    if pct >= 100 or estado == db.ESTADO_DETENIDO_PRIVACIDAD:
                        st.error("Presupuesto agotado")
                    elif pct >= 80:
                        st.warning("Cerca del límite")
                    else:
                        st.success("Dentro del presupuesto")
                    st.metric("Consumido", f"{eps_actual:.3f} / {presupuesto:.1f}")
                    st.progress(min(pct / 100, 1.0))
                    rondas_hechas = len(eps_rows)
                    total_rondas = int(exp["hiperparametros"].get("num_rounds") or rondas_hechas)
                    restantes = max(0, total_rondas - rondas_hechas)
                    st.caption(f"{pct:.1f}% del presupuesto")
                    st.caption(f"{restantes} rondas restantes")
                    if exp.get("noise_multiplier"):
                        st.metric("Multiplicador de ruido (σ)",
                                  f"{exp['noise_multiplier']:.4f}")

    # TAB 3: Nodos
    with tab_nodos:
        if not node_mets:
            st.info("Sin métricas por nodo registradas aún.")
        else:
            nodos_ids = sorted({nm["node_id"] for nm in node_mets})
            node_sel = st.selectbox("Seleccioná un nodo", nodos_ids)
            nm_nodo = [nm for nm in node_mets if nm["node_id"] == node_sel]
            dn = pd.DataFrame(nm_nodo)

            st.markdown("---")
            col_id, col_loss_n, col_eps_n = st.columns([1, 1.5, 1.5])

            with col_id:
                nodo_info = next((n for n in nodos_all if n["node_id"] == node_sel), None)
                st.markdown("**Identidad del nodo**")
                st.markdown(f"**{node_sel}**")
                if nodo_info:
                    fp = nodo_info["fingerprint_certificado"]
                    st.caption(f"SHA256: {fp[7:37]}…")
                    st.caption(f"Alta: {nodo_info['fecha_alta'][:10]}")
                participaciones = sum(1 for nm in nm_nodo if nm.get("participated"))
                st.markdown("**Participación**")
                st.caption(f"{participaciones} / {len(nm_nodo)} rondas")
                if participaciones < len(nm_nodo):
                    st.warning("Dejó de participar en alguna ronda")

            with col_loss_n:
                st.markdown("**Pérdida local por ronda**")
                d = dn[["numero_ronda", "loss_local"]].dropna()
                if not d.empty:
                    ch = (alt.Chart(d)
                          .mark_line(point=True, color="#E53935")
                          .encode(
                              x=alt.X("numero_ronda:Q", title="Ronda"),
                              y=alt.Y("loss_local:Q", title="Pérdida",
                                      scale=alt.Scale(zero=False)),
                              tooltip=["numero_ronda", "loss_local"],
                          ).properties(height=220))
                    st.altair_chart(ch, use_container_width=True)
                else:
                    st.info("Sin datos de pérdida local.")

            with col_eps_n:
                if es_dp:
                    st.markdown("**ε local acumulado**")
                    d = dn[["numero_ronda", "epsilon_local"]].dropna()
                    if not d.empty:
                        regla = (alt.Chart(pd.DataFrame({"y": [presupuesto]}))
                                 .mark_rule(color="#E53935", strokeDash=[6, 4])
                                 .encode(y="y:Q"))
                        ch = (alt.Chart(d)
                              .mark_line(point=True, color="#7B1FA2")
                              .encode(
                                  x=alt.X("numero_ronda:Q", title="Ronda"),
                                  y=alt.Y("epsilon_local:Q", title="ε local",
                                          scale=alt.Scale(domain=[0, presupuesto * 1.1])),
                                  tooltip=["numero_ronda", "epsilon_local"],
                              ).properties(height=220))
                        st.altair_chart(ch + regla, use_container_width=True)
                    else:
                        st.info("Sin datos de ε local.")
                else:
                    st.info("Sin DP en este entrenamiento.")

            st.caption(
                "Las curvas terminan en la última ronda en que el nodo participó."
            )

    # TAB 4: Evaluación del modelo
    # Como Iniciar y Detener: el panel deja el pedido en la base y el evaluador lo atiende.
    ESTADOS_EVALUABLES = (db.ESTADO_COMPLETADO, db.ESTADO_DETENIDO_PRIVACIDAD,
                         db.ESTADO_DETENIDO_OPERADOR)
    with tab_eval:
        # El evaluador baja el pedido de la base al tomarlo, antes de evaluar. Para no
        # volver a mostrar el botón mientras evalúa, el panel recuerda cuándo lo pidió
        # (hasta 5 minutos; si para entonces no hay resultado, el botón vuelve).
        pedida = st.session_state.get("_eval_pedida", {}).get(run_id, 0)
        evaluando = time.time() - pedida < 300
        if not ev:
            if estado not in ESTADOS_EVALUABLES:
                st.info("La evaluación estará disponible cuando el entrenamiento finalice.")
            elif exp.get("solicitar_evaluacion") or evaluando:
                st.info("Evaluación en curso sobre el test global. "
                        "El resultado se muestra al finalizar.")
                if st.button("Refrescar", key="refrescar_eval"):
                    st.rerun()
                st.session_state["_eval_render"] = time.time()
                _refresco_evaluacion()
            elif rol != "operador":
                st.info("El entrenamiento finalizó. La evaluación la solicita el Operador.")
            else:
                st.info("El entrenamiento finalizó. Podés solicitar la evaluación sobre el test global.")
                if st.button("Solicitar evaluación", type="primary", use_container_width=True):
                    repo.solicitar_evaluacion(run_id)
                    st.session_state.setdefault("_eval_pedida", {})[run_id] = time.time()
                    st.rerun()
        else:
            auc_pp = ev.get("auc_por_patologia") or {}

            # metadatos del modelo
            a1, a2, a3, a4 = st.columns(4)
            arq = ev.get("arquitectura", "ResNet-18")
            a1.metric("Arquitectura", arq.split("(")[0].strip())
            a2.metric("Parámetros", f"{ev.get('num_parametros', 0):,}")
            fecha_ev = _hora_local(ev.get("timestamp_evaluacion"), "%Y-%m-%d %H:%M")
            a3.metric("Fecha de evaluación", fecha_ev)

            raw_path = ev.get("path_modelo_exportado") or ""
            pth_path = Path(raw_path) if raw_path else None
            if pth_path and not pth_path.exists():
                pth_path = OUT / Path(raw_path).name
            if pth_path and pth_path.exists():
                with open(pth_path, "rb") as f:
                    a4.download_button(
                        "Descargar pesos (.pth)",
                        f.read(),
                        file_name=pth_path.name,
                        use_container_width=True,
                        type="primary",
                    )

            st.markdown("---")

            # métricas de evaluación
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("AUC macro", f"{ev['auc_global']:.3f}" if ev.get("auc_global") else "—",
                      "14 patologías · promedio")
            m2.metric("Precisión macro",
                      f"{ev['precision_global']:.3f}" if ev.get("precision_global") else "—")
            m3.metric("Recall macro",
                      f"{ev['recall_global']:.3f}" if ev.get("recall_global") else "—")
            m4.metric("F1 macro",
                      f"{ev['f1_global']:.3f}" if ev.get("f1_global") else "—")

            st.markdown("---")

            # AUC por patología
            if auc_pp:
                col_bar, col_tabla = st.columns([3, 2])
                with col_bar:
                    st.subheader("AUC por patología")
                    sorted_pp = sorted(
                        [(p, v) for p, v in auc_pp.items() if v is not None],
                        key=lambda x: x[1], reverse=True,
                    )
                    for pat, auc_val in sorted_pp:
                        c1, c2, c3 = st.columns([2.5, 4, 0.8])
                        c1.caption(pat)
                        c2.progress(float(auc_val))
                        c3.caption(f"{auc_val:.3f}")
                with col_tabla:
                    # tabla comparación de condiciones
                    _tabla_comparacion(eps_actual)

    # Mientras está en curso la página se refresca sola cada 30 s. Uso un fragment
    # con run_every y no un sleep, que dejaba la página a medio dibujar.
    if estado == "en_curso":
        st.markdown("---")
        st.caption("Refrescando automáticamente cada 30 segundos...")
        st.session_state["_monitoreo_render"] = time.time()
        _auto_refresh()


@st.fragment(run_every=30)
def _auto_refresh() -> None:
    # La primera vez corre junto con la página y no hace nada; después recarga
    # toda la página cada 30 s.
    if time.time() - st.session_state.get("_monitoreo_render", 0) >= 25:
        st.rerun()


@st.fragment(run_every=5)
def _refresco_evaluacion() -> None:
    # Igual que _auto_refresh, cada 5 s mientras se espera el resultado de la evaluación.
    if time.time() - st.session_state.get("_eval_render", 0) >= 4:
        st.rerun()


def _verificacion_nodos() -> None:
    """Botón "Verificar nodos": deja el pedido en la base y lo atiende el supervisor."""
    c_txt, c_btn = st.columns([3, 1])
    c_txt.caption(
        "Verifica el estado de cada nodo y reinicia los que estén detenidos."
    )
    if c_btn.button("Verificar nodos", use_container_width=True):
        check_id = repo.solicitar_verificacion_nodos()
        st.session_state["node_check_id"] = check_id
        with st.spinner("Verificando el estado de los nodos…"):
            for _ in range(20):
                chk = repo.obtener_verificacion(check_id)
                if chk and chk["estado"] in ("completada", "fallida"):
                    break
                time.sleep(1)

    check_id = st.session_state.get("node_check_id")
    chk = repo.obtener_verificacion(check_id) if check_id else None
    if not chk:
        return
    if chk["estado"] in ("pendiente", "en_proceso"):
        st.warning("La verificación no pudo completarse: el servicio de supervisión "
                   "no está respondiendo. Intentá nuevamente en unos minutos.")
        return
    hora = _hora_local(chk.get("completado_en"))
    res = chk.get("resultado") or {}
    if chk["estado"] == "fallida" or res.get("error"):
        st.error("No se pudo completar la verificación de los nodos.")
        return

    nodos = res.get("nodos", [])
    reiniciados = [n for n in nodos if n["accion"] == "reiniciado"]
    con_error = [n for n in nodos if n["accion"] == "error"]
    if not nodos:
        st.warning("No se encontraron nodos para verificar.")
    elif con_error:
        st.error("No se pudo recuperar: "
                 + ", ".join(n["node_id"] for n in con_error)
                 + ". Contactá al administrador de la plataforma.")
    elif reiniciados:
        nombres = ", ".join(n["node_id"] for n in reiniciados)
        motivo = (" Se había detenido por falta de memoria en el equipo."
                  if any(n["sin_memoria"] for n in reiniciados) else "")
        st.success(f"Se reinició {nombres}. Se volverá a sumar al entrenamiento "
                   f"en unos instantes.{motivo}")
    else:
        verif = f" (verificación {hora} h)" if hora else ""
        st.success(f"Los {len(nodos)} nodos están activos{verif}. "
                   "Con privacidad diferencial, cada ronda puede demorar varios minutos.")


def _tabla_comparacion(eps_final) -> None:
    cross = _cross()
    base  = _meta("federado_sinDP") or _meta("baseline_sinDP")
    dp    = _meta("federado_DP_eps8")
    filas = []
    if cross:
        a = cross.get("analisis", {})
        if a.get("mono_in_dist_promedio"):
            filas.append({"Condición": "Aislado (datos propios)",
                          "AUC macro": a["mono_in_dist_promedio"], "ε": "—"})
        if a.get("mono_out_dist_promedio"):
            filas.append({"Condición": "Aislado (datos ajenos)",
                          "AUC macro": a["mono_out_dist_promedio"], "ε": "—"})
    if base:
        filas.append({"Condición": "Federado sin privacidad",
                      "AUC macro": round(base["metrics"]["auc_macro"], 4), "ε": "—"})
    if dp:
        filas.append({"Condición": "Federado con privacidad",
                      "AUC macro": round(dp["metrics"]["auc_macro"], 4),
                      "ε": f"{eps_final:.2f}" if eps_final else "≤ 8"})
    if filas:
        st.subheader("Comparación de condiciones")
        st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)


# ── gobernanza ────────────────────────────────────────────────────────────────

def vista_nodos() -> None:
    rol = st.session_state["rol"]
    st.title("Nodos del consorcio")
    st.caption(
        "Padrón de instituciones autorizadas a participar en el entrenamiento federado."
    )

    nodos = repo.listar_nodos()
    exps  = repo.listar_experimentos()
    all_rounds: list = []
    all_nm:    list = []
    for e in exps:
        all_rounds += repo.obtener_rondas(e["run_id"])
        all_nm     += repo.obtener_metricas_nodo(e["run_id"])

    # ── acciones ──────────────────────────────────────────────────────────────
    col_btns = st.columns([2, 2, 2, 4])
    abrir = col_btns[0].button(
        "+ Registrar nodo",
        type="primary", use_container_width=True,
        disabled=(rol != "operador"),
    )
    if abrir:
        st.session_state["show_alta"] = not st.session_state.get("show_alta", False)

    if nodos:
        df_dl = pd.DataFrame([{
            "node_id": n["node_id"],
            "fingerprint_certificado": n["fingerprint_certificado"],
            "fecha_alta": n["fecha_alta"],
        } for n in nodos])
        col_btns[1].download_button(
            "Exportar listado (.csv)",
            df_dl.to_csv(index=False).encode(),
            "nodos_consorcio.csv", "text/csv",
            use_container_width=True,
        )

    n_inact = sum(
        1 for n in nodos
        if _estado_nodo(n["node_id"], all_rounds, all_nm) != "activo"
    )
    st.caption(
        f"{len(nodos)} nodos registrados"
        + (f" · {n_inact} sin participar en la última ronda" if n_inact else "")
    )

    # ── tabla ─────────────────────────────────────────────────────────────────
    st.markdown("---")
    col_main, col_log = st.columns([3, 2])

    with col_main:
        if nodos:
            tabla = []
            for n in nodos:
                nid = n["node_id"]
                est = _estado_nodo(nid, all_rounds, all_nm)
                parts = [nm for nm in all_nm if nm["node_id"] == nid and nm.get("participated")]
                if parts:
                    ult = max(parts, key=lambda x: (x["run_id"], x["numero_ronda"]))
                    ult_str = f"Ronda {ult['numero_ronda']}"
                else:
                    ult_str = "Nunca"
                estado_txt = (
                    "Activo" if est == "activo"
                    else ("Inactivo" if est == "inactivo" else "Sin datos")
                )
                tabla.append({
                    "Nodo": nid,
                    "Huella del certificado": n["fingerprint_certificado"][:38] + "…",
                    "Fecha de alta": n["fecha_alta"][:10],
                    "Estado": estado_txt,
                    "Última participación": ult_str,
                })
            st.dataframe(
                pd.DataFrame(tabla),
                use_container_width=True, hide_index=True,
            )
        else:
            st.info("No hay nodos registrados aún.")

        # form alta (toggle)
        if st.session_state.get("show_alta") and rol == "operador":
            st.markdown("---")
            st.subheader("Registrar nuevo nodo")
            node_id_in = st.text_input(
                "Identificador del nodo",
                placeholder="p.ej. node_4",
                key="alta_nid",
            )
            if node_id_in:
                existe = any(n["node_id"] == node_id_in.strip() for n in nodos)
                if existe:
                    st.error("Identificador ya registrado.")
                else:
                    st.success("Identificador disponible.")
            cert = st.file_uploader(
                "Certificado .crt (emitido por la autoridad certificadora)",
                type=["crt", "pem"], key="alta_cert",
            )
            st.caption(
                "El sistema extrae la huella SHA-256 del certificado y la guarda en el padrón. "
                "La autenticación mTLS ocurre en cada conexión del nodo al agregador."
            )
            ca, cb = st.columns(2)
            if ca.button("Registrar", type="primary", use_container_width=True):
                if not node_id_in or cert is None:
                    st.error("Completá el identificador y subí el certificado.")
                else:
                    # Misma huella que calcula NodeRegistry (SHA-256 del certificado),
                    # así un nodo tiene la misma huella si se da de alta acá o desde certs/.
                    try:
                        c509 = x509.load_pem_x509_certificate(cert.getvalue())
                    except ValueError:
                        c509 = None
                        st.error("El archivo no es un certificado X.509 válido.")
                    if c509 is not None:
                        huella = "SHA256:" + c509.fingerprint(hashes.SHA256()).hex(":")
                        try:
                            repo.registrar_nodo(node_id_in.strip(), huella)
                            st.success(f"Nodo **{node_id_in}** registrado.")
                            st.session_state["show_alta"] = False
                            st.rerun()
                        except db.NodeAlreadyExists:
                            st.error("El nodo ya está registrado.")
            if cb.button("Cancelar", use_container_width=True):
                st.session_state["show_alta"] = False
                st.rerun()

    with col_log:
        st.markdown("**Actividad reciente**")
        recientes = sorted(
            [nm for nm in all_nm if nm.get("participated")],
            key=lambda x: (x["run_id"], x["numero_ronda"]),
            reverse=True,
        )[:12]
        if recientes:
            for r in recientes:
                st.caption(f"{r['node_id']} · Ronda {r['numero_ronda']}")
        else:
            st.caption("Sin actividad registrada.")


# ── configuración ─────────────────────────────────────────────────────────────

def vista_configurar() -> None:
    st.title("Nuevo entrenamiento federado")
    st.caption(
        "Configurá los hiperparámetros del modelo, el presupuesto de privacidad "
        "y los nodos que participarán en este entrenamiento."
    )

    if "new_run_id" not in st.session_state:
        st.session_state["new_run_id"] = f"run_{uuid.uuid4().hex[:12]}"

    col_l, col_r = st.columns([11, 9])

    with col_l:
        st.markdown("### 1 · Identificación")
        nombre = st.text_input(
            "Nombre del entrenamiento",
            value="Federado FedAvg",
        )
        st.text_input(
            "Identificador único (run_id)",
            value=st.session_state["new_run_id"],
            disabled=True,
            help="Generado automáticamente al cargar la página.",
        )
        st.text_area(
            "Descripción (opcional)",
            placeholder="Descripción breve del objetivo de esta corrida…",
            height=72,
        )

        st.markdown("### 2 · Hiperparámetros del modelo")
        h1, h2 = st.columns(2)
        rondas = h1.number_input("Rondas federadas", 1, 100, 30)
        lr     = h2.number_input("Tasa de aprendizaje", 1e-4, 1e-1, 1e-3, format="%.4f")
        h3, h4 = st.columns(2)
        batch  = h3.selectbox("Tamaño de batch", [32, 64, 128, 256], index=1)
        epochs = h4.number_input("Épocas locales por ronda", 1, 5, 1)

    with col_r:
        st.markdown("### 3 · Privacidad diferencial")
        usar_dp = st.checkbox("Habilitar privacidad diferencial (DP-SGD)", value=True,
                              help="Si está deshabilitado, el modelo se entrena sin ruido.")
        if usar_dp:
            eps     = st.number_input("Presupuesto ε (máx. 10.0)", 1.0, 10.0, 8.0, 0.5)
            d1, d2  = st.columns(2)
            d1.text_input("Delta (δ)", value="1e-5", disabled=True)
            max_grad = d2.number_input("Norma máxima de gradiente", 0.1, 10.0, 1.0)
            st.text_input(
                "Multiplicador de ruido (σ)",
                value="Automático según ε, tamaño de batch, rondas y épocas",
                disabled=True,
                help="σ fijo para todo el entrenamiento. Cada nodo lo calcula al iniciar, "
                     "de modo que el presupuesto ε alcance justo para todas las rondas.",
            )
            if batch < 256:
                st.warning(
                    "Tamaño de batch recomendado con privacidad diferencial: 256. "
                    f"Con {batch}, el ruido por paso es proporcionalmente mayor y el "
                    "modelo converge con dificultad."
                )
        else:
            eps = None
            max_grad = 1.0
            st.info("El entrenamiento ocurrirá sin privacidad diferencial (sin ruido).")

        st.markdown("### 4 · Nodos participantes")
        nodos = repo.listar_nodos()
        seleccionados = []
        if nodos:
            for n in nodos:
                fp_c = n["fingerprint_certificado"][7:30] + "…"
                chk = st.checkbox(
                    f"**{n['node_id']}**  ·  {fp_c}",
                    value=True, key=f"chk_{n['node_id']}",
                )
                if chk:
                    seleccionados.append(n["node_id"])
            st.caption(f"{len(seleccionados)} de {len(nodos)} nodos seleccionados")
        else:
            st.warning("No hay nodos registrados. Primero registrá nodos en **Gobernanza**.")

    st.markdown("---")
    b1, _ = st.columns([2, 5])
    if b1.button("Crear entrenamiento", type="primary", use_container_width=True):
        if len(seleccionados) < 2:
            st.error("Se requieren al menos 2 nodos para el entrenamiento federado.")
            return
        hp = {
            "num_rounds":    int(rondas),
            "learning_rate": float(lr),
            "batch_size":    int(batch),
            "local_epochs":  int(epochs),
            "max_grad_norm": float(max_grad),
            "dp_enabled":    bool(usar_dp),
            "delta":         1e-5,
            "nodos":         seleccionados,
        }
        try:
            run_id = repo.guardar_experimento(
                nombre=nombre,
                hiperparametros=hp,
                presupuesto_epsilon=float(eps) if usar_dp and eps else 10.0,
                run_id=st.session_state["new_run_id"],
            )
            st.success(f"Entrenamiento creado: **{run_id}**. Inicialo desde **Monitoreo**.")
            del st.session_state["new_run_id"]
            st.rerun()
        except Exception as exc:
            st.error(f"No se pudo crear: {exc}")

    # lista de entrenamientos configurados pendientes
    cfg_list = [e for e in repo.listar_experimentos() if e["estado"] == "configurado"]
    if cfg_list:
        st.markdown("---")
        st.subheader("Pendientes de ejecución")
        filas = []
        for e in cfg_list:
            hp = e["hiperparametros"]
            filas.append({
                "Nombre": e.get("nombre", "—"),
                "run_id": e["run_id"],
                "Rondas": hp.get("num_rounds", "—"),
                "ε": e.get("presupuesto_epsilon", "—"),
            })
        st.dataframe(pd.DataFrame(filas), use_container_width=True, hide_index=True)


# ── router y sidebar ─────────────────────────────────────────────────────────

if "usuario" not in st.session_state:
    vista_login()
    st.stop()

if st.session_state.get("must_change"):
    vista_cambio_password()
    st.stop()

rol = st.session_state["rol"]

# página activa (persistida en session_state)
if "page" not in st.session_state:
    st.session_state["page"] = "Monitoreo"

PAGINAS = {
    "Monitoreo":     vista_monitoreo,
    "Configuración": vista_configurar,
    "Gobernanza":    vista_nodos,
}
PAGINAS_AUDITOR = {"Monitoreo": vista_monitoreo}
paginas_visibles = PAGINAS if rol == "operador" else PAGINAS_AUDITOR

# sidebar
with st.sidebar:
    st.markdown("## 🅰 Plataforma")
    st.caption("Aprendizaje federado con privacidad diferencial")
    st.markdown("---")

    for nombre, _fn in paginas_visibles.items():
        is_active = st.session_state["page"] == nombre
        if st.button(
            nombre,
            key=f"nav_{nombre}",
            use_container_width=True,
            type="primary" if is_active else "secondary",
        ):
            st.session_state["page"] = nombre
            st.rerun()

    st.markdown("---")
    st.caption(f"{st.session_state['usuario']}  ·  {rol}")
    if st.button("Cerrar sesión", use_container_width=True):
        st.session_state.clear()
        st.rerun()

# renderizar página activa
paginas_visibles[st.session_state["page"]]()
