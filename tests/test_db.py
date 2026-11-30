"""
Tests de la capa de persistencia (MetricsRepository = API pública, según el
diagrama de clases). Cubren el round-trip de escritura/lectura y, en particular,
la regresión del bug donde `listar_experimentos` NO deserializaba el JSON de
`hiperparametros` (a diferencia de `obtener_experimento`), lo que rompía el panel.
"""
from src.common.db import MetricsRepository


def _repo() -> MetricsRepository:
    return MetricsRepository()


def test_guardar_y_obtener_experimento_devuelve_hiperparametros_dict():
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp-test", hiperparametros={"num_rounds": 3, "learning_rate": 1e-3},
        presupuesto_epsilon=8.0,
    )
    exp = repo.obtener_experimento(run_id)
    assert exp is not None
    assert isinstance(exp["hiperparametros"], dict)
    assert exp["hiperparametros"]["num_rounds"] == 3
    assert exp["estado"] == "configurado"


def test_listar_experimentos_deserializa_hiperparametros():
    """Regresión: listar_experimentos DEBE devolver hiperparametros como dict,
    igual que obtener_experimento. Antes devolvía un str y rompía el panel
    (AttributeError: 'str' object has no attribute 'get')."""
    repo = _repo()
    repo.guardar_experimento(
        nombre="exp-a", hiperparametros={"num_rounds": 5}, presupuesto_epsilon=8.0)
    exps = repo.listar_experimentos()
    assert len(exps) == 1
    assert isinstance(exps[0]["hiperparametros"], dict)
    assert exps[0]["hiperparametros"]["num_rounds"] == 5


def test_ronda_round_trip_con_metricas_por_nodo():
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp", hiperparametros={"num_rounds": 1}, presupuesto_epsilon=8.0)
    repo.registrar_nodo("node_1", "SHA256:aa")
    repo.iniciar(run_id)
    repo.guardar_ronda(
        run_id, 1,
        auc_global=0.66, accuracy_global=0.9, loss_global=0.2,
        epsilon_accumulated=1.5,
        node_metrics=[{"node_id": "node_1", "loss_local": 0.21,
                       "epsilon_local": 1.5, "num_samples": 100, "participated": 1}],
    )
    rondas = repo.obtener_rondas(run_id)
    assert len(rondas) == 1
    assert rondas[0]["numero_ronda"] == 1
    assert rondas[0]["loss_global"] == 0.2
    metr = repo.obtener_metricas_nodo(run_id)
    assert any(m["node_id"] == "node_1" and m["participated"] == 1 for m in metr)


def test_presupuesto_epsilon_no_supera_10():
    import pytest
    repo = _repo()
    with pytest.raises(Exception):
        repo.guardar_experimento(
            nombre="malo", hiperparametros={}, presupuesto_epsilon=11.0)


def test_registrar_nodo_duplicado_falla():
    import pytest
    from src.common.db import NodeAlreadyExists
    repo = _repo()
    repo.registrar_nodo("node_1", "SHA256:aa")
    with pytest.raises(NodeAlreadyExists):
        repo.registrar_nodo("node_1", "SHA256:bb")


def test_migracion_renombra_columna_epsilon_sin_perder_datos(tmp_path, monkeypatch):
    """Una base VIEJA (columna epsilon_acumulado) se migra a epsilon_accumulated
    en init_db, conservando el dato. Prueba de 'sin romper nada' para D3."""
    import sqlite3
    from src.common import db
    dbfile = tmp_path / "vieja.db"
    monkeypatch.setenv("TFG_DB_PATH", str(dbfile))
    conn = sqlite3.connect(str(dbfile))
    conn.executescript(
        "CREATE TABLE rounds (run_id TEXT, numero_ronda INTEGER, epsilon_acumulado REAL, "
        "estado TEXT NOT NULL DEFAULT 'exitosa', timestamp TEXT NOT NULL DEFAULT '', "
        "PRIMARY KEY (run_id, numero_ronda));"
        "INSERT INTO rounds (run_id, numero_ronda, epsilon_acumulado, timestamp) "
        "VALUES ('r1', 1, 7.996, '2026-01-01');")
    conn.commit(); conn.close()

    db.init_db()   # debe renombrar la columna in-place

    conn = sqlite3.connect(str(dbfile))
    cols = [r[1] for r in conn.execute("PRAGMA table_info(rounds)").fetchall()]
    val = conn.execute("SELECT epsilon_accumulated FROM rounds WHERE run_id='r1'").fetchone()[0]
    conn.close()
    assert "epsilon_accumulated" in cols and "epsilon_acumulado" not in cols
    assert val == 7.996   # dato intacto


def test_control_reactivo_solicitar_y_consumir_inicio():
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp", hiperparametros={"num_rounds": 1}, presupuesto_epsilon=8.0)
    repo.solicitar_inicio(run_id)
    assert repo.obtener_inicio_pendiente()["run_id"] == run_id
    assert repo.consumir_inicio(run_id) is True     # primer consumo toma la orden
    assert repo.consumir_inicio(run_id) is False    # no hay doble disparo
    assert repo.obtener_inicio_pendiente() is None


def test_control_reactivo_solicitar_detencion():
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp", hiperparametros={"num_rounds": 1}, presupuesto_epsilon=8.0)
    assert repo.debe_detener(run_id) is False
    repo.solicitar_detencion(run_id)
    assert repo.debe_detener(run_id) is True


def test_control_reactivo_solicitar_y_consumir_evaluacion():
    """HU-011: el panel marca solicitar_evaluacion sobre un experimento TERMINAL;
    el evaluador daemon lo consume de forma atomica (sin doble disparo)."""
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp", hiperparametros={"num_rounds": 1}, presupuesto_epsilon=8.0)
    repo.iniciar(run_id)
    repo.finalizar(run_id)   # estado terminal: completado
    assert repo.obtener_evaluacion_pendiente() is None
    repo.solicitar_evaluacion(run_id)
    pendiente = repo.obtener_evaluacion_pendiente()
    assert pendiente is not None and pendiente["run_id"] == run_id
    assert repo.consumir_evaluacion(run_id) is True
    assert repo.consumir_evaluacion(run_id) is False   # no hay doble disparo
    assert repo.obtener_evaluacion_pendiente() is None


def test_evaluacion_pendiente_ignora_experimentos_no_terminales():
    """No tiene sentido evaluar un experimento 'configurado' o 'en_curso'."""
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp", hiperparametros={"num_rounds": 1}, presupuesto_epsilon=8.0)
    repo.solicitar_evaluacion(run_id)   # estado sigue 'configurado'
    assert repo.obtener_evaluacion_pendiente() is None


def test_exportar_historial_produce_db_autocontenida(tmp_path):
    import sqlite3
    repo = _repo()
    run_id = repo.guardar_experimento(
        nombre="exp", hiperparametros={"num_rounds": 1}, presupuesto_epsilon=8.0)
    repo.registrar_nodo("node_1", "SHA256:aa")
    repo.iniciar(run_id)
    repo.guardar_ronda(
        run_id, 1, auc_global=0.66, accuracy_global=0.9, loss_global=0.2,
        epsilon_accumulated=1.5,
        node_metrics=[{"node_id": "node_1", "loss_local": 0.21, "epsilon_local": 1.5,
                       "num_samples": 100, "participated": 1}])
    dest = repo.exportar_historial(run_id, dest=tmp_path / "export.db")
    assert dest.exists()
    # Abrir el .db exportado de forma independiente (sin el sistema que lo generó).
    conn = sqlite3.connect(str(dest))
    conn.row_factory = sqlite3.Row
    try:
        exps = conn.execute("SELECT * FROM experiments").fetchall()
        rondas = conn.execute("SELECT * FROM rounds WHERE run_id = ?", (run_id,)).fetchall()
        nm = conn.execute("SELECT * FROM node_round_metrics WHERE run_id = ?", (run_id,)).fetchall()
    finally:
        conn.close()
    assert len(exps) == 1 and exps[0]["run_id"] == run_id
    assert len(rondas) == 1 and rondas[0]["loss_global"] == 0.2
    assert len(nm) == 1 and nm[0]["node_id"] == "node_1"


def test_verificacion_nodos_ciclo_solicitar_tomar_completar():
    """Panel -> supervisor: la solicitud se toma una sola vez (atómica) y el
    resultado vuelve deserializado al panel."""
    repo = _repo()
    check_id = repo.solicitar_verificacion_nodos()
    assert repo.obtener_verificacion(check_id)["estado"] == "pendiente"
    # Un segundo click mientras está sin resolver NO encola otra solicitud.
    assert repo.solicitar_verificacion_nodos() == check_id

    assert repo.tomar_verificacion_pendiente() == check_id
    assert repo.tomar_verificacion_pendiente() is None   # ya tomada
    assert repo.obtener_verificacion(check_id)["estado"] == "en_proceso"

    resultado = {"nodos": [{"node_id": "node_1", "accion": "reiniciado",
                            "sin_memoria": True, "error": None}]}
    repo.completar_verificacion(check_id, resultado)
    chk = repo.obtener_verificacion(check_id)
    assert chk["estado"] == "completada"
    assert chk["resultado"] == resultado
    # Resuelta la anterior, un nuevo click crea una solicitud nueva.
    assert repo.solicitar_verificacion_nodos() != check_id
