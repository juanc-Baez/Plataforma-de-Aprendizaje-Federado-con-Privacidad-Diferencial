"""
Persistencia SQLite — store de entidades del entrenamiento federado.

NO es un "log de metricas": modela el entrenamiento como una ENTIDAD con ciclo
de vida propio (configurado -> en_curso -> completado/detenido/fallido), no
como una tabla de eventos sueltos.

Modelo de datos:
    experiments ──< rounds ──< node_round_metrics >── nodes
    experiments ──| model_evaluations (0..1)
    nodes  = registro GLOBAL del consorcio, NO atado a un experimento puntual.
             La participacion de cada nodo por experimento vive en node_round_metrics.

Identidad: `run_id` (TEXT) es la clave de negocio del experimento. Las PKs de
rounds y node_round_metrics son COMPUESTAS sobre run_id (no surrogadas), asi
una fila de metricas siempre queda ligada explicitamente a su experimento y ronda.

Estados del experimento:
    configurado          -> creado, sin correr
    en_curso             -> en ejecucion
    completado           -> finalizado por agotar las rondas
    detenido_privacidad  -> detenido porque se agotó el presupuesto de privacidad ε
    detenido_operador    -> detenido manualmente desde el panel
    fallido              -> aborto por error

Decision de metrica: problema multi-label desbalanceado donde accuracy engaña
(un modelo que predice "todo negativo" saca accuracy alta). Por ronda la
metrica PRINCIPAL es `auc_global`; `accuracy_global` queda como secundaria.

Concurrencia: el agregador ESCRIBE y el panel Streamlit LEE en paralelo. WAL
permite lecturas sin bloquear la escritura.

Ruta de la base: env TFG_DB_PATH (default ./outputs/tfg.db). En Docker apunta a
un VOLUMEN escribible compartido entre agregador y panel. .db esta en .gitignore.
"""
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

EPSILON_MAX = 10.0  # presupuesto maximo de privacidad diferencial admitido por el sistema

# Estados del experimento (EXPERIMENTS.estado).
ESTADO_CONFIGURADO         = "configurado"
ESTADO_EN_CURSO            = "en_curso"
ESTADO_COMPLETADO          = "completado"            # finalizado por rondas
ESTADO_DETENIDO_PRIVACIDAD = "detenido_privacidad"   # presupuesto ε agotado
ESTADO_DETENIDO_OPERADOR   = "detenido_operador"     # detenido desde el panel
ESTADO_FALLIDO             = "fallido"

# Estados de ronda (ROUNDS.estado).
RONDA_EXITOSA = "exitosa"
RONDA_FALLIDA = "fallida"

_DEFAULT_DB_PATH = Path(__file__).parent.parent.parent / "outputs" / "tfg.db"


def _db_path() -> Path:
    return Path(os.environ.get("TFG_DB_PATH", str(_DEFAULT_DB_PATH)))


def _now() -> str:
    """Timestamp ISO-8601 en UTC (ordenable lexicograficamente)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _gen_run_id() -> str:
    """run_id legible por defecto (la app puede pasar uno propio)."""
    return f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


# ----------------------------------------------------------------------
# Conexion
# ----------------------------------------------------------------------
@contextmanager
def get_conn(readonly: bool = False) -> Iterator[sqlite3.Connection]:
    """
    Conexion configurada. `readonly=True` para el panel (modo solo-lectura;
    nunca puede corromper lo que el agregador escribe).

    PRAGMA foreign_keys=ON   -> integridad referencial (no es default en SQLite).
    PRAGMA journal_mode=WAL  -> lectores y escritor concurrentes sin bloqueo.
    """
    path = _db_path()
    if readonly:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


# ----------------------------------------------------------------------
# Esquema
# ----------------------------------------------------------------------
_SCHEMA = """
-- EXPERIMENTS
CREATE TABLE IF NOT EXISTS experiments (
    run_id              TEXT PRIMARY KEY,
    nombre              TEXT,
    hiperparametros     TEXT NOT NULL,   -- JSON: {num_rounds, learning_rate, batch_size}
    presupuesto_epsilon REAL NOT NULL CHECK (presupuesto_epsilon <= 10.0),  -- EPSILON_MAX
    delta               REAL NOT NULL,
    noise_multiplier    REAL,
    estado              TEXT NOT NULL DEFAULT 'configurado',
    motivo_finalizacion TEXT,
    fecha_inicio        TEXT,
    fecha_fin           TEXT,
    -- Flags de control (patron reactivo): el panel-operador los escribe, el agregador
    -- daemon los pollea. solicitar_inicio: arrancar la corrida; solicitar_detencion: cortarla.
    solicitar_inicio    INTEGER NOT NULL DEFAULT 0,
    solicitar_detencion INTEGER NOT NULL DEFAULT 0,
    solicitar_evaluacion INTEGER NOT NULL DEFAULT 0
);

-- NODES: registro GLOBAL del consorcio. node_id PK = control de duplicados.
CREATE TABLE IF NOT EXISTS nodes (
    node_id                 TEXT PRIMARY KEY,
    fingerprint_certificado TEXT NOT NULL,
    fecha_alta              TEXT NOT NULL
);

-- ROUNDS: metricas globales por ronda. PK compuesta (run_id, numero_ronda).
-- auc_global = metrica principal (multi-label); accuracy_global = secundaria.
CREATE TABLE IF NOT EXISTS rounds (
    run_id           TEXT    NOT NULL,
    numero_ronda     INTEGER NOT NULL,
    auc_global       REAL,
    accuracy_global  REAL,
    loss_global      REAL,
    epsilon_accumulated REAL,
    estado           TEXT    NOT NULL DEFAULT 'exitosa',
    timestamp        TEXT    NOT NULL,
    PRIMARY KEY (run_id, numero_ronda),
    FOREIGN KEY (run_id) REFERENCES experiments(run_id) ON DELETE CASCADE
);

-- NODE_ROUND_METRICS: metricas locales por nodo y ronda. PK compuesta.
CREATE TABLE IF NOT EXISTS node_round_metrics (
    run_id         TEXT    NOT NULL,
    numero_ronda   INTEGER NOT NULL,
    node_id        TEXT    NOT NULL,
    loss_local     REAL,
    accuracy_local REAL,
    epsilon_local  REAL,
    num_samples    INTEGER,             -- peso FedAvg (tamaño de la particion local del nodo)
    participated   INTEGER NOT NULL DEFAULT 1,  -- 0/1: si el nodo participo en esta ronda
    PRIMARY KEY (run_id, numero_ronda, node_id),
    FOREIGN KEY (run_id, numero_ronda)
        REFERENCES rounds(run_id, numero_ronda) ON DELETE CASCADE,
    FOREIGN KEY (node_id) REFERENCES nodes(node_id)
);

-- MODEL_EVALUATIONS: evaluacion final sobre el test global. 0..1 por experimento.
CREATE TABLE IF NOT EXISTS model_evaluations (
    run_id                 TEXT PRIMARY KEY,
    auc_global             REAL,
    auc_por_patologia      TEXT,   -- JSON: {patologia: auc}
    precision_global       REAL,
    recall_global          REAL,
    f1_global              REAL,
    path_modelo_exportado  TEXT,
    arquitectura           TEXT,
    num_parametros         INTEGER,
    timestamp_evaluacion   TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES experiments(run_id) ON DELETE CASCADE
);

-- USERS: autenticacion del panel de operacion. Roles: operador (acciones)
-- y auditor (solo lectura). password_hash = bcrypt. Bloqueo a los 5 intentos fallidos.
CREATE TABLE IF NOT EXISTS users (
    username            TEXT PRIMARY KEY,
    password_hash       TEXT NOT NULL,
    rol                 TEXT NOT NULL CHECK (rol IN ('operador', 'auditor')),
    must_change         INTEGER NOT NULL DEFAULT 1,   -- fuerza cambio en el primer login
    failed_attempts     INTEGER NOT NULL DEFAULT 0,
    locked              INTEGER NOT NULL DEFAULT 0,
    password_changed_at TEXT,
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

-- NODE_CHECKS: verificaciones de nodos pedidas desde el panel. El panel INSERTA
-- una solicitud 'pendiente'; el supervisor (daemon) la toma, revisa los contenedores
-- de los nodos, reinicia los caidos y guarda el resultado (JSON) como 'completada'.
CREATE TABLE IF NOT EXISTS node_checks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    estado        TEXT NOT NULL DEFAULT 'pendiente'
                  CHECK (estado IN ('pendiente', 'en_proceso', 'completada', 'fallida')),
    solicitado_en TEXT NOT NULL,
    completado_en TEXT,
    resultado     TEXT
);
"""

# Migraciones aditivas para bases YA creadas (CREATE TABLE IF NOT EXISTS no altera una
# tabla existente). Cada ALTER es idempotente: si la columna ya existe, SQLite lanza
# OperationalError y se ignora.
_MIGRACIONES = [
    "ALTER TABLE experiments ADD COLUMN solicitar_inicio INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE experiments ADD COLUMN solicitar_detencion INTEGER NOT NULL DEFAULT 0",
    "ALTER TABLE experiments ADD COLUMN solicitar_evaluacion INTEGER NOT NULL DEFAULT 0",
    # Estandariza el nombre de la columna a ingles (epsilon_accumulated). En bases
    # nuevas la columna ya existe con el nombre nuevo -> el RENAME falla y se
    # ignora; en bases viejas renombra sin perder datos.
    "ALTER TABLE rounds RENAME COLUMN epsilon_acumulado TO epsilon_accumulated",
]


def init_db() -> None:
    """Crea el esquema si no existe + aplica migraciones aditivas. Idempotente."""
    with get_conn() as conn:
        conn.executescript(_SCHEMA)
        for sql in _MIGRACIONES:
            try:
                conn.execute(sql)
            except sqlite3.OperationalError:
                pass  # la columna ya existe
        conn.commit()


# ----------------------------------------------------------------------
# EXPERIMENTS — ciclo de vida iniciar/finalizar/detener
# ----------------------------------------------------------------------
def create_experiment(
    nombre: str,
    hiperparametros: Dict,
    presupuesto_epsilon: Optional[float],
    delta: float = 1e-5,
    run_id: Optional[str] = None,
) -> str:
    """
    Persiste una configuracion en estado 'configurado'. El CHECK de la tabla
    rechaza ε>10 a nivel de base. `hiperparametros` se guarda como JSON
    (num_rounds, learning_rate, batch_size, ...). Devuelve el run_id.
    Si presupuesto_epsilon es None, el entrenamiento corre sin DP.
    """
    if presupuesto_epsilon is not None and presupuesto_epsilon > EPSILON_MAX:
        raise ValueError(
            f"presupuesto_epsilon={presupuesto_epsilon} excede ε≤{EPSILON_MAX}."
        )
    run_id = run_id or _gen_run_id()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO experiments
               (run_id, nombre, hiperparametros, presupuesto_epsilon, delta, estado)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run_id, nombre, json.dumps(hiperparametros),
             presupuesto_epsilon, delta, ESTADO_CONFIGURADO),
        )
        conn.commit()
    return run_id


def iniciar_experimento(run_id: str) -> None:
    """Experiment.iniciar(): pasa a 'en_curso' y sella fecha_inicio."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE experiments SET estado = ?, fecha_inicio = ? WHERE run_id = ?",
            (ESTADO_EN_CURSO, _now(), run_id),
        )
        conn.commit()


def finalizar_experimento(run_id: str) -> None:
    """Experiment.finalizar(): 'completado' por agotar rondas + fecha_fin."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE experiments SET estado = ?, fecha_fin = ? WHERE run_id = ?",
            (ESTADO_COMPLETADO, _now(), run_id),
        )
        conn.commit()


def detener_experimento(run_id: str, motivo: str,
                        estado: str = ESTADO_DETENIDO_PRIVACIDAD) -> None:
    """Marca un estado terminal (detenido/fallido) con motivo y fecha_fin."""
    with get_conn() as conn:
        conn.execute(
            """UPDATE experiments
               SET estado = ?, motivo_finalizacion = ?, fecha_fin = ?
               WHERE run_id = ?""",
            (estado, motivo, _now(), run_id),
        )
        conn.commit()


def set_noise_multiplier(run_id: str, noise_multiplier: float) -> None:
    """Guarda el multiplicador de ruido (sigma) que Opacus aplicó realmente en esta corrida."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE experiments SET noise_multiplier = ? WHERE run_id = ?",
            (noise_multiplier, run_id),
        )
        conn.commit()


def get_experiment(run_id: str) -> Optional[Dict]:
    with get_conn(readonly=True) as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["hiperparametros"] = json.loads(d["hiperparametros"] or "{}")
        return d


def list_experiments() -> List[Dict]:
    with get_conn(readonly=True) as conn:
        rows = conn.execute(
            "SELECT * FROM experiments ORDER BY rowid DESC"
        ).fetchall()
        out: List[Dict] = []
        for r in rows:
            d = dict(r)
            # Deserializa hiperparametros igual que get_experiment: el contrato es
            # SIEMPRE dict, para que el panel lo reciba parseado y no como string JSON.
            d["hiperparametros"] = json.loads(d["hiperparametros"] or "{}")
            out.append(d)
        return out


def get_latest_configured() -> Optional[Dict]:
    """El experimento mas reciente listo para correr (lo lee el agregador)."""
    with get_conn(readonly=True) as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE estado = ? ORDER BY rowid DESC LIMIT 1",
            (ESTADO_CONFIGURADO,),
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["hiperparametros"] = json.loads(d["hiperparametros"] or "{}")
        return d


# ----------------------------------------------------------------------
# CONTROL REACTIVO — flags que el panel escribe y el agregador daemon pollea
# ----------------------------------------------------------------------
def solicitar_inicio(run_id: str) -> None:
    """El panel pide arrancar la corrida: marca el flag. NO ejecuta nada."""
    with get_conn() as conn:
        conn.execute("UPDATE experiments SET solicitar_inicio = 1 WHERE run_id = ?", (run_id,))
        conn.commit()


def solicitar_detencion(run_id: str) -> None:
    """El panel pide cortar la corrida en curso: marca el flag."""
    with get_conn() as conn:
        conn.execute("UPDATE experiments SET solicitar_detencion = 1 WHERE run_id = ?", (run_id,))
        conn.commit()


def consumir_inicio(run_id: str) -> bool:
    """El agregador consume el flag de inicio de forma ATOMICA (evita doble disparo).
    Devuelve True si este llamado fue el que tomo la orden (rowcount==1)."""
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE experiments SET solicitar_inicio = 0 "
            "WHERE run_id = ? AND solicitar_inicio = 1", (run_id,))
        conn.commit()
        return cur.rowcount == 1


def debe_detener(run_id: str) -> bool:
    """¿El operador pidio detener? Lo consulta el agregador entre rondas (configure_fit)."""
    with get_conn(readonly=True) as conn:
        row = conn.execute(
            "SELECT solicitar_detencion FROM experiments WHERE run_id = ?", (run_id,)).fetchone()
        return bool(row and row["solicitar_detencion"])


def get_pending_start() -> Optional[Dict]:
    """El experimento 'configurado' mas reciente con solicitar_inicio=1 (lo pollea el daemon)."""
    with get_conn(readonly=True) as conn:
        row = conn.execute(
            "SELECT * FROM experiments WHERE estado = ? AND solicitar_inicio = 1 "
            "ORDER BY rowid DESC LIMIT 1", (ESTADO_CONFIGURADO,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["hiperparametros"] = json.loads(d["hiperparametros"] or "{}")
        return d


# Estados terminales sobre los que tiene sentido pedir evaluacion.
_ESTADOS_EVALUABLES = (ESTADO_COMPLETADO, ESTADO_DETENIDO_PRIVACIDAD, ESTADO_DETENIDO_OPERADOR)


def solicitar_evaluacion(run_id: str) -> None:
    """El panel pide evaluar un experimento terminal: marca el flag.
    NO ejecuta nada; el servicio evaluador en modo daemon lo pollea."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE experiments SET solicitar_evaluacion = 1 WHERE run_id = ?", (run_id,))
        conn.commit()


def consumir_evaluacion(run_id: str) -> bool:
    """El evaluador consume el flag de forma ATOMICA (evita doble disparo).
    Devuelve True si este llamado fue el que tomo la orden (rowcount==1)."""
    with get_conn() as conn:
        cur = conn.execute(
            "UPDATE experiments SET solicitar_evaluacion = 0 "
            "WHERE run_id = ? AND solicitar_evaluacion = 1", (run_id,))
        conn.commit()
        return cur.rowcount == 1


def get_pending_evaluation() -> Optional[Dict]:
    """El experimento terminal mas reciente con solicitar_evaluacion=1 (lo pollea
    el evaluador en modo daemon)."""
    placeholders = ",".join("?" * len(_ESTADOS_EVALUABLES))
    with get_conn(readonly=True) as conn:
        row = conn.execute(
            f"SELECT * FROM experiments WHERE estado IN ({placeholders}) "
            "AND solicitar_evaluacion = 1 ORDER BY rowid DESC LIMIT 1",
            _ESTADOS_EVALUABLES).fetchone()
        if not row:
            return None
        d = dict(row)
        d["hiperparametros"] = json.loads(d["hiperparametros"] or "{}")
        return d


# ----------------------------------------------------------------------
# NODE_CHECKS — verificacion/recuperacion de nodos (panel -> supervisor daemon)
# ----------------------------------------------------------------------
def solicitar_verificacion_nodos() -> int:
    """El panel pide verificar los nodos. NO toca Docker; el supervisor lo pollea.
    Si ya hay una solicitud sin resolver, la reutiliza (evita encolar duplicados)."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM node_checks WHERE estado IN ('pendiente', 'en_proceso') "
            "ORDER BY id DESC LIMIT 1").fetchone()
        if row:
            return int(row["id"])
        cur = conn.execute(
            "INSERT INTO node_checks (estado, solicitado_en) VALUES ('pendiente', ?)",
            (_now(),))
        conn.commit()
        return int(cur.lastrowid)


def tomar_verificacion_pendiente() -> Optional[int]:
    """El supervisor toma la solicitud pendiente mas antigua de forma ATOMICA
    (pendiente -> en_proceso). Devuelve su id, o None si no hay ninguna."""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id FROM node_checks WHERE estado = 'pendiente' "
            "ORDER BY id LIMIT 1").fetchone()
        if not row:
            return None
        cur = conn.execute(
            "UPDATE node_checks SET estado = 'en_proceso' "
            "WHERE id = ? AND estado = 'pendiente'", (row["id"],))
        conn.commit()
        return int(row["id"]) if cur.rowcount == 1 else None


def completar_verificacion(check_id: int, resultado: Dict, ok: bool = True) -> None:
    """El supervisor guarda el resultado de la verificacion."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE node_checks SET estado = ?, completado_en = ?, resultado = ? "
            "WHERE id = ?",
            ("completada" if ok else "fallida", _now(),
             json.dumps(resultado, ensure_ascii=False), check_id))
        conn.commit()


def get_node_check(check_id: int) -> Optional[Dict]:
    with get_conn(readonly=True) as conn:
        row = conn.execute("SELECT * FROM node_checks WHERE id = ?", (check_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        d["resultado"] = json.loads(d["resultado"]) if d["resultado"] else None
        return d


# ----------------------------------------------------------------------
# USERS — autenticacion del panel
# ----------------------------------------------------------------------
MAX_FAILED_ATTEMPTS = 5  # bloqueo de la cuenta a los 5 intentos fallidos


def crear_usuario(username: str, password_hash: str, rol: str,
                  must_change: bool = True) -> None:
    """Alta de usuario del panel. rol in ('operador','auditor')."""
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO users (username, password_hash, rol, must_change) "
            "VALUES (?, ?, ?, ?)",
            (username, password_hash, rol, 1 if must_change else 0))
        conn.commit()


def get_usuario(username: str) -> Optional[Dict]:
    with get_conn(readonly=True) as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None


def contar_usuarios() -> int:
    with get_conn(readonly=True) as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def actualizar_password(username: str, password_hash: str) -> None:
    """Cambia la contraseña: limpia must_change y registra la fecha del cambio."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET password_hash = ?, must_change = 0, "
            "password_changed_at = ? WHERE username = ?",
            (password_hash, _now(), username))
        conn.commit()


def incrementar_intentos(username: str) -> int:
    """+1 intento fallido; bloquea al llegar a MAX_FAILED_ATTEMPTS. Devuelve el conteo."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET failed_attempts = failed_attempts + 1 WHERE username = ?",
            (username,))
        row = conn.execute(
            "SELECT failed_attempts FROM users WHERE username = ?", (username,)).fetchone()
        n = row["failed_attempts"] if row else 0
        if n >= MAX_FAILED_ATTEMPTS:
            conn.execute("UPDATE users SET locked = 1 WHERE username = ?", (username,))
        conn.commit()
        return n


def resetear_intentos(username: str) -> None:
    """Login exitoso: limpia el contador de intentos fallidos."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET failed_attempts = 0 WHERE username = ?", (username,))
        conn.commit()


def desbloquear_usuario(username: str) -> None:
    """Desbloqueo manual (otro operador): limpia locked + intentos."""
    with get_conn() as conn:
        conn.execute(
            "UPDATE users SET locked = 0, failed_attempts = 0 WHERE username = ?", (username,))
        conn.commit()


# ----------------------------------------------------------------------
# NODES — registro global del consorcio
# ----------------------------------------------------------------------
class NodeAlreadyExists(Exception):
    """node_id repetido."""


def register_node(node_id: str, fingerprint_certificado: str) -> str:
    """Alta de nodo en el consorcio. Rechaza node_id duplicado."""
    with get_conn() as conn:
        try:
            conn.execute(
                "INSERT INTO nodes (node_id, fingerprint_certificado, fecha_alta) "
                "VALUES (?, ?, ?)",
                (node_id, fingerprint_certificado, _now()),
            )
            conn.commit()
            return node_id
        except sqlite3.IntegrityError as exc:
            raise NodeAlreadyExists(
                f"El nodo '{node_id}' ya esta registrado en el consorcio."
            ) from exc


def list_nodes() -> List[Dict]:
    with get_conn(readonly=True) as conn:
        rows = conn.execute(
            "SELECT * FROM nodes ORDER BY fecha_alta"
        ).fetchall()
        return [dict(r) for r in rows]


# ----------------------------------------------------------------------
# ROUNDS + NODE_ROUND_METRICS
# ----------------------------------------------------------------------
def record_round(
    run_id: str,
    numero_ronda: int,
    auc_global: Optional[float],
    accuracy_global: Optional[float],
    loss_global: Optional[float],
    epsilon_accumulated: Optional[float],
    node_metrics: List[Dict],
) -> None:
    """
    Persiste UNA ronda completa de forma ATOMICA: la metrica global y los N
    registros por nodo entran en la MISMA transaccion. Si algo falla, rollback
    total -> sin registros parciales, y se relanza el error.

    node_metrics: lista de dicts con node_id, loss_local, accuracy_local,
                  epsilon_local, num_samples, participated (0/1, default 1).
    """
    with get_conn() as conn:
        try:
            conn.execute("BEGIN")
            conn.execute(
                """INSERT INTO rounds
                   (run_id, numero_ronda, auc_global, accuracy_global,
                    loss_global, epsilon_accumulated, estado, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, numero_ronda, auc_global, accuracy_global,
                 loss_global, epsilon_accumulated, RONDA_EXITOSA, _now()),
            )
            conn.executemany(
                """INSERT INTO node_round_metrics
                   (run_id, numero_ronda, node_id, loss_local, accuracy_local,
                    epsilon_local, num_samples, participated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                [(run_id, numero_ronda, m["node_id"], m.get("loss_local"),
                  m.get("accuracy_local"), m.get("epsilon_local"),
                  m.get("num_samples"), int(m.get("participated", 1)))
                 for m in node_metrics],
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def update_round_eval(run_id: str, numero_ronda: int,
                      auc_global: Optional[float],
                      accuracy_global: Optional[float]) -> None:
    """
    Rellena las métricas de evaluación por ronda (auc_global, accuracy_global) tras
    la evaluación distribuida en los nodos. La ronda ya existe (creada al agregar
    los pesos de esa ronda).
    """
    with get_conn() as conn:
        conn.execute(
            "UPDATE rounds SET auc_global = ?, accuracy_global = ? "
            "WHERE run_id = ? AND numero_ronda = ?",
            (auc_global, accuracy_global, run_id, numero_ronda),
        )
        conn.commit()


def mark_round_failed(run_id: str, numero_ronda: int) -> None:
    """Registra una ronda fallida sin metricas."""
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO rounds
               (run_id, numero_ronda, estado, timestamp)
               VALUES (?, ?, ?, ?)""",
            (run_id, numero_ronda, RONDA_FALLIDA, _now()),
        )
        conn.commit()


def get_rounds(run_id: str) -> List[Dict]:
    """Serie de rondas para los graficos del panel."""
    with get_conn(readonly=True) as conn:
        rows = conn.execute(
            "SELECT * FROM rounds WHERE run_id = ? ORDER BY numero_ronda",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_node_metrics(run_id: str) -> List[Dict]:
    """
    Detalle por nodo a lo largo de las rondas. `participated=0` queda explicito
    para no interpolar nodos ausentes con datos ficticios.
    """
    with get_conn(readonly=True) as conn:
        rows = conn.execute(
            """SELECT * FROM node_round_metrics
               WHERE run_id = ? ORDER BY node_id, numero_ronda""",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]


# ----------------------------------------------------------------------
# MODEL_EVALUATIONS
# ----------------------------------------------------------------------
def record_evaluation(
    run_id: str,
    auc_global: float,
    auc_por_patologia: Dict[str, float],
    precision_global: float,
    recall_global: float,
    f1_global: float,
    path_modelo_exportado: str,
    arquitectura: str,
    num_parametros: int,
) -> None:
    """Persiste la evaluacion final (0..1 por experimento; INSERT OR REPLACE)."""
    with get_conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO model_evaluations
               (run_id, auc_global, auc_por_patologia, precision_global,
                recall_global, f1_global, path_modelo_exportado, arquitectura,
                num_parametros, timestamp_evaluacion)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, auc_global, json.dumps(auc_por_patologia), precision_global,
             recall_global, f1_global, path_modelo_exportado, arquitectura,
             num_parametros, _now()),
        )
        conn.commit()


def get_evaluation(run_id: str) -> Optional[Dict]:
    """Devuelve la evaluacion persistida (nunca se recalcula)."""
    with get_conn(readonly=True) as conn:
        row = conn.execute(
            "SELECT * FROM model_evaluations WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["auc_por_patologia"] = json.loads(d["auc_por_patologia"] or "{}")
        return d


# ----------------------------------------------------------------------
# Fachada OO
# ----------------------------------------------------------------------
class MetricsRepository:
    """
    Fachada orientada a objetos de la persistencia. Delega en las funciones del
    modulo (ya testeadas). No retiene conexion viva a proposito: cada operacion
    abre/cierra la suya, patron robusto para WAL + acceso concurrente del panel.

    `guardar_ronda` SUBSUME las metricas locales en UNA transaccion atomica; por
    eso no hay un `guardar_metricas_locales` separado (separarlo romperia la
    atomicidad: podria quedar la ronda global sin sus filas por nodo).
    """

    def __init__(self) -> None:
        init_db()

    # --- escritura / ciclo de vida ---
    def guardar_experimento(self, nombre: str, hiperparametros: Dict,
                            presupuesto_epsilon: float, delta: float = 1e-5,
                            run_id: Optional[str] = None) -> str:
        return create_experiment(nombre, hiperparametros, presupuesto_epsilon,
                                 delta, run_id)

    def iniciar(self, run_id: str) -> None:
        iniciar_experimento(run_id)

    def finalizar(self, run_id: str) -> None:
        finalizar_experimento(run_id)

    def detener(self, run_id: str, motivo: str,
                estado: str = ESTADO_DETENIDO_PRIVACIDAD) -> None:
        detener_experimento(run_id, motivo, estado)

    def guardar_noise_multiplier(self, run_id: str, nm: float) -> None:
        set_noise_multiplier(run_id, nm)

    def registrar_nodo(self, node_id: str, fingerprint_certificado: str) -> str:
        return register_node(node_id, fingerprint_certificado)

    def guardar_ronda(self, run_id: str, numero_ronda: int, *,
                     auc_global: Optional[float], accuracy_global: Optional[float],
                     loss_global: Optional[float],
                     epsilon_accumulated: Optional[float],
                     node_metrics: List[Dict]) -> None:
        record_round(run_id, numero_ronda, auc_global, accuracy_global,
                     loss_global, epsilon_accumulated, node_metrics)

    def marcar_ronda_fallida(self, run_id: str, numero_ronda: int) -> None:
        mark_round_failed(run_id, numero_ronda)

    def actualizar_eval_ronda(self, run_id: str, numero_ronda: int,
                              auc_global: Optional[float],
                              accuracy_global: Optional[float]) -> None:
        update_round_eval(run_id, numero_ronda, auc_global, accuracy_global)

    def guardar_evaluacion(self, run_id: str, auc_global: float,
                          auc_por_patologia: Dict[str, float],
                          precision_global: float, recall_global: float,
                          f1_global: float, path_modelo_exportado: str,
                          arquitectura: str, num_parametros: int) -> None:
        record_evaluation(run_id, auc_global, auc_por_patologia, precision_global,
                          recall_global, f1_global, path_modelo_exportado,
                          arquitectura, num_parametros)

    # --- lectura (para el panel) ---
    def obtener_experimento(self, run_id: str) -> Optional[Dict]:
        return get_experiment(run_id)

    def listar_experimentos(self) -> List[Dict]:
        return list_experiments()

    def listar_nodos(self) -> List[Dict]:
        return list_nodes()

    def obtener_rondas(self, run_id: str) -> List[Dict]:
        return get_rounds(run_id)

    def obtener_metricas_nodo(self, run_id: str) -> List[Dict]:
        return get_node_metrics(run_id)

    def obtener_evaluacion(self, run_id: str) -> Optional[Dict]:
        return get_evaluation(run_id)

    # --- configuracion / control reactivo (patron panel <-> agregador daemon) ---
    def obtener_ultimo_configurado(self) -> Optional[Dict]:
        return get_latest_configured()

    def obtener_inicio_pendiente(self) -> Optional[Dict]:
        return get_pending_start()

    def solicitar_inicio(self, run_id: str) -> None:
        solicitar_inicio(run_id)

    def solicitar_detencion(self, run_id: str) -> None:
        solicitar_detencion(run_id)

    def consumir_inicio(self, run_id: str) -> bool:
        return consumir_inicio(run_id)

    def debe_detener(self, run_id: str) -> bool:
        return debe_detener(run_id)

    # --- control reactivo de la evaluacion (panel -> evaluador daemon) ---
    def obtener_evaluacion_pendiente(self) -> Optional[Dict]:
        return get_pending_evaluation()

    def solicitar_evaluacion(self, run_id: str) -> None:
        solicitar_evaluacion(run_id)

    def consumir_evaluacion(self, run_id: str) -> bool:
        return consumir_evaluacion(run_id)

    # --- verificacion de nodos (panel -> supervisor daemon) ---
    def solicitar_verificacion_nodos(self) -> int:
        return solicitar_verificacion_nodos()

    def tomar_verificacion_pendiente(self) -> Optional[int]:
        return tomar_verificacion_pendiente()

    def completar_verificacion(self, check_id: int, resultado: Dict, ok: bool = True) -> None:
        completar_verificacion(check_id, resultado, ok)

    def obtener_verificacion(self, check_id: int) -> Optional[Dict]:
        return get_node_check(check_id)

    # --- exportacion del historial como artefacto SQLite autocontenido ---
    def exportar_historial(self, run_id: str, dest: Optional[Path] = None) -> Path:
        """Exporta UN experimento a un .db autocontenido (configuracion + todas las
        rondas + metricas globales y por nodo + evaluacion + nodos referenciados).
        Legible con cualquier herramienta SQLite, sin dependencia del sistema."""
        if get_experiment(run_id) is None:
            raise ValueError(f"run_id inexistente: {run_id}")
        dest = Path(dest) if dest is not None else _db_path().parent / f"export_{run_id}.db"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()
        out = sqlite3.connect(str(dest))
        try:
            out.executescript(_SCHEMA)
            out.execute("ATTACH DATABASE ? AS src", (str(_db_path()),))
            # Orden respetando FKs: experiments -> nodes -> rounds -> node_round_metrics.
            out.execute("INSERT INTO experiments SELECT * FROM src.experiments WHERE run_id = ?", (run_id,))
            out.execute(
                "INSERT INTO nodes SELECT * FROM src.nodes WHERE node_id IN "
                "(SELECT DISTINCT node_id FROM src.node_round_metrics WHERE run_id = ?)", (run_id,))
            out.execute("INSERT INTO rounds SELECT * FROM src.rounds WHERE run_id = ?", (run_id,))
            out.execute("INSERT INTO node_round_metrics SELECT * FROM src.node_round_metrics WHERE run_id = ?", (run_id,))
            out.execute("INSERT INTO model_evaluations SELECT * FROM src.model_evaluations WHERE run_id = ?", (run_id,))
            out.commit()
            out.execute("DETACH DATABASE src")
        finally:
            out.close()
        return dest


if __name__ == "__main__":
    init_db()
    print(f"Base inicializada en: {_db_path()}")
