"""
Configuración de pytest: hace importable `src` y aísla la base SQLite por test.
Cada test corre contra un tfg.db temporal (TFG_DB_PATH), recreado desde cero, para
no tocar la base real de outputs/ ni depender del orden de ejecución.
"""
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def tmp_db(tmp_path, monkeypatch):
    """Apunta TFG_DB_PATH a una base temporal y la inicializa antes de cada test."""
    monkeypatch.setenv("TFG_DB_PATH", str(tmp_path / "test.db"))
    from src.common import db
    db.init_db()
    yield
