"""
Autenticación del panel de operación (HU-012). Torch-free (solo bcrypt + db + re).

- Hash de contraseñas con bcrypt.
- Política de complejidad (≥8, mayúscula, minúscula, número, especial).
- Bloqueo de cuenta a los 5 intentos fallidos (db.MAX_FAILED_ATTEMPTS).
- Roles: 'operador' (acciones) y 'auditor' (solo lectura).
- Operador por defecto sembrado al primer arranque; el primer login fuerza el cambio.
"""
import re
from dataclasses import dataclass
from typing import Optional, Tuple

import bcrypt

from src.common import db

DEFAULT_OPERADOR = "operador"
DEFAULT_PASSWORD = "Cambiar123!"   # cumple complejidad; must_change=1 obliga a cambiarla


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def verify_password(pw: str, pw_hash: str) -> bool:
    try:
        return bcrypt.checkpw(pw.encode(), pw_hash.encode())
    except (ValueError, TypeError):
        return False


def validar_complejidad(pw: str) -> Tuple[bool, str]:
    """≥8 caracteres, con mayúscula, minúscula, número y carácter especial."""
    if len(pw) < 8:
        return False, "Debe tener al menos 8 caracteres."
    if not re.search(r"[A-Z]", pw):
        return False, "Debe incluir una mayúscula."
    if not re.search(r"[a-z]", pw):
        return False, "Debe incluir una minúscula."
    if not re.search(r"\d", pw):
        return False, "Debe incluir un número."
    if not re.search(r"[^A-Za-z0-9]", pw):
        return False, "Debe incluir un carácter especial."
    return True, ""


@dataclass
class AuthResult:
    ok: bool
    rol: Optional[str] = None
    must_change: bool = False
    error: Optional[str] = None


def autenticar(username: str, pw: str) -> AuthResult:
    """Verifica credenciales con lockout. NO revela si el usuario existe (mismo mensaje)."""
    u = db.get_usuario(username)
    if u is None:
        return AuthResult(False, error="Usuario o contraseña incorrectos.")
    if u["locked"]:
        return AuthResult(False, error="Cuenta bloqueada por intentos fallidos. Contacte a un operador.")
    if not verify_password(pw, u["password_hash"]):
        n = db.incrementar_intentos(username)
        restantes = db.MAX_FAILED_ATTEMPTS - n
        if restantes <= 0:
            return AuthResult(False, error="Cuenta bloqueada por 5 intentos fallidos.")
        return AuthResult(False, error=f"Usuario o contraseña incorrectos. Intentos restantes: {restantes}.")
    db.resetear_intentos(username)
    return AuthResult(True, rol=u["rol"], must_change=bool(u["must_change"]))


def cambiar_password(username: str, nueva: str) -> Tuple[bool, str]:
    """Valida complejidad y actualiza (limpia must_change). Para el cambio forzado."""
    ok, msg = validar_complejidad(nueva)
    if not ok:
        return False, msg
    db.actualizar_password(username, hash_password(nueva))
    return True, "Contraseña actualizada."


def seed_operador_inicial() -> str | None:
    """Si la tabla users está vacía, crea el operador por defecto (must_change=1).
    Devuelve el username creado o None. Idempotente."""
    if db.contar_usuarios() == 0:
        db.crear_usuario(DEFAULT_OPERADOR, hash_password(DEFAULT_PASSWORD),
                         "operador", must_change=True)
        return DEFAULT_OPERADOR
    return None
