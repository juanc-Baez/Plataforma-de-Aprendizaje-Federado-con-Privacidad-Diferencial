"""
Usuarios del panel: contraseñas con bcrypt, reglas de complejidad y bloqueo a los
5 intentos fallidos. Hay dos roles, operador y auditor (solo lectura). Si no hay
usuarios se crea el operador inicial, que tiene que cambiar la contraseña al entrar.
"""
import os
import re
import secrets
import string
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import bcrypt

from src.common import db

DEFAULT_OPERADOR = "operador"
# Contraseña inicial del operador: se toma de esta variable de entorno; si no está
# definida se genera una al azar y se muestra una sola vez en el log del panel.
# En los dos casos se pide cambiarla en el primer ingreso.
ENV_PASSWORD_INICIAL = "TFG_ADMIN_PASSWORD"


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
    """Verifica las credenciales y cuenta los intentos fallidos. Si el usuario no
    existe da el mismo mensaje que con contraseña incorrecta."""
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
    """Valida la complejidad y guarda la contraseña nueva."""
    ok, msg = validar_complejidad(nueva)
    if not ok:
        return False, msg
    db.actualizar_password(username, hash_password(nueva))
    return True, "Contraseña actualizada."


def generar_password(largo: int = 16) -> str:
    """Contraseña al azar que cumple las reglas de complejidad."""
    alfabeto = string.ascii_letters + string.digits + "!@#$%&*-_"
    while True:
        pw = "".join(secrets.choice(alfabeto) for _ in range(largo))
        if validar_complejidad(pw)[0]:
            return pw


def seed_operador_inicial(password: Optional[str] = None) -> str | None:
    """Crea el operador inicial si no hay ningún usuario. Devuelve su nombre, o None
    si ya había usuarios. La contraseña sale del argumento, de TFG_ADMIN_PASSWORD o,
    si no hay ninguna, se genera y se escribe en stderr (log del contenedor)."""
    if db.contar_usuarios() != 0:
        return None
    pw = password or os.environ.get(ENV_PASSWORD_INICIAL)
    generada = not pw
    if generada:
        pw = generar_password()
    ok, msg = validar_complejidad(pw)
    if not ok:
        raise ValueError(f"La contraseña inicial no cumple la complejidad: {msg}")
    db.crear_usuario(DEFAULT_OPERADOR, hash_password(pw), "operador", must_change=True)
    if generada:
        print(f"[panel] Operador inicial '{DEFAULT_OPERADOR}' creado. Contraseña inicial: {pw} "
              f"(se pide cambiarla en el primer ingreso)", file=sys.stderr, flush=True)
    return DEFAULT_OPERADOR
