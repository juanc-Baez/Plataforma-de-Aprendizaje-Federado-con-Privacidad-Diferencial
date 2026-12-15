"""
Tests de autenticación del panel (HU-012): complejidad de contraseña, seed del
operador inicial con cambio forzado, y bloqueo a los 5 intentos fallidos.
La contraseña inicial se pasa explícita (PW_INICIAL); no hay una fija en el código.
"""
import pytest

from src.common import auth, db

PW_INICIAL = "ClaveInicial1!"


def test_validar_complejidad_rechaza_debiles():
    assert not auth.validar_complejidad("corta1!")[0]        # < 8
    assert not auth.validar_complejidad("minuscula1!")[0]    # sin mayúscula
    assert not auth.validar_complejidad("MAYUSCULA1!")[0]    # sin minúscula
    assert not auth.validar_complejidad("SinNumero!")[0]     # sin dígito
    assert not auth.validar_complejidad("SinSimbolo1")[0]    # sin especial
    assert auth.validar_complejidad("ClaveValida1!")[0]      # válida


def test_seed_operador_inicial_y_login():
    creado = auth.seed_operador_inicial(PW_INICIAL)
    assert creado == auth.DEFAULT_OPERADOR
    r = auth.autenticar(auth.DEFAULT_OPERADOR, PW_INICIAL)
    assert r.ok
    assert r.rol == "operador"
    assert r.must_change is True   # primer ingreso fuerza cambio


def test_seed_es_idempotente():
    auth.seed_operador_inicial(PW_INICIAL)
    assert auth.seed_operador_inicial(PW_INICIAL) is None   # no recrea si ya existe
    assert db.contar_usuarios() == 1


def test_lockout_a_los_5_intentos():
    auth.seed_operador_inicial(PW_INICIAL)
    for _ in range(db.MAX_FAILED_ATTEMPTS):
        r = auth.autenticar(auth.DEFAULT_OPERADOR, "PasswordIncorrecta1!")
        assert not r.ok
    # tras alcanzar el máximo, la cuenta queda bloqueada aun con la clave correcta
    r = auth.autenticar(auth.DEFAULT_OPERADOR, PW_INICIAL)
    assert not r.ok
    assert db.get_usuario(auth.DEFAULT_OPERADOR)["locked"] == 1


def test_cambiar_password_valida_complejidad():
    auth.seed_operador_inicial(PW_INICIAL)
    ok, _ = auth.cambiar_password(auth.DEFAULT_OPERADOR, "debil")
    assert not ok
    ok, _ = auth.cambiar_password(auth.DEFAULT_OPERADOR, "NuevaClave1!")
    assert ok
    # tras el cambio, ya no exige must_change
    r = auth.autenticar(auth.DEFAULT_OPERADOR, "NuevaClave1!")
    assert r.ok and r.must_change is False


def test_seed_toma_la_password_de_la_variable_de_entorno(monkeypatch):
    monkeypatch.setenv(auth.ENV_PASSWORD_INICIAL, "DesdeEntorno1!")
    auth.seed_operador_inicial()
    assert auth.autenticar(auth.DEFAULT_OPERADOR, "DesdeEntorno1!").ok


def test_seed_sin_password_genera_una_valida_y_la_informa(monkeypatch, capsys):
    monkeypatch.delenv(auth.ENV_PASSWORD_INICIAL, raising=False)
    auth.seed_operador_inicial()
    err = capsys.readouterr().err
    pw = err.split("Contraseña inicial: ")[1].split(" ")[0]
    assert auth.validar_complejidad(pw)[0]
    r = auth.autenticar(auth.DEFAULT_OPERADOR, pw)
    assert r.ok and r.must_change is True


def test_seed_rechaza_password_inicial_debil():
    with pytest.raises(ValueError):
        auth.seed_operador_inicial("debil")
    assert db.contar_usuarios() == 0
