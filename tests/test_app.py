from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture()
def app(monkeypatch):
    monkeypatch.chdir(ROOT)
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    return at


def select(at, label):
    return next(s for s in at.selectbox if s.label == label)


def test_muestra_el_aviso_academico(app):
    assert "no es un diagnóstico" in app.info[0].value


def test_perfil_joven_sin_antecedentes_es_bajo_riesgo(app):
    app.number_input[0].set_value(25)
    app.button[0].click().run()

    assert not app.exception
    assert any("BAJO riesgo" in i.value for i in app.info)


def test_perfil_mayor_con_antecedentes_es_alto_riesgo(app):
    app.number_input[0].set_value(78)
    app.number_input[1].set_value(220.0)
    select(app, "Hipertensión diagnosticada").set_value("Sí")
    app.button[0].click().run()

    assert not app.exception
    assert "ALTO riesgo" in app.warning[0].value


def test_acepta_datos_desconocidos(app):
    app.number_input[2].set_value(0.0)
    select(app, "Estado de tabaquismo").set_value("Unknown")
    app.button[0].click().run()

    assert not app.exception
    assert "Puntaje del modelo" in app.success[0].value
