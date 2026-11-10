"""Pruebas del preprocesamiento con datos ficticios (sin datos reales)."""

import pandas as pd
import pytest

from model.preprocesamiento import crear_preprocesador

CATEGORIAS = {"tipo_centro": ["Administrativo", "Propio", "Proyecto"]}
INDICADORES = ["es_mes_prima"]
VARIABLES = ["es_mes_prima", "tipo_centro", "personal_activo"]


@pytest.fixture
def aprendizaje() -> pd.DataFrame:
    """Dos centro-mes sin centros propios, con 10 y 30 personas."""
    return pd.DataFrame(
        {
            "es_mes_prima": [True, False],
            "tipo_centro": ["Proyecto", "Administrativo"],
            "personal_activo": [10, 30],
        }
    )


def test_columnas_en_orden(aprendizaje: pd.DataFrame) -> None:
    """Categorías, luego numéricas y al final indicadores, con todas las categorías."""
    preprocesador = crear_preprocesador(VARIABLES, CATEGORIAS, INDICADORES).fit(aprendizaje)
    assert list(preprocesador.get_feature_names_out()) == [
        "categoricas__tipo_centro_Administrativo",
        "categoricas__tipo_centro_Propio",
        "categoricas__tipo_centro_Proyecto",
        "numericas__personal_activo",
        "indicadores__es_mes_prima",
    ]


def test_categoria_que_no_estaba_en_el_aprendizaje(aprendizaje: pd.DataFrame) -> None:
    """Un centro propio nuevo tiene su columna aunque no hubo propios al ajustar."""
    preprocesador = crear_preprocesador(VARIABLES, CATEGORIAS, INDICADORES).fit(aprendizaje)
    nuevo = pd.DataFrame(
        {"es_mes_prima": [False], "tipo_centro": ["Propio"], "personal_activo": [20]}
    )
    assert preprocesador.transform(nuevo).tolist() == [[0, 1, 0, 0.5, 0]]


def test_escala_solo_con_el_aprendizaje(aprendizaje: pd.DataFrame) -> None:
    """El rango sale del aprendizaje (10 a 30): 50 personas quedan en 2, fuera de 0 a 1."""
    preprocesador = crear_preprocesador(VARIABLES, CATEGORIAS, INDICADORES).fit(aprendizaje)
    nuevo = pd.DataFrame(
        {"es_mes_prima": [True], "tipo_centro": ["Proyecto"], "personal_activo": [50]}
    )
    assert preprocesador.transform(nuevo).tolist() == [[0, 0, 1, 2.0, 1]]


def test_conjunto_sin_categorias(aprendizaje: pd.DataFrame) -> None:
    """Un conjunto solo con el personal genera una sola columna escalada."""
    preprocesador = crear_preprocesador(["personal_activo"], CATEGORIAS, INDICADORES)
    assert preprocesador.fit_transform(aprendizaje).tolist() == [[0.0], [1.0]]
