"""Pruebas de las formas de proyectar el flujo de caja con datos ficticios."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from model.formas_objetivo import FORMAS, ProyeccionObjetivo

COSTO_POR_PERSONA = 5.0
PERSONAL_NUEVO = 400


@pytest.fixture
def datos() -> tuple[pd.DataFrame, pd.Series]:
    """Seis centro-mes: el flujo es el personal por un costo de 5 por persona."""
    x = pd.DataFrame({"personal_activo": [2, 4, 10, 20, 50, 100], "otra": [1, 0, 1, 0, 1, 0]})
    return x, x["personal_activo"] * COSTO_POR_PERSONA


def test_flujo_aprende_el_flujo_tal_cual(datos: tuple[pd.DataFrame, pd.Series]) -> None:
    """Con la forma flujo, la proyección es la del modelo ajustado con el flujo."""
    x, y = datos
    modelo = ProyeccionObjetivo(LinearRegression(), forma="flujo").fit(x, y)
    directo = LinearRegression().fit(x, y)
    assert np.allclose(modelo.predict(x), directo.predict(x))


def test_log_flujo_siempre_positivo() -> None:
    """Con el logaritmo del flujo, la proyección es positiva aunque el modelo lineal baje de cero."""
    x = pd.DataFrame({"personal_activo": [1, 2, 3, 4], "tendencia": [4.0, 3.0, 2.0, 1.0]})
    y = pd.Series([1000.0, 100.0, 10.0, 1.0])
    nuevo = pd.DataFrame({"personal_activo": [5], "tendencia": [-10.0]})
    assert LinearRegression().fit(x[["tendencia"]], y).predict(nuevo[["tendencia"]])[0] < 0
    modelo = ProyeccionObjetivo(LinearRegression(), forma="log_flujo").fit(x[["tendencia"]], y)
    assert modelo.predict(nuevo[["tendencia"]])[0] > 0
    assert np.allclose(modelo.predict(x[["tendencia"]]), y)


def test_costo_persona_crece_con_el_personal(datos: tuple[pd.DataFrame, pd.Series]) -> None:
    """Con el costo por persona, un árbol proyecta por encima del máximo visto si crece el personal."""
    x, y = datos
    nuevo = pd.DataFrame({"personal_activo": [PERSONAL_NUEVO], "otra": [1]})
    arbol = DecisionTreeRegressor(random_state=0)
    assert arbol.fit(x, y).predict(nuevo)[0] <= y.max()
    modelo = ProyeccionObjetivo(arbol, forma="log_costo_persona").fit(x, y)
    assert modelo.predict(nuevo)[0] == pytest.approx(PERSONAL_NUEVO * COSTO_POR_PERSONA)
    assert np.allclose(modelo.predict(x), y)


def test_costo_persona_usa_el_personal_de_cada_fila() -> None:
    """La proyección es el costo por persona aprendido por el personal de la fila."""
    x = pd.DataFrame({"personal_activo": [1, 2, 4]})
    y = pd.Series([3.0, 12.0, 24.0])  # costos por persona 3, 6 y 6
    modelo = ProyeccionObjetivo(DummyRegressor(), forma="log_costo_persona").fit(x, y)
    costo = np.exp(np.mean(np.log([3.0, 6.0, 6.0])))
    assert np.allclose(modelo.predict(x), costo * x["personal_activo"].to_numpy())


@pytest.mark.parametrize("forma", ["log_flujo", "log_costo_persona"])
def test_flujo_no_positivo_se_detiene(forma: str) -> None:
    """Un flujo cero o negativo no tiene logaritmo: se detiene con mensaje."""
    x = pd.DataFrame({"personal_activo": [1, 2]})
    with pytest.raises(ValueError, match="mayor que cero"):
        ProyeccionObjetivo(DummyRegressor(), forma=forma).fit(x, pd.Series([5.0, 0.0]))


def test_personal_invalido_o_ausente_se_detiene() -> None:
    """El costo por persona necesita la columna de personal con valores positivos."""
    y = pd.Series([5.0, 6.0])
    modelo = ProyeccionObjetivo(DummyRegressor(), forma="log_costo_persona")
    with pytest.raises(ValueError, match="mayor que cero"):
        modelo.fit(pd.DataFrame({"personal_activo": [1, 0]}), y)
    with pytest.raises(ValueError, match="Falta la columna"):
        modelo.fit(pd.DataFrame({"otra": [1, 2]}), y)


def test_forma_desconocida_se_detiene(datos: tuple[pd.DataFrame, pd.Series]) -> None:
    """Una forma que no está en FORMAS se detiene con mensaje."""
    x, y = datos
    with pytest.raises(ValueError, match="Forma desconocida"):
        ProyeccionObjetivo(DummyRegressor(), forma="raiz").fit(x, y)


def test_compatible_con_scikit_learn(datos: tuple[pd.DataFrame, pd.Series]) -> None:
    """Se puede clonar y cambiar sus parámetros como cualquier modelo de scikit-learn."""
    x, y = datos
    modelo = ProyeccionObjetivo(DecisionTreeRegressor(max_depth=1), forma="log_flujo")
    copia = clone(modelo).set_params(estimador__max_depth=3, forma="flujo")
    assert copia.get_params()["estimador__max_depth"] == 3  # noqa: PLR2004
    assert copia.forma == "flujo"
    assert modelo.estimador.max_depth == 1
    assert set(FORMAS) == {"flujo", "log_flujo", "log_costo_persona"}
    copia.fit(x, y)
