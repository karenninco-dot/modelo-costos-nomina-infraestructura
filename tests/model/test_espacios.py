"""Pruebas de los espacios de búsqueda y de la construcción de los modelos (datos ficticios)."""

import itertools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import ParameterGrid

from model import espacios as es
from model.busqueda import decodificar, limites
from model.formas_objetivo import FORMAS, ProyeccionObjetivo

MAXIMO_REJILLA = 600


def combinaciones_opciones(modelo: str) -> list[dict[str, Any]]:
    """Todas las combinaciones de opciones de un modelo."""
    opciones = es.ESPACIOS[modelo].opciones
    return [
        dict(zip(opciones, valores, strict=True))
        for valores in itertools.product(*opciones.values())
    ]


@pytest.fixture
def datos() -> tuple[pd.DataFrame, pd.Series, es.Entrada]:
    """Cuarenta centro-mes con personal, una variable numérica, una categoría y un indicador."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame(
        {
            "personal_activo": rng.integers(1, 100, 40),
            "valor": rng.uniform(0, 10, 40),
            "tipo_centro": pd.Categorical(rng.choice(["A", "B"], 40), categories=["A", "B", "C"]),
            "es_mes_prima": rng.choice([True, False], 40),
        }
    )
    y = x["personal_activo"] * rng.uniform(3, 6, 40)
    entrada = es.Entrada(list(x.columns), {"tipo_centro": ["A", "B", "C"]}, ["es_mes_prima"])
    return x, y, entrada


@pytest.mark.parametrize("modelo", list(es.ESPACIOS))
def test_cada_modelo_se_construye_y_proyecta(
    modelo: str, datos: tuple[pd.DataFrame, pd.Series, es.Entrada]
) -> None:
    """Con cada combinación de opciones y los extremos de los números, el modelo se ajusta."""
    x, y, entrada = datos
    minimo, maximo = limites(es.ESPACIOS[modelo].numeros)
    for opciones in combinaciones_opciones(modelo) or [{}]:
        for extremo in (minimo, maximo):
            numeros = decodificar(es.ESPACIOS[modelo].numeros, extremo)
            hiperparametros = es.ESPACIOS[modelo].normalizar({**opciones, **numeros})
            for forma in FORMAS:
                modelo_completo = es.crear_modelo(modelo, hiperparametros, entrada, forma)
                assert isinstance(modelo_completo, ProyeccionObjetivo)
                proyeccion = modelo_completo.fit(x, y).predict(x)
                assert np.isfinite(proyeccion).all()
                if forma != "flujo":
                    assert (proyeccion > 0).all()


@pytest.mark.parametrize("modelo", list(es.ESPACIOS))
def test_rejilla_dentro_del_rango_y_tamano(modelo: str) -> None:
    """Los valores de la rejilla están dentro del rango numérico y no pasan de 600 combinaciones."""
    rangos = {nombre: (mn, mx, escala) for nombre, mn, mx, escala in es.ESPACIOS[modelo].numeros}
    for opciones in combinaciones_opciones(modelo) or [{}]:
        rejilla = es.ESPACIOS[modelo].rejilla(opciones)
        assert len(ParameterGrid(rejilla)) <= MAXIMO_REJILLA
        for parte in rejilla:
            for nombre, valores in parte.items():
                mn, mx, escala = rangos[nombre]
                transformados = np.log10(valores) if escala == "log10" else np.array(valores)
                assert (transformados >= mn - 1e-9).all()
                assert (transformados <= mx + 1e-9).all()


def test_normalizar_quita_lo_que_no_aplica() -> None:
    """Gamma no aplica al kernel lineal y la segunda capa no aplica a una red de una capa."""
    svm = es.ESPACIOS["svm"].normalizar(
        {"kernel": "linear", "C": 1.0, "gamma": 0.1, "epsilon": 0.01}
    )
    assert "gamma" not in svm
    rbf = es.ESPACIOS["svm"].normalizar({"kernel": "rbf", "C": 1.0, "gamma": 0.1, "epsilon": 0.01})
    assert rbf["gamma"] == pytest.approx(0.1)
    red = es.ESPACIOS["red_neuronal"].normalizar({"capas": 1, "neuronas_1": 10, "neuronas_2": 50})
    assert "neuronas_2" not in red
    dos = es.ESPACIOS["red_neuronal"].normalizar({"capas": 2, "neuronas_1": 10, "neuronas_2": 50})
    assert dos["neuronas_2"] == 50  # noqa: PLR2004
    assert es.ESPACIOS["knn"].normalizar({"vecinos": 3}) == {"vecinos": 3}


def test_hiperparametros_llegan_al_regresor() -> None:
    """Los hiperparámetros escogidos son los que quedan en el regresor construido."""
    red = es.ESPACIOS["red_neuronal"].crear(
        {
            "activacion": "tanh",
            "optimizador": "lbfgs",
            "capas": 2,
            "neuronas_1": 30,
            "neuronas_2": 7,
            "alpha": 0.5,
        }
    )
    assert red.hidden_layer_sizes == (30, 7)
    assert (red.activation, red.solver, red.alpha) == ("tanh", "lbfgs", 0.5)
    svm = es.ESPACIOS["svm"].crear({"kernel": "linear", "C": 10.0, "epsilon": 0.001})
    assert (svm.kernel, svm.C, svm.epsilon, svm.gamma) == ("linear", 10.0, 0.001, "scale")
    assert svm.max_iter == -1
    poly = es.ESPACIOS["svm"].crear({"kernel": "poly", "C": 1.0, "gamma": 0.1, "epsilon": 0.01})
    assert poly.max_iter == es.TOPE_ITERACIONES_SVM
    boosting = es.ESPACIOS["boosting"].crear(
        {"perdida": "huber", "arboles": 300, "tasa": 0.05, "profundidad": 4, "fraccion_filas": 0.8}
    )
    assert (boosting.loss, boosting.n_estimators, boosting.subsample) == ("huber", 300, 0.8)
    bagging = es.ESPACIOS["bagging"].crear(
        {"arboles": 60, "fraccion_filas": 0.6, "fraccion_variables": 0.7, "minimo_hoja": 4}
    )
    assert bagging.estimator.min_samples_leaf == 4  # noqa: PLR2004
    assert (bagging.n_estimators, bagging.max_samples, bagging.max_features) == (60, 0.6, 0.7)


def test_red_de_dos_capas_en_la_rejilla_sin_repetidos() -> None:
    """La rejilla de la red no repite redes de una capa con distinto número en la segunda capa."""
    combinaciones = [
        es.ESPACIOS["red_neuronal"].normalizar(dict(c))
        for c in ParameterGrid(es.ESPACIOS["red_neuronal"].rejilla({}))
    ]
    claves = {tuple(sorted(c.items())) for c in combinaciones}
    assert len(claves) == len(combinaciones)
