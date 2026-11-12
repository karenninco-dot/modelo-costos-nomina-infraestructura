"""Espacios de búsqueda de hiperparámetros de los modelos y construcción de cada modelo.

Cada modelo tiene:
- opciones: hiperparámetros sin orden (por ejemplo, el kernel o la activación), que se escogen
  en la primera etapa junto con el conjunto de variables y la forma de proyectar;
- números: hiperparámetros numéricos (nombre, mínimo, máximo, escala) para el algoritmo
  genético y PSO, en la segunda etapa;
- rejilla: una o varias rejillas de valores numéricos (como las acepta ParameterGrid), que
  pueden depender de las opciones;
- normalizar: quita los hiperparámetros que no aplican (por ejemplo, gamma con kernel lineal),
  para que dos combinaciones que dan el mismo modelo se evalúen una sola vez.

Los rangos se definieron con el análisis de los datos (pocas filas por vuelta, centros de
escalas muy distintas y flujo de caja escalado de 0 a 1), tomando como punto de partida los de
Cao y Sing (2024) y Habib et al. (2025).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from model.busqueda import Espacio
from model.formas_objetivo import ProyeccionObjetivo
from model.preprocesamiento import crear_preprocesador

SEMILLA = 42
MAX_ITERACIONES_RED = 2000
TOPE_ITERACIONES_SVM = 1_000_000
UNA_CAPA = 1
Hiperparametros = dict[str, Any]


@dataclass(frozen=True)
class EspacioModelo:
    """Espacio de búsqueda de un modelo."""

    opciones: dict[str, list[Any]]
    numeros: Espacio
    rejilla: Callable[[Hiperparametros], list[dict[str, list[Any]]]]
    crear: Callable[[Hiperparametros], Any]
    normalizar: Callable[[Hiperparametros], Hiperparametros]


def _sin_cambios(hiperparametros: Hiperparametros) -> Hiperparametros:
    """Normalizador de los modelos en los que todos los hiperparámetros aplican siempre."""
    return dict(hiperparametros)


def _normalizar_red(hiperparametros: Hiperparametros) -> Hiperparametros:
    """Con una capa oculta no aplica el número de neuronas de la segunda capa."""
    if hiperparametros.get("capas") == UNA_CAPA:
        return {k: v for k, v in hiperparametros.items() if k != "neuronas_2"}
    return dict(hiperparametros)


def _crear_red(h: Hiperparametros) -> MLPRegressor:
    capas = (h["neuronas_1"],) if h["capas"] == UNA_CAPA else (h["neuronas_1"], h["neuronas_2"])
    return MLPRegressor(
        hidden_layer_sizes=capas,
        activation=h["activacion"],
        solver=h["optimizador"],
        alpha=h["alpha"],
        max_iter=MAX_ITERACIONES_RED,
        random_state=SEMILLA,
    )


ALPHAS_RED = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


def _rejilla_red(_: Hiperparametros) -> list[dict[str, list[Any]]]:
    """Dos rejillas (una y dos capas) para no repetir modelos."""
    return [
        {"capas": [1], "neuronas_1": [5, 10, 25, 50, 75, 100], "alpha": ALPHAS_RED},
        {
            "capas": [2],
            "neuronas_1": [10, 25, 50, 100],
            "neuronas_2": [5, 10, 25, 50],
            "alpha": ALPHAS_RED,
        },
    ]


def _normalizar_svm(hiperparametros: Hiperparametros) -> Hiperparametros:
    """Con kernel lineal no aplica gamma."""
    if hiperparametros.get("kernel") == "linear":
        return {k: v for k, v in hiperparametros.items() if k != "gamma"}
    return dict(hiperparametros)


def _crear_svm(h: Hiperparametros) -> SVR:
    """SVM con tope de iteraciones solo en los kernels rbf y poly.

    Con algunos valores extremos (por ejemplo, kernel poly con C y gamma altos) el algoritmo
    no converge y no termina; el tope lo detiene y esa combinación queda con un error alto. Las
    combinaciones que convergen dan el mismo resultado con o sin tope. El kernel lineal siempre
    converge, así que no lleva tope.
    """
    gamma = h.get("gamma", "scale")
    tope = -1 if h["kernel"] == "linear" else TOPE_ITERACIONES_SVM
    return SVR(kernel=h["kernel"], C=h["C"], gamma=gamma, epsilon=h["epsilon"], max_iter=tope)


def _rejilla_svm(opciones: Hiperparametros) -> list[dict[str, list[Any]]]:
    rejilla: dict[str, list[Any]] = {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0],
        "epsilon": [0.0001, 0.001, 0.01, 0.1],
    }
    if opciones.get("kernel") != "linear":
        rejilla["gamma"] = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]
    return [rejilla]


def _crear_knn(h: Hiperparametros) -> KNeighborsRegressor:
    """KNN; el máximo de vecinos (30) es menor que las filas de aprendizaje de cualquier vuelta (90)."""
    return KNeighborsRegressor(n_neighbors=h["vecinos"], weights=h["peso"], p=h["distancia_p"])


def _crear_arbol(h: Hiperparametros) -> DecisionTreeRegressor:
    return DecisionTreeRegressor(
        max_depth=h["profundidad"], min_samples_leaf=h["minimo_hoja"], random_state=SEMILLA
    )


def _crear_bagging(h: Hiperparametros) -> BaggingRegressor:
    return BaggingRegressor(
        estimator=DecisionTreeRegressor(min_samples_leaf=h["minimo_hoja"], random_state=SEMILLA),
        n_estimators=h["arboles"],
        max_samples=h["fraccion_filas"],
        max_features=h["fraccion_variables"],
        random_state=SEMILLA,
    )


def _crear_boosting(h: Hiperparametros) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        loss=h["perdida"],
        n_estimators=h["arboles"],
        learning_rate=h["tasa"],
        max_depth=h["profundidad"],
        subsample=h["fraccion_filas"],
        random_state=SEMILLA,
    )


ESPACIOS: dict[str, EspacioModelo] = {
    "red_neuronal": EspacioModelo(
        opciones={"activacion": ["relu", "tanh"], "optimizador": ["lbfgs", "adam"]},
        numeros=[
            ("capas", 1, 2, "entero"),
            ("neuronas_1", 5, 100, "entero"),
            ("neuronas_2", 5, 100, "entero"),
            ("alpha", -5, 2, "log10"),
        ],
        rejilla=_rejilla_red,
        crear=_crear_red,
        normalizar=_normalizar_red,
    ),
    "svm": EspacioModelo(
        opciones={"kernel": ["rbf", "poly", "linear"]},
        numeros=[("C", -2, 3, "log10"), ("gamma", -4, 1, "log10"), ("epsilon", -4, -1, "log10")],
        rejilla=_rejilla_svm,
        crear=_crear_svm,
        normalizar=_normalizar_svm,
    ),
    "knn": EspacioModelo(
        opciones={"peso": ["uniform", "distance"], "distancia_p": [1, 2]},
        numeros=[("vecinos", 1, 30, "entero")],
        rejilla=lambda _: [{"vecinos": list(range(1, 31))}],
        crear=_crear_knn,
        normalizar=_sin_cambios,
    ),
    "arbol": EspacioModelo(
        opciones={},
        numeros=[("profundidad", 2, 12, "entero"), ("minimo_hoja", 1, 30, "entero")],
        rejilla=lambda _: [
            {
                "profundidad": list(range(2, 13)),
                "minimo_hoja": [1, 2, 3, 5, 7, 10, 15, 20, 25, 30],
            }
        ],
        crear=_crear_arbol,
        normalizar=_sin_cambios,
    ),
    "bagging": EspacioModelo(
        opciones={},
        numeros=[
            ("arboles", 50, 500, "entero"),
            ("fraccion_filas", 0.5, 1.0, "real"),
            ("fraccion_variables", 0.5, 1.0, "real"),
            ("minimo_hoja", 1, 30, "entero"),
        ],
        rejilla=lambda _: [
            {
                "arboles": [50, 100, 200, 300, 500],
                "fraccion_filas": [0.5, 0.625, 0.75, 0.875, 1.0],
                "fraccion_variables": [0.5, 0.75, 1.0],
                "minimo_hoja": [1, 3, 5, 10, 20, 30],
            }
        ],
        crear=_crear_bagging,
        normalizar=_sin_cambios,
    ),
    "boosting": EspacioModelo(
        opciones={"perdida": ["squared_error", "huber"]},
        numeros=[
            ("arboles", 50, 2000, "entero"),
            ("tasa", math.log10(0.005), math.log10(0.3), "log10"),
            ("profundidad", 2, 6, "entero"),
            ("fraccion_filas", 0.5, 1.0, "real"),
        ],
        rejilla=lambda _: [
            {
                "arboles": [50, 100, 200, 500, 1000, 2000],
                "tasa": [0.005, 0.01, 0.03, 0.1, 0.3],
                "profundidad": [2, 3, 4, 5, 6],
                "fraccion_filas": [0.5, 0.75, 1.0],
            }
        ],
        crear=_crear_boosting,
        normalizar=_sin_cambios,
    ),
}


@dataclass(frozen=True)
class Entrada:
    """Variables de entrada de un conjunto y lo que necesita su preprocesamiento."""

    variables: list[str]
    categorias: dict[str, list[str]]
    indicadores: list[str]


def crear_modelo(
    modelo: str, hiperparametros: Hiperparametros, entrada: Entrada, forma: str
) -> ProyeccionObjetivo:
    """Modelo completo sin ajustar: forma de proyectar, preprocesamiento y regresor.

    El objetivo transformado se escala de 0 a 1 con los meses de aprendizaje y la proyección se
    devuelve en pesos.

    Args:
        modelo: Nombre del modelo en ESPACIOS.
        hiperparametros: Opciones y números del regresor.
        entrada: Conjunto de variables, categorías completas de la ficha e indicadores.
        forma: Forma de proyectar (ver `model.formas_objetivo.FORMAS`).

    Returns:
        Modelo listo para ajustar con las variables del conjunto y el flujo de caja en pesos.
    """
    regresor = ESPACIOS[modelo].crear(hiperparametros)
    preprocesador = crear_preprocesador(entrada.variables, entrada.categorias, entrada.indicadores)
    pipeline = Pipeline(
        [
            ("preprocesamiento", preprocesador),
            ("modelo", TransformedTargetRegressor(regressor=regresor, transformer=MinMaxScaler())),
        ]
    )
    return ProyeccionObjetivo(pipeline, forma=forma)
