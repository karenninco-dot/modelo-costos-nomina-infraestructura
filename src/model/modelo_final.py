"""Modelo final: crearlo desde sus hiperparámetros, ajustarlo con todo lo conocido y guardarlo.

El modelo seleccionado queda descrito por su nombre en `model.espacios.ESPACIOS` y sus
hiperparámetros, que incluyen el conjunto de variables y la forma de proyectar. El modelo final
se ajusta con todos los centro-mes conocidos y se guarda en un archivo .joblib (forma de
proyectar, preprocesamiento y regresor juntos) con un archivo .json que lo describe: variables,
categorías de la ficha, periodo y filas de ajuste, huella de los datos y versiones de las
librerías. Para cargarlo, la carpeta src debe estar en la ruta de Python.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from model.busqueda import huella_datos
from model.espacios import ESPACIOS, Entrada, crear_modelo
from model.formas_objetivo import ProyeccionObjetivo

OPCIONES_COMUNES = ("conjunto", "forma")
CARGA = "Agregar src a la ruta de Python antes de joblib.load"


def creador_modelo(
    modelo: str, hiperparametros: dict[str, Any], entrada: dict[str, Any]
) -> tuple[list[str], Callable[[], ProyeccionObjetivo]]:
    """Variables del modelo y función que lo crea sin ajustar.

    Args:
        modelo: Nombre del modelo en ESPACIOS.
        hiperparametros: Hiperparámetros del regresor con el conjunto y la forma de proyectar.
        entrada: Conjuntos de variables, categorías completas de la ficha e indicadores, como
            los devuelve `pipelines.training_pipeline.busqueda_anidada.cargar_entrada`.

    Returns:
        Las variables del conjunto y una función sin argumentos que devuelve el modelo nuevo.

    Raises:
        ValueError: Si el modelo no existe o faltan el conjunto o la forma de proyectar.
    """
    if modelo not in ESPACIOS:
        raise ValueError(f"Modelo desconocido: {modelo}; opciones: {list(ESPACIOS)}")
    faltan = [opcion for opcion in OPCIONES_COMUNES if opcion not in hiperparametros]
    if faltan:
        raise ValueError(f"Faltan hiperparámetros: {faltan}")
    variables = entrada["conjuntos"][hiperparametros["conjunto"]]
    regresor = {k: v for k, v in hiperparametros.items() if k not in OPCIONES_COMUNES}
    modelo_entrada = Entrada(variables, entrada["categorias"], entrada["indicadores"])

    def crear() -> ProyeccionObjetivo:
        return crear_modelo(modelo, regresor, modelo_entrada, hiperparametros["forma"])

    return variables, crear


def ajustar_modelo_final(
    modelo: str, hiperparametros: dict[str, Any], datos: pd.DataFrame, entrada: dict[str, Any]
) -> tuple[ProyeccionObjetivo, dict[str, Any]]:
    """Ajusta el modelo con todos los centro-mes recibidos y arma su descripción.

    Args:
        modelo: Nombre del modelo en ESPACIOS.
        hiperparametros: Hiperparámetros del regresor con el conjunto y la forma de proyectar.
        datos: Centro-mes conocidos con periodo, flujo_caja y las variables del conjunto.
        entrada: Conjuntos de variables, categorías completas de la ficha e indicadores (ver
            `creador_modelo`).

    Returns:
        El modelo ajustado y su descripción (para el archivo .json).
    """
    variables, crear = creador_modelo(modelo, hiperparametros, entrada)
    ajustado = crear().fit(datos[variables], datos["flujo_caja"])
    regresor = ajustado.estimador_.named_steps["modelo"].regressor_
    descripcion = {
        "modelo": (
            f"{type(regresor).__name__} dentro de ProyeccionObjetivo "
            "(src/model/espacios.py: crear_modelo)"
        ),
        "hiperparametros": hiperparametros,
        "variables": variables,
        "categorias": entrada["categorias"],
        "periodo_ajuste": [
            f"{datos['periodo'].min():%Y-%m}",
            f"{datos['periodo'].max():%Y-%m}",
        ],
        "filas_ajuste": len(datos),
        "huella_datos": huella_datos(datos[variables], datos["flujo_caja"], []),
        "versiones": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "carga": CARGA,
    }
    return ajustado, descripcion


def guardar_modelo(
    modelo: ProyeccionObjetivo, descripcion: dict[str, Any], carpeta: Path, nombre: str
) -> tuple[Path, Path]:
    """Guarda el modelo (.joblib) y su descripción (.json) con el mismo nombre.

    Returns:
        Las rutas del archivo del modelo y de la descripción.
    """
    carpeta.mkdir(parents=True, exist_ok=True)
    archivo_modelo = carpeta / f"{nombre}.joblib"
    archivo_descripcion = carpeta / f"{nombre}.json"
    joblib.dump(modelo, archivo_modelo)
    archivo_descripcion.write_text(
        json.dumps(descripcion, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return archivo_modelo, archivo_descripcion


def cargar_modelo(carpeta: Path, nombre: str) -> tuple[ProyeccionObjetivo, dict[str, Any]]:
    """Carga el modelo (.joblib) y su descripción (.json) guardados con `guardar_modelo`.

    Raises:
        TypeError: Si el archivo no contiene un modelo de este proyecto.
    """
    modelo = joblib.load(carpeta / f"{nombre}.joblib")
    if not isinstance(modelo, ProyeccionObjetivo):
        raise TypeError(f"{nombre}.joblib no contiene un modelo ProyeccionObjetivo")
    descripcion: dict[str, Any] = json.loads(
        (carpeta / f"{nombre}.json").read_text(encoding="utf-8")
    )
    return modelo, descripcion
