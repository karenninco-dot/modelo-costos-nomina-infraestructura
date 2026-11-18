"""Stacking de los modelos ajustados: combinación lineal con pesos no negativos.

El combinador aprende con las proyecciones de los modelos en vueltas que respetan el orden del
tiempo (cada modelo aprende hasta el origen de la vuelta y proyecta los meses siguientes), no con
sus ajustes sobre los mismos datos. Los pesos se calculan con mínimos cuadrados con la
restricción de que sean mayores o iguales a cero, sin intercepto y sin obligar a que sumen uno,
como en las regresiones apiladas de Breiman (1996).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from model.espacios import Entrada, crear_modelo
from model.evaluacion import proyectar_por_vuelta
from model.metricas import MILLON

LLAVE = ["centro", "periodo", "vuelta", "horizonte"]
ORDEN_TECNICAS = ["rejilla", "genetico", "pso"]


@dataclass(frozen=True)
class ModeloBase:
    """Modelo ajustado que entra al stacking (la técnica escogida en su ronda)."""

    modelo: str
    tecnica: str
    hiperparametros: dict[str, Any]
    error_interno: float


def escoger_tecnicas(resumen: dict[str, Any]) -> list[ModeloBase]:
    """En cada modelo, la técnica con menor error interno de la ronda.

    Si dos técnicas empatan, se escoge la primera en el orden rejilla, genético, PSO, para que la
    elección no dependa del orden del archivo.

    Args:
        resumen: Contenido de `resumen.json` de una ronda de la búsqueda anidada.

    Returns:
        Un modelo base por modelo, en el orden del resumen.
    """
    escogidos = []
    for modelo, datos in resumen["modelos"].items():
        tecnicas = datos["tecnicas"]
        tecnica = min(
            ORDEN_TECNICAS,
            key=lambda t: (tecnicas[t]["error_interno"], ORDEN_TECNICAS.index(t)),
        )
        escogidos.append(
            ModeloBase(
                modelo=modelo,
                tecnica=tecnica,
                hiperparametros=tecnicas[tecnica]["hiperparametros"],
                error_interno=float(tecnicas[tecnica]["error_interno"]),
            )
        )
    return escogidos


def ajustar_pesos(proyecciones: pd.DataFrame, real: pd.Series) -> pd.Series:
    """Pesos no negativos que mejor combinan las proyecciones (mínimos cuadrados, sin intercepto).

    Args:
        proyecciones: Una columna por modelo con su proyección de cada centro-mes, en pesos.
        real: Flujo de caja real de los mismos centro-mes, en pesos.

    Returns:
        El peso de cada modelo, con el nombre de su columna.

    Raises:
        ValueError: Si hay valores vacíos o infinitos, o si las filas no coinciden.
    """
    if len(proyecciones) != len(real) or len(real) == 0:
        raise ValueError("Las proyecciones y el flujo real deben tener las mismas filas")
    matriz = proyecciones.to_numpy(dtype=float) / MILLON
    objetivo = real.to_numpy(dtype=float) / MILLON
    if not (np.isfinite(matriz).all() and np.isfinite(objetivo).all()):
        raise ValueError("Las proyecciones y el flujo real no pueden tener vacíos ni infinitos")
    pesos, _ = nnls(matriz, objetivo)
    return pd.Series(pesos, index=proyecciones.columns, name="peso")


def combinar(proyecciones: pd.DataFrame, pesos: pd.Series) -> pd.Series:
    """Proyección del stacking: suma de las proyecciones de los modelos por sus pesos.

    Args:
        proyecciones: Una columna por modelo con su proyección de cada centro-mes.
        pesos: Peso de cada modelo (las mismas columnas).

    Returns:
        La proyección combinada de cada fila.
    """
    return proyecciones[pesos.index].to_numpy(dtype=float) @ pesos.to_numpy(dtype=float)


def proyectar_modelo(
    base: ModeloBase,
    datos: pd.DataFrame,
    origenes: pd.DataFrame,
    entrada: dict[str, Any],
) -> pd.DataFrame:
    """Proyecta las vueltas con un modelo base, aprendiendo en cada una hasta su origen.

    Args:
        base: Modelo base con sus hiperparámetros (incluyen conjunto y forma).
        datos: Centro-mes con centro, periodo, flujo_caja y las variables.
        origenes: Vueltas con vuelta, origen, horizonte y mes_validado.
        entrada: Conjuntos de variables, categorías completas de la ficha e indicadores (como
            los entrega `cargar_entrada` del programa de la búsqueda anidada).

    Returns:
        Una fila por centro-mes validado con centro, periodo, flujo_caja, vuelta, horizonte y
        proyectado.
    """
    hiperparametros = base.hiperparametros
    variables = entrada["conjuntos"][hiperparametros["conjunto"]]
    regresor = {k: v for k, v in hiperparametros.items() if k not in ("conjunto", "forma")}
    modelo_entrada = Entrada(variables, entrada["categorias"], entrada["indicadores"])
    resultado: pd.DataFrame = proyectar_por_vuelta(
        lambda: crear_modelo(base.modelo, regresor, modelo_entrada, hiperparametros["forma"]),
        datos,
        variables,
        origenes,
    )
    return resultado
