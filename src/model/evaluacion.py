"""Evaluación de un modelo en las vueltas de validación con orígenes que avanzan.

Los horizontes de una misma vuelta aprenden con los mismos meses (hasta el origen), así que el
modelo se ajusta una sola vez por vuelta y proyecta todos los meses validados de esa vuelta.
Con una semilla fija, el resultado es idéntico al de ajustar un modelo por cada vuelta-horizonte,
en menos tiempo. Las vueltas se evalúan en paralelo.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from model.metricas import metricas_proyeccion

Metrica = Callable[[pd.Series, pd.Series], float]
Candidato = tuple[list[str], Callable[[], Any]]


def _evaluar_vuelta(
    crear_modelo: Callable[[], Any],
    datos: pd.DataFrame,
    variables: list[str],
    vuelta: pd.DataFrame,
    metrica: Metrica,
) -> dict[int, float]:
    """Ajusta con el aprendizaje de una vuelta y mide el error de cada mes validado."""
    aprende = datos[datos["periodo"] <= vuelta["origen"].iloc[0]]
    modelo = crear_modelo().fit(aprende[variables], aprende["flujo_caja"])
    errores = {}
    for indice, fila in vuelta.iterrows():
        valida = datos[datos["periodo"] == fila["mes_validado"]]
        proyectado = pd.Series(modelo.predict(valida[variables]), index=valida.index)
        errores[int(indice)] = float(metrica(valida["flujo_caja"], proyectado))
    return errores


def errores_por_vuelta(
    crear_modelo: Callable[[], Any],
    datos: pd.DataFrame,
    variables: list[str],
    origenes: pd.DataFrame,
    metrica: Metrica,
) -> np.ndarray:
    """Error de cada vuelta-horizonte, con un ajuste por vuelta (vueltas en paralelo).

    Args:
        crear_modelo: Función sin argumentos que devuelve un modelo nuevo sin ajustar.
        datos: Centro-mes con periodo, flujo_caja y las variables.
        variables: Variables de entrada del modelo.
        origenes: Una fila por vuelta y horizonte con vuelta, origen y mes_validado.
        metrica: Error de un mes, con argumentos (real, proyectado).

    Returns:
        El error de cada fila de `origenes`, en el mismo orden.

    Raises:
        ValueError: Si un mes validado no es posterior al origen de su vuelta.
    """
    origenes = origenes.reset_index(drop=True)
    if (origenes["mes_validado"] <= origenes["origen"]).any():
        raise ValueError("Cada mes validado debe ser posterior al origen de su vuelta")
    partes = Parallel(n_jobs=-1)(
        delayed(_evaluar_vuelta)(crear_modelo, datos, variables, vuelta, metrica)
        for _, vuelta in origenes.groupby("vuelta", sort=True)
    )
    errores = np.full(len(origenes), np.nan)
    for parte in partes:
        for indice, error in parte.items():
            errores[indice] = error
    return errores


def _proyectar_vuelta(
    crear_modelo: Callable[[], Any],
    datos: pd.DataFrame,
    variables: list[str],
    vuelta: pd.DataFrame,
) -> pd.DataFrame:
    """Ajusta con el aprendizaje de una vuelta y proyecta cada centro-mes validado."""
    aprende = datos[datos["periodo"] <= vuelta["origen"].iloc[0]]
    modelo = crear_modelo().fit(aprende[variables], aprende["flujo_caja"])
    partes = []
    for fila in vuelta.itertuples():
        valida = datos[datos["periodo"] == fila.mes_validado]
        partes.append(
            valida[["centro", "periodo", "flujo_caja"]].assign(
                vuelta=fila.vuelta,
                horizonte=fila.horizonte,
                proyectado=modelo.predict(valida[variables]),
            )
        )
    return pd.concat(partes, ignore_index=True)


def proyectar_por_vuelta(
    crear_modelo: Callable[[], Any],
    datos: pd.DataFrame,
    variables: list[str],
    origenes: pd.DataFrame,
) -> pd.DataFrame:
    """Proyección de cada centro-mes validado, con un ajuste por vuelta (vueltas en paralelo).

    Args:
        crear_modelo: Función sin argumentos que devuelve un modelo nuevo sin ajustar.
        datos: Centro-mes con centro, periodo, flujo_caja y las variables.
        variables: Variables de entrada del modelo.
        origenes: Una fila por vuelta y horizonte con vuelta, origen, horizonte y mes_validado.

    Returns:
        Una fila por centro-mes validado con centro, periodo, flujo_caja, vuelta, horizonte y
        proyectado, ordenada por vuelta y horizonte.

    Raises:
        ValueError: Si un mes validado no es posterior al origen de su vuelta.
    """
    if (origenes["mes_validado"] <= origenes["origen"]).any():
        raise ValueError("Cada mes validado debe ser posterior al origen de su vuelta")
    partes = Parallel(n_jobs=-1)(
        delayed(_proyectar_vuelta)(crear_modelo, datos, variables, vuelta)
        for _, vuelta in origenes.groupby("vuelta", sort=True)
    )
    return pd.concat(partes, ignore_index=True).sort_values(
        ["vuelta", "horizonte", "centro"], ignore_index=True
    )


def proyectar_candidatos(
    candidatos: dict[str, Candidato], datos: pd.DataFrame, vueltas: pd.DataFrame
) -> pd.DataFrame:
    """Proyección de varios candidatos en las mismas vueltas, con un ajuste por vuelta.

    Sirve para comparar en los mismos centro-mes el modelo seleccionado y las reglas del
    modelo base, en la validación, en la prueba o en meses nuevos.

    Args:
        candidatos: Nombre de cada candidato con sus variables de entrada y la función sin
            argumentos que devuelve el modelo nuevo sin ajustar.
        datos: Centro-mes con centro, periodo, flujo_caja y las variables de los candidatos.
        vueltas: Una fila por vuelta y horizonte con vuelta, origen, horizonte y mes_validado.

    Returns:
        Las proyecciones de `proyectar_por_vuelta` con la columna candidato, en el orden de los
        candidatos recibidos.
    """
    partes = [
        proyectar_por_vuelta(crear, datos, variables, vueltas).assign(candidato=nombre)
        for nombre, (variables, crear) in candidatos.items()
    ]
    return pd.concat(partes, ignore_index=True)


def metricas_por_vuelta(proyecciones: pd.DataFrame) -> pd.DataFrame:
    """Métricas de cada candidato en cada vuelta y horizonte.

    Args:
        proyecciones: Resultado de `proyectar_candidatos`.

    Returns:
        Una fila por candidato, vuelta y horizonte con el mes proyectado y las métricas de
        `model.metricas.metricas_proyeccion`, ordenada por candidato, vuelta y horizonte.
    """
    filas = [
        {
            "candidato": candidato,
            "vuelta": vuelta,
            "horizonte": horizonte,
            "mes_validado": grupo["periodo"].iloc[0],
            **metricas_proyeccion(grupo["flujo_caja"], grupo["proyectado"]),
        }
        for (candidato, vuelta, horizonte), grupo in proyecciones.groupby(
            ["candidato", "vuelta", "horizonte"], sort=False
        )
    ]
    return pd.DataFrame(filas).sort_values(["candidato", "vuelta", "horizonte"], ignore_index=True)
