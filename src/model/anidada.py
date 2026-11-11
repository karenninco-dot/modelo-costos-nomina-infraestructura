"""Validación anidada con orígenes que avanzan.

Para cada vuelta externa (un origen de la validación), la búsqueda de hiperparámetros usa solo
vueltas internas cuyo último mes validado es a lo sumo el origen externo; después, la mejor
combinación se evalúa en la vuelta externa, que la búsqueda no vio. Así el error medido incluye
el efecto de haber buscado (Cawley y Talbot, 2010).
"""

import pandas as pd

from data.entrada_modelo import HORIZONTES, crear_vueltas_validacion

VUELTAS_INTERNAS = 6


def vueltas_internas(
    entrenamiento_modelo: pd.DataFrame,
    origen_externo: pd.Timestamp,
    cantidad: int = VUELTAS_INTERNAS,
    horizontes: list[int] = HORIZONTES,
) -> pd.DataFrame:
    """Vueltas internas de una vuelta externa: solo validan meses hasta el origen externo.

    El último origen interno es el origen externo menos el horizonte más largo, para que su
    último mes validado sea el origen externo; los anteriores retroceden de a un mes.

    Args:
        entrenamiento_modelo: Centro-mes con centro y periodo.
        origen_externo: Origen de la vuelta externa (último mes que la búsqueda puede ver).
        cantidad: Número de vueltas internas.
        horizontes: Meses después de cada origen interno que se validan.

    Returns:
        Las vueltas internas con el mismo formato de `crear_vueltas_validacion`.

    Raises:
        ValueError: Si la primera vuelta interna no tiene meses de aprendizaje.
    """
    ultimo = origen_externo - pd.DateOffset(months=max(horizontes))
    primero = ultimo - pd.DateOffset(months=cantidad - 1)
    conocido = entrenamiento_modelo[entrenamiento_modelo["periodo"] <= origen_externo]
    if not (conocido["periodo"] <= primero).any():
        raise ValueError(
            f"La primera vuelta interna ({primero:%Y-%m}) no tiene meses de aprendizaje"
        )
    return crear_vueltas_validacion(conocido, primero, ultimo, horizontes)
