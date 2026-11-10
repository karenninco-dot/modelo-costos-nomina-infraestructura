"""Entrada del modelo: separación por tiempo, filas sin historia y vueltas de validación.

- La prueba son los meses desde PRIMER_MES_PRUEBA y se reserva para la evaluación final.
- Las filas sin el flujo de hace tres meses (enero a marzo de 2023) se excluyen del
  entrenamiento del modelo: la ausencia de historia no equivale a un flujo de caja igual a cero.
- La validación usa orígenes de pronóstico que avanzan, con una ventana de aprendizaje
  creciente: en cada vuelta el modelo aprende con los centro-mes hasta el origen y se valida
  con cada uno de los meses de los horizontes siguientes.
"""

import pandas as pd

PRIMER_MES_PRUEBA = pd.Timestamp("2025-08-01")
PRIMER_ORIGEN = pd.Timestamp("2024-07-01")
ULTIMO_ORIGEN = pd.Timestamp("2025-04-01")
HORIZONTES = [1, 2, 3]


def separar_por_tiempo(
    variables: pd.DataFrame, primer_mes_prueba: pd.Timestamp = PRIMER_MES_PRUEBA
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa el entrenamiento y la prueba por tiempo.

    Args:
        variables: Centro-mes con la columna periodo.
        primer_mes_prueba: Primer mes de la prueba.

    Returns:
        El entrenamiento (meses anteriores) y la prueba (desde el primer mes de la prueba).
    """
    entrenamiento = variables[variables["periodo"] < primer_mes_prueba].reset_index(drop=True)
    prueba = variables[variables["periodo"] >= primer_mes_prueba].reset_index(drop=True)
    return entrenamiento, prueba


def excluir_sin_historia(entrenamiento: pd.DataFrame) -> pd.DataFrame:
    """Deja solo los centro-mes que tienen el flujo de caja de hace tres meses.

    Args:
        entrenamiento: Centro-mes con la columna flujo_hace_3_meses.

    Returns:
        Los centro-mes con historia, con un índice nuevo.
    """
    return entrenamiento[entrenamiento["flujo_hace_3_meses"].notna()].reset_index(drop=True)


def crear_vueltas_validacion(
    entrenamiento_modelo: pd.DataFrame,
    primer_origen: pd.Timestamp = PRIMER_ORIGEN,
    ultimo_origen: pd.Timestamp = ULTIMO_ORIGEN,
    horizontes: list[int] = HORIZONTES,
) -> pd.DataFrame:
    """Define las vueltas de la validación con orígenes de pronóstico que avanzan.

    Args:
        entrenamiento_modelo: Centro-mes con centro y periodo.
        primer_origen: Último mes conocido en la primera vuelta.
        ultimo_origen: Último mes conocido en la última vuelta.
        horizontes: Meses después del origen que se validan.

    Returns:
        Una fila por vuelta y horizonte con el origen, el mes validado, las filas validadas y
        los centros validados que no tienen meses en el aprendizaje de su vuelta.
    """
    validacion = []
    origenes = pd.date_range(primer_origen, ultimo_origen, freq="MS")
    for vuelta, origen in enumerate(origenes, start=1):
        aprende = entrenamiento_modelo["periodo"] <= origen
        centros_aprende = set(entrenamiento_modelo.loc[aprende, "centro"])
        for horizonte in horizontes:
            mes = origen + pd.DateOffset(months=horizonte)
            valida = entrenamiento_modelo["periodo"] == mes
            validacion.append(
                {
                    "vuelta": vuelta,
                    "origen": origen,
                    "horizonte": horizonte,
                    "mes_validado": mes,
                    "filas": int(valida.sum()),
                    "centros_sin_historia_en_aprendizaje": len(
                        set(entrenamiento_modelo.loc[valida, "centro"]) - centros_aprende
                    ),
                }
            )
    return pd.DataFrame(validacion)
