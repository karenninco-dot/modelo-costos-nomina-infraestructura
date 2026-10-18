"""Consolidación de los extractos de nómina del ERP.

Convierte los extractos quincenales del ERP (data/01_raw/nomina) en una tabla con
el costo débito por centro de costo, mes y concepto, aplicando las reglas de
negocio del proyecto:

- Se descartan las filas sin concepto (encabezados o filas vacías) y las filas
  sin centro de costo asignado (centro = 0).
- El concepto se identifica por su código numérico; cuando el ERP lo trae en 0,
  se identifica por su nombre, primero en el diccionario de conceptos y, si no
  está, en la tabla de alias.
- Solo se suma la columna débito. La columna crédito es la contrapartida
  contable del mismo movimiento y sumarla duplicaría el costo.
- Las dos quincenas de cada mes se suman al agrupar por año y mes.
- Se descartan las combinaciones centro-mes-concepto con débito total 0: son
  conceptos que en ese mes solo tuvieron movimiento crédito y no representan costo.
"""

from pathlib import Path

import pandas as pd

COLUMNAS_ERP = [
    "ano",
    "mes",
    "concepto",
    "desc_concepto",
    "debito",
    "centro",
    "descripcion_centro",
]

COLUMNAS_SALIDA = [
    "centro",
    "descripcion_centro",
    "periodo",
    "id_concepto",
    "debito",
]


def leer_extractos(carpeta: Path) -> pd.DataFrame:
    """Lee todos los extractos de nómina (.xlsx) de la carpeta y sus subcarpetas.

    Args:
        carpeta: Carpeta con los extractos del ERP, organizados por año.

    Returns:
        Un solo DataFrame con las columnas de COLUMNAS_ERP de todos los extractos.

    Raises:
        FileNotFoundError: Si la carpeta no tiene extractos.
    """
    archivos = sorted(carpeta.glob("**/*.xlsx"))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron extractos .xlsx en {carpeta}")
    partes = [pd.read_excel(archivo, sheet_name=0, usecols=COLUMNAS_ERP) for archivo in archivos]
    return pd.concat(partes, ignore_index=True)


def limpiar_extractos(extractos: pd.DataFrame) -> pd.DataFrame:
    """Descarta las filas sin concepto y las filas sin centro de costo asignado.

    Args:
        extractos: Filas leídas de los extractos del ERP.

    Returns:
        Solo las filas con nombre de concepto y con centro de costo distinto de 0.
    """
    con_concepto = extractos["desc_concepto"].notna()
    con_centro = extractos["centro"] != 0
    limpio = extractos.loc[con_concepto & con_centro].copy()
    limpio["desc_concepto"] = limpio["desc_concepto"].astype(str).str.strip()
    return limpio


def identificar_concepto(
    extractos: pd.DataFrame, diccionario: pd.DataFrame, alias: pd.DataFrame
) -> pd.DataFrame:
    """Agrega la columna id_concepto a cada fila del ERP.

    Si el campo concepto del ERP es distinto de 0, ese es el código. Si viene en 0,
    se busca el nombre (desc_concepto) en el diccionario y, si no está, en la tabla
    de alias.

    Args:
        extractos: Filas limpias del ERP.
        diccionario: Diccionario de conceptos (id_concepto, nombre_concepto).
        alias: Tabla de alias (nombre_erp, id_concepto).

    Returns:
        Las mismas filas con la columna id_concepto.

    Raises:
        ValueError: Si hay códigos que no existen en el diccionario o nombres que
            no están ni en el diccionario ni en la tabla de alias.
    """
    nombre_a_id = dict(zip(alias["nombre_erp"], alias["id_concepto"], strict=True))
    nombre_a_id.update(
        dict(zip(diccionario["nombre_concepto"], diccionario["id_concepto"], strict=True))
    )

    resultado = extractos.copy()
    por_nombre = resultado["desc_concepto"].map(nombre_a_id)
    codigo_erp = resultado["concepto"].astype("float64")
    resultado["id_concepto"] = codigo_erp.where(codigo_erp != 0, por_nombre)

    sin_reconocer = resultado.loc[resultado["id_concepto"].isna(), "desc_concepto"].unique()
    if len(sin_reconocer) > 0:
        raise ValueError(
            "Conceptos del ERP sin reconocer (agregarlos al diccionario o a la tabla "
            f"de alias): {sorted(sin_reconocer)}"
        )

    resultado["id_concepto"] = resultado["id_concepto"].astype("int64")
    codigos_validos = set(diccionario["id_concepto"])
    codigos_desconocidos = set(resultado["id_concepto"]) - codigos_validos
    if codigos_desconocidos:
        raise ValueError(
            f"Códigos de concepto que no existen en el diccionario: {sorted(codigos_desconocidos)}"
        )
    return resultado


def consolidar_por_mes(extractos: pd.DataFrame) -> pd.DataFrame:
    """Suma el débito por centro, mes y concepto.

    Al agrupar por año y mes, las dos quincenas de cada mes quedan sumadas. Las
    combinaciones con débito total 0 se descartan porque no representan costo.

    Args:
        extractos: Filas del ERP con la columna id_concepto.

    Returns:
        Una fila por centro, periodo y concepto, con las columnas de COLUMNAS_SALIDA.
        periodo es una fecha con el primer día del mes.
    """
    datos = extractos.copy()
    datos["periodo"] = pd.to_datetime(
        {"year": datos["ano"], "month": datos["mes"], "day": 1}
    ).astype("datetime64[ns]")
    consolidado = datos.groupby(
        ["centro", "descripcion_centro", "periodo", "id_concepto"], as_index=False
    )["debito"].sum()
    consolidado = consolidado.loc[consolidado["debito"] != 0]
    return consolidado[COLUMNAS_SALIDA].sort_values(["centro", "periodo", "id_concepto"])


def consolidar_nomina(
    carpeta_extractos: Path, ruta_diccionario: Path, ruta_alias: Path
) -> pd.DataFrame:
    """Ejecuta la consolidación completa: leer, limpiar, identificar y sumar por mes.

    Args:
        carpeta_extractos: Carpeta con los extractos del ERP (data/01_raw/nomina).
        ruta_diccionario: Ruta del diccionario de conceptos (.csv).
        ruta_alias: Ruta de la tabla de alias (.csv).

    Returns:
        Costo débito por centro, periodo y concepto.
    """
    diccionario = pd.read_csv(ruta_diccionario)
    alias = pd.read_csv(ruta_alias)
    extractos = leer_extractos(carpeta_extractos)
    limpios = limpiar_extractos(extractos)
    identificados = identificar_concepto(limpios, diccionario, alias)
    return consolidar_por_mes(identificados).reset_index(drop=True)
