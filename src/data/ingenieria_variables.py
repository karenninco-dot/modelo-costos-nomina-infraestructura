"""Ingeniería de variables del flujo de caja de la nómina por centro de costo y mes.

Construye, a partir del consolidado de `data/03_primary`, la información que se conoce antes
de cada mes y que puede ayudar a proyectar su flujo de caja:

- Calendario: mes del año e indicador de los meses de prima de servicios (junio y diciembre).
- Etapa del proyecto: meses desde el inicio y meses para la terminación del contrato, con sus
  indicadores de etapa. Valen 0 o falso en los centros que no son proyectos.
- Contrato: valor del contrato dividido por su duración en meses.
- Plan de control de costos: ingreso planificado del mes y avance acumulado planificado.
- Historia de la nómina: flujo de caja del mismo centro tres y doce meses antes, y flujo por
  persona con un desfase de tres meses, igual al horizonte máximo de proyección. Un mes sin
  nómina vale 0 y un mes anterior al primero de los datos queda vacío (sin historial).
- Escala: logaritmo en base 10 del flujo de caja y del personal activo.
"""

import numpy as np
import pandas as pd

MESES_PRIMA = [6, 12]
MESES_INICIALES = 3
DIAS_POR_MES = 30.44
DESFASE = 3
MESES_POR_ANIO = 12

LLAVE = ["centro", "nombre_centro", "periodo"]
COLUMNAS_MODELO = [
    "flujo_caja",
    "log10_flujo_caja",
    "mes_del_anio",
    "es_mes_prima",
    "tipo_centro",
    "tipo_infraestructura",
    "zona",
    "personal_activo",
    "log10_personal_activo",
    "es_proyecto",
    "meses_desde_inicio_contrato",
    "meses_para_terminar_contrato",
    "antes_del_inicio",
    "primeros_meses_contrato",
    "despues_de_terminacion",
    "valor_mensual_contrato",
    "tiene_ingreso_planificado",
    "ingreso_planificado_mes",
    "avance_acumulado_planificado",
    "flujo_hace_3_meses",
    "flujo_hace_12_meses",
    "tenia_nomina_hace_3_meses",
    "flujo_por_persona_hace_3_meses",
    "flujo_por_persona_tipo_centro",
]


def meses_entre(desde: pd.Series, hasta: pd.Series) -> pd.Series:
    """Cuenta los meses calendario entre dos fechas.

    Args:
        desde: Fecha inicial.
        hasta: Fecha final.

    Returns:
        Cantidad de meses; negativa si `hasta` es anterior a `desde`.
    """
    return (hasta.dt.year - desde.dt.year) * 12 + (hasta.dt.month - desde.dt.month)


def agregar_calendario(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega el mes del año y el indicador de los meses de prima.

    Args:
        tabla: Centro-mes con la columna periodo.

    Returns:
        Copia de la tabla con mes_del_anio y es_mes_prima.
    """
    variables = tabla.copy()
    variables["mes_del_anio"] = variables["periodo"].dt.month.astype("int8")
    variables["es_mes_prima"] = variables["mes_del_anio"].isin(MESES_PRIMA)
    return variables


def agregar_etapa_proyecto(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega la etapa del contrato de los proyectos.

    Args:
        tabla: Centro-mes con tipo_centro, periodo, fecha_inicio y fecha_terminacion.

    Returns:
        Copia de la tabla con es_proyecto, los meses desde el inicio y para la terminación del
        contrato (0 si no es un proyecto) y los indicadores de etapa (falso si no es un proyecto).
    """
    variables = tabla.copy()
    variables["es_proyecto"] = variables["tipo_centro"] == "Proyecto"
    variables["meses_desde_inicio_contrato"] = (
        meses_entre(variables["fecha_inicio"], variables["periodo"]).fillna(0).astype("int16")
    )
    variables["meses_para_terminar_contrato"] = (
        meses_entre(variables["periodo"], variables["fecha_terminacion"]).fillna(0).astype("int16")
    )
    proyecto = variables["es_proyecto"]
    desde_inicio = variables["meses_desde_inicio_contrato"]
    variables["antes_del_inicio"] = proyecto & (desde_inicio < 0)
    variables["primeros_meses_contrato"] = proyecto & desde_inicio.between(0, MESES_INICIALES - 1)
    variables["despues_de_terminacion"] = proyecto & (variables["meses_para_terminar_contrato"] < 0)
    return variables


def agregar_valor_mensual_contrato(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega el valor del contrato dividido por su duración en meses.

    Args:
        tabla: Centro-mes con valor_contrato, fecha_inicio y fecha_terminacion.

    Returns:
        Copia de la tabla con valor_mensual_contrato (0 si el centro no tiene contrato).
    """
    variables = tabla.copy()
    duracion_dias = (variables["fecha_terminacion"] - variables["fecha_inicio"]).dt.days
    duracion_meses = duracion_dias / DIAS_POR_MES
    variables["valor_mensual_contrato"] = (variables["valor_contrato"] / duracion_meses).fillna(0)
    return variables


def agregar_plan(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega el ingreso planificado del mes y el avance acumulado planificado.

    Args:
        tabla: Centro-mes con ingreso_planificado, valor_contrato y es_proyecto.

    Returns:
        Copia de la tabla ordenada por centro y mes, con tiene_ingreso_planificado,
        ingreso_planificado_mes (0 si no aplica) y avance_acumulado_planificado (0 si no es un
        proyecto), que suma el ingreso planificado desde el primer mes de los datos.
    """
    variables = tabla.sort_values(["centro", "periodo"]).reset_index(drop=True)
    variables["tiene_ingreso_planificado"] = variables["ingreso_planificado"].notna()
    variables["ingreso_planificado_mes"] = variables["ingreso_planificado"].fillna(0)
    ingreso_acumulado = variables.groupby("centro")["ingreso_planificado_mes"].cumsum()
    variables["avance_acumulado_planificado"] = (
        ingreso_acumulado / variables["valor_contrato"]
    ).where(variables["es_proyecto"], 0)
    return variables


def tabla_mensual(tabla: pd.DataFrame, columna: str) -> pd.DataFrame:
    """Organiza una columna con un mes por fila y un centro por columna.

    Args:
        tabla: Centro-mes con centro, periodo y la columna.
        columna: Columna que se organiza.

    Returns:
        Tabla con todos los meses entre el primero y el último de los datos; 0 en los meses en
        que el centro no tuvo nómina.
    """
    meses = pd.date_range(tabla["periodo"].min(), tabla["periodo"].max(), freq="MS")
    return tabla.pivot_table(
        index="periodo", columns="centro", values=columna, aggfunc="sum", fill_value=0
    ).reindex(meses, fill_value=0)


def desplazar(tabla: pd.DataFrame, meses_desfase: int, nombre: str) -> pd.Series:
    """Pasa el valor de cada mes al mes que está `meses_desfase` meses después.

    Args:
        tabla: Tabla con un mes por fila y un centro por columna.
        meses_desfase: Meses que se desplaza.
        nombre: Nombre de la serie resultante.

    Returns:
        Serie con índice (periodo, centro); vacía en los meses sin datos anteriores.
    """
    return tabla.shift(meses_desfase).stack(future_stack=True).rename(nombre)


def agregar_historia(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega la historia de la nómina del propio centro con desfase de tres y doce meses.

    Args:
        tabla: Centro-mes con centro, periodo, flujo_caja y personal_activo.

    Returns:
        Copia de la tabla con flujo_hace_3_meses, flujo_hace_12_meses,
        tenia_nomina_hace_3_meses y flujo_por_persona_hace_3_meses.
    """
    flujo_mes_centro = tabla_mensual(tabla, "flujo_caja")
    personal_mes_centro = tabla_mensual(tabla, "personal_activo")
    historia = pd.concat(
        [
            desplazar(flujo_mes_centro, DESFASE, "flujo_hace_3_meses"),
            desplazar(flujo_mes_centro, MESES_POR_ANIO, "flujo_hace_12_meses"),
            desplazar(personal_mes_centro, DESFASE, "personal_hace_3_meses"),
        ],
        axis=1,
    )
    historia.index.names = ["periodo", "centro"]
    variables = tabla.merge(
        historia.reset_index(), on=["centro", "periodo"], how="left", validate="one_to_one"
    )
    sin_historial = variables["flujo_hace_3_meses"].isna()
    tenia_nomina = variables["personal_hace_3_meses"] > 0
    variables["tenia_nomina_hace_3_meses"] = tenia_nomina.astype("boolean")
    variables.loc[sin_historial, "tenia_nomina_hace_3_meses"] = pd.NA
    variables["flujo_por_persona_hace_3_meses"] = (
        variables["flujo_hace_3_meses"] / variables["personal_hace_3_meses"]
    ).where(tenia_nomina, 0)
    variables.loc[sin_historial, "flujo_por_persona_hace_3_meses"] = np.nan
    return variables.drop(columns="personal_hace_3_meses")


def agregar_flujo_por_persona_tipo(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega el flujo por persona del tipo de centro en los 12 meses que terminan 3 meses antes.

    Args:
        tabla: Centro-mes con centro, periodo, tipo_centro, flujo_caja y personal_activo.

    Returns:
        Copia de la tabla con flujo_por_persona_tipo_centro; usa los meses disponibles desde el
        primer mes de los datos y queda vacía si el mes de hace tres meses es anterior a él.
    """
    tipo_por_centro = tabla.groupby("centro")["tipo_centro"].first()
    flujo_tipo_mes = tabla_mensual(tabla, "flujo_caja").T.groupby(tipo_por_centro, observed=True)
    personal_tipo_mes = tabla_mensual(tabla, "personal_activo").T.groupby(
        tipo_por_centro, observed=True
    )
    flujo_por_persona_tipo = (
        flujo_tipo_mes.sum().T.rolling(MESES_POR_ANIO, min_periods=1).sum()
        / personal_tipo_mes.sum().T.rolling(MESES_POR_ANIO, min_periods=1).sum()
    ).shift(DESFASE)
    flujo_por_persona_tipo = flujo_por_persona_tipo.stack(future_stack=True).rename(
        "flujo_por_persona_tipo_centro"
    )
    flujo_por_persona_tipo.index.names = ["periodo", "tipo_centro"]
    return tabla.merge(
        flujo_por_persona_tipo.reset_index(),
        on=["periodo", "tipo_centro"],
        how="left",
        validate="many_to_one",
    )


def agregar_logaritmos(tabla: pd.DataFrame) -> pd.DataFrame:
    """Agrega el logaritmo en base 10 del flujo de caja y del personal activo.

    Args:
        tabla: Centro-mes con flujo_caja y personal_activo mayores que cero.

    Returns:
        Copia de la tabla con log10_flujo_caja y log10_personal_activo.
    """
    variables = tabla.copy()
    variables["log10_flujo_caja"] = np.log10(variables["flujo_caja"])
    variables["log10_personal_activo"] = np.log10(variables["personal_activo"])
    return variables


def ordenar_columnas(tabla: pd.DataFrame) -> pd.DataFrame:
    """Ordena las columnas y las filas de la tabla de salida.

    Args:
        tabla: Centro-mes con la llave y las columnas de COLUMNAS_MODELO.

    Returns:
        Tabla con la llave, la variable objetivo, las predictoras candidatas y después las
        demás columnas como referencia, ordenada por centro y mes.
    """
    modelo = set(LLAVE) | set(COLUMNAS_MODELO)
    referencia = [columna for columna in tabla.columns if columna not in modelo]
    return (
        tabla[LLAVE + COLUMNAS_MODELO + referencia]
        .sort_values(["centro", "periodo"])
        .reset_index(drop=True)
    )


def construir_variables(consolidado: pd.DataFrame) -> pd.DataFrame:
    """Construye todas las variables a partir del consolidado por centro de costo y mes.

    Args:
        consolidado: Tabla centro-mes de `data/03_primary`.

    Returns:
        Tabla de `data/04_feature` con la llave, las variables y las columnas de referencia.
    """
    variables = agregar_calendario(consolidado)
    variables = agregar_etapa_proyecto(variables)
    variables = agregar_valor_mensual_contrato(variables)
    variables = agregar_plan(variables)
    variables = agregar_historia(variables)
    variables = agregar_flujo_por_persona_tipo(variables)
    variables = agregar_logaritmos(variables)
    return ordenar_columnas(variables)
