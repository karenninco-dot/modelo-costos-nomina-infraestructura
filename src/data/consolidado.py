"""Construcción del consolidado de la nómina por centro de costo y mes.

A partir de la nómina de `data/02_intermediate`, ya con el concepto identificado, construye:

- El detalle por centro, mes y concepto, con el nombre, la categoría de costo y las marcas del
  diccionario de conceptos, y el flujo de caja y el costo devengado de cada concepto.
- El consolidado por centro y mes: flujo de caja, costo devengado, flujo de caja por categoría
  de costo, personal activo, ingresos y retiros, integrado con la ficha del centro y, cuando
  existe, con su plan mensual de control de costos.

Reglas:

- Flujo de caja: débito de los conceptos con es_flujo_caja = SI. Costo devengado: débito de los
  conceptos con es_costo_mano_obra = SI.
- Personal activo: contratos con al menos un pago de flujo de caja (débito mayor que cero en un
  concepto de flujo de caja) en el centro y el mes, incluidas las personas que se retiran.
- Ingreso de un contrato a un centro: mes con pagos de flujo de caja en el centro sin pagos en
  el mes anterior. Retiro: mes con pagos sin pagos en el mes siguiente. Así, un traslado de ida y
  vuelta entre centros se cuenta como retiro e ingreso en los dos centros. Los conteos describen
  cada centro: incluyen los traslados y no miden la rotación de la empresa. Los ingresos del
  primer mes de los datos y los retiros del último quedan vacíos, porque los datos no permiten
  saber si lo son.
- La integración conserva todas las combinaciones centro-mes de la nómina; el plan queda vacío
  donde no existe.
"""

import pandas as pd

MARCA_SI = "SI"
COLUMNAS_DICCIONARIO = [
    "id_concepto",
    "nombre_concepto",
    "categoria_costo_macro",
    "es_flujo_caja",
    "es_costo_mano_obra",
]
COLUMNAS_CATEGORIA = {
    "1. Salario y conceptos salariales base": "flujo_cat_01_salario_base",
    "2. Auxilios legales (transporte/conectividad)": "flujo_cat_02_auxilios_legales",
    "3. Horas extra y recargos": "flujo_cat_03_horas_extra_recargos",
    "4. Descansos y permisos remunerados": "flujo_cat_04_descansos_permisos",
    "6. Prestaciones sociales legales": "flujo_cat_06_prestaciones_sociales",
    "7. Incapacidades y licencias": "flujo_cat_07_incapacidades_licencias",
    "8b. Seguridad social y parafiscales - aporte empleador": (
        "flujo_cat_08b_seguridad_social_empleador"
    ),
    "10a. Auxilios y bonificaciones extralegales salariales": (
        "flujo_cat_10a_extralegales_salariales"
    ),
    "10b. Auxilios y bonificaciones extralegales no salariales": (
        "flujo_cat_10b_extralegales_no_salariales"
    ),
}
COLUMNAS_PLAN = [
    "ingreso_planificado",
    "ejecucion_mensual_real",
    "pct_avance_economico_mes",
    "pct_avance_economico_acum",
]
COLUMNAS_CONSOLIDADO = [
    "centro",
    "nombre_centro",
    "periodo",
    "tipo_centro",
    "tipo_infraestructura",
    "subcategoria_infraestructura",
    "zona",
    "departamento",
    "municipio",
    "cliente",
    "fecha_inicio",
    "fecha_terminacion",
    "valor_contrato",
    "flujo_caja",
    "costo_devengado",
    "personal_activo",
    "ingresos",
    "retiros",
    *COLUMNAS_CATEGORIA.values(),
    *COLUMNAS_PLAN,
]
COLUMNAS_DETALLE = [
    "centro",
    "periodo",
    "id_concepto",
    "nombre_concepto",
    "categoria_costo_macro",
    "debito",
    "flujo_caja",
    "costo_devengado",
]
LLAVE_CENTRO_MES = ["centro", "periodo"]


def agregar_conceptos(detalle: pd.DataFrame, diccionario: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada concepto su nombre, su categoría de costo y sus marcas del diccionario.

    Args:
        detalle: Débito por centro, mes y concepto (salida de consolidar_por_mes).
        diccionario: Diccionario de conceptos.

    Returns:
        El detalle con las columnas de COLUMNAS_DICCIONARIO.
    """
    return detalle.merge(
        diccionario[COLUMNAS_DICCIONARIO], on="id_concepto", how="left", validate="many_to_one"
    )


def calcular_flujo_y_devengado(detalle: pd.DataFrame) -> pd.DataFrame:
    """Separa el débito de cada concepto en flujo de caja y costo devengado.

    Args:
        detalle: Detalle por concepto con es_flujo_caja y es_costo_mano_obra.

    Returns:
        Copia del detalle con flujo_caja y costo_devengado (0 si el concepto no tiene la marca).
    """
    datos = detalle.copy()
    datos["flujo_caja"] = datos["debito"].where(datos["es_flujo_caja"] == MARCA_SI, 0)
    datos["costo_devengado"] = datos["debito"].where(datos["es_costo_mano_obra"] == MARCA_SI, 0)
    return datos


def sumar_por_centro_mes(detalle: pd.DataFrame) -> pd.DataFrame:
    """Suma el flujo de caja y el costo devengado de cada centro y mes.

    Args:
        detalle: Detalle por concepto con flujo_caja y costo_devengado.

    Returns:
        Una fila por centro y mes, con su nombre en la nómina.
    """
    return detalle.groupby(["centro", "descripcion_centro", "periodo"], as_index=False)[
        ["flujo_caja", "costo_devengado"]
    ].sum()


def agregar_flujo_por_categoria(centro_mes: pd.DataFrame, detalle: pd.DataFrame) -> pd.DataFrame:
    """Agrega una columna con el flujo de caja de cada categoría de costo.

    Args:
        centro_mes: Tabla por centro y mes.
        detalle: Detalle por concepto con categoria_costo_macro y flujo_caja.

    Returns:
        La tabla con las columnas de COLUMNAS_CATEGORIA (0 si no hubo pagos de la categoría).

    Raises:
        ValueError: Si una categoría con flujo de caja no tiene nombre de columna.
    """
    con_flujo = detalle[detalle["flujo_caja"] > 0]
    sin_columna = set(con_flujo["categoria_costo_macro"]) - set(COLUMNAS_CATEGORIA)
    if sin_columna:
        raise ValueError(f"Categorías con flujo de caja sin columna: {sorted(sin_columna)}")
    flujo_categoria = (
        con_flujo.pivot_table(
            index=LLAVE_CENTRO_MES,
            columns="categoria_costo_macro",
            values="flujo_caja",
            aggfunc="sum",
            fill_value=0,
        )
        .rename(columns=COLUMNAS_CATEGORIA)
        .reindex(columns=list(COLUMNAS_CATEGORIA.values()), fill_value=0)
        .reset_index()
    )
    flujo_categoria.columns.name = None
    return centro_mes.merge(flujo_categoria, on=LLAVE_CENTRO_MES, how="left", validate="one_to_one")


def marcar_movimientos(nomina: pd.DataFrame, diccionario: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada movimiento de nómina su mes y la marca de flujo de caja de su concepto.

    Args:
        nomina: Movimientos de nómina con ano, mes e id_concepto.
        diccionario: Diccionario de conceptos.

    Returns:
        Los movimientos con nombre_concepto, es_flujo_caja y periodo (primer día del mes).
    """
    movimientos = nomina.merge(
        diccionario[["id_concepto", "nombre_concepto", "es_flujo_caja"]],
        on="id_concepto",
        how="left",
        validate="many_to_one",
    )
    movimientos["periodo"] = pd.to_datetime(
        movimientos[["ano", "mes"]].rename(columns={"ano": "year", "mes": "month"}).assign(day=1)
    )
    return movimientos


def es_pago_flujo(movimientos: pd.DataFrame) -> pd.Series:
    """Indica los movimientos que son pagos de flujo de caja.

    Args:
        movimientos: Movimientos con es_flujo_caja y debito.

    Returns:
        Verdadero si el concepto es de flujo de caja y el débito es mayor que cero.
    """
    return (movimientos["es_flujo_caja"] == MARCA_SI) & (movimientos["debito"] > 0)


def listar_contratos_con_pago(movimientos: pd.DataFrame) -> pd.DataFrame:
    """Lista los contratos con al menos un pago de flujo de caja en cada centro y mes.

    Args:
        movimientos: Movimientos marcados (salida de marcar_movimientos).

    Returns:
        Una fila por centro, mes y contrato.
    """
    pagos = es_pago_flujo(movimientos)
    return movimientos.loc[pagos, ["centro", "periodo", "contrato"]].drop_duplicates()


def marcar_ingresos_retiros(contratos: pd.DataFrame) -> pd.DataFrame:
    """Marca los meses en que cada contrato ingresa a un centro o se retira de él.

    Args:
        contratos: Contratos con pago por centro y mes (salida de listar_contratos_con_pago).

    Returns:
        Los contratos con mes_de_ingreso (sin pagos en el centro el mes anterior) y
        mes_de_retiro (sin pagos en el centro el mes siguiente); ambos falsos en el primer y el
        último mes de los datos, respectivamente.
    """
    claves = ["centro", "contrato", "periodo"]
    datos = contratos[claves].copy()
    un_mes = pd.DateOffset(months=1)
    tenia_anterior = datos.assign(periodo=datos["periodo"] + un_mes, tenia_anterior=True)
    tiene_siguiente = datos.assign(periodo=datos["periodo"] - un_mes, tiene_siguiente=True)
    datos = datos.merge(tenia_anterior, on=claves, how="left", validate="one_to_one").merge(
        tiene_siguiente, on=claves, how="left", validate="one_to_one"
    )
    datos["mes_de_ingreso"] = datos["tenia_anterior"].isna() & (
        datos["periodo"] > datos["periodo"].min()
    )
    datos["mes_de_retiro"] = datos["tiene_siguiente"].isna() & (
        datos["periodo"] < datos["periodo"].max()
    )
    return datos.drop(columns=["tenia_anterior", "tiene_siguiente"])


def contar_ingresos_retiros(contratos: pd.DataFrame) -> pd.DataFrame:
    """Cuenta los contratos que ingresan y los que se retiran de cada centro en cada mes.

    Args:
        contratos: Contratos con pago por centro y mes (salida de listar_contratos_con_pago).

    Returns:
        Una fila por centro y mes con ingresos y retiros; vacíos los ingresos del primer mes
        de los datos y los retiros del último.
    """
    datos = marcar_ingresos_retiros(contratos)
    rotacion = (
        datos.groupby(LLAVE_CENTRO_MES)
        .agg(ingresos=("mes_de_ingreso", "sum"), retiros=("mes_de_retiro", "sum"))
        .astype("Int64")
        .reset_index()
    )
    rotacion.loc[rotacion["periodo"] == datos["periodo"].min(), "ingresos"] = pd.NA
    rotacion.loc[rotacion["periodo"] == datos["periodo"].max(), "retiros"] = pd.NA
    return rotacion


def agregar_personal_y_rotacion(centro_mes: pd.DataFrame, contratos: pd.DataFrame) -> pd.DataFrame:
    """Agrega el personal activo, los ingresos y los retiros de cada centro y mes.

    Args:
        centro_mes: Tabla por centro y mes.
        contratos: Contratos con pago por centro y mes (salida de listar_contratos_con_pago).

    Returns:
        La tabla con personal_activo, ingresos y retiros.
    """
    personal = contratos.groupby(LLAVE_CENTRO_MES).size().rename("personal_activo").reset_index()
    datos = centro_mes.merge(
        personal, on=LLAVE_CENTRO_MES, how="left", validate="one_to_one"
    ).merge(
        contar_ingresos_retiros(contratos),
        on=LLAVE_CENTRO_MES,
        how="left",
        validate="one_to_one",
    )
    datos["personal_activo"] = datos["personal_activo"].astype("int64")
    return datos


def agregar_ficha(centro_mes: pd.DataFrame, ficha: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada centro y mes las características de su centro.

    Args:
        centro_mes: Tabla por centro y mes con descripcion_centro.
        ficha: Ficha de los centros de costo.

    Returns:
        La tabla con las columnas de la ficha y el nombre del centro de la ficha; el periodo
        queda con la resolución de fecha de las tablas de control de costos.

    Raises:
        ValueError: Si algún centro de la nómina no está en la ficha.
    """
    sin_ficha = set(centro_mes["centro"]) - set(ficha["centro"])
    if sin_ficha:
        raise ValueError(f"Centros de la nómina sin ficha: {sorted(sin_ficha)}")
    datos = centro_mes.assign(periodo=centro_mes["periodo"].astype("datetime64[us]"))
    datos = datos.merge(ficha, on="centro", how="left", validate="many_to_one")
    return datos.drop(columns="descripcion_centro")


def agregar_plan_mensual(centro_mes: pd.DataFrame, plan: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada centro y mes su plan mensual de control de costos, si lo tiene.

    Args:
        centro_mes: Tabla por centro y mes.
        plan: Plan mensual de control de costos.

    Returns:
        La tabla con las columnas del plan, vacías donde el centro no tiene plan ese mes.
    """
    return centro_mes.merge(plan, on=LLAVE_CENTRO_MES, how="left", validate="one_to_one")


def ordenar_consolidado(consolidado: pd.DataFrame) -> pd.DataFrame:
    """Ordena las columnas y las filas del consolidado.

    Args:
        consolidado: Tabla integrada por centro y mes.

    Returns:
        Las columnas de COLUMNAS_CONSOLIDADO, ordenadas por centro y mes.
    """
    return consolidado[COLUMNAS_CONSOLIDADO].sort_values(LLAVE_CENTRO_MES).reset_index(drop=True)


def tabla_por_concepto(detalle: pd.DataFrame) -> pd.DataFrame:
    """Arma la tabla por centro, mes y concepto que se guarda en `data/03_primary`.

    Args:
        detalle: Detalle por concepto (salida de calcular_flujo_y_devengado).

    Returns:
        Las columnas de COLUMNAS_DETALLE, ordenadas por centro, mes y concepto.
    """
    datos = detalle.assign(periodo=detalle["periodo"].astype("datetime64[us]"))
    return (
        datos[COLUMNAS_DETALLE]
        .sort_values(["centro", "periodo", "id_concepto"])
        .reset_index(drop=True)
    )


def construir_consolidado(
    detalle: pd.DataFrame,
    nomina: pd.DataFrame,
    ficha: pd.DataFrame,
    plan: pd.DataFrame,
    diccionario: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construye el consolidado por centro y mes y la tabla por concepto.

    Args:
        detalle: Débito por centro, mes y concepto (salida de consolidar_por_mes).
        nomina: Movimientos de nómina con el concepto identificado.
        ficha: Ficha de los centros de costo.
        plan: Plan mensual de control de costos.
        diccionario: Diccionario de conceptos.

    Returns:
        El consolidado por centro y mes y la tabla por centro, mes y concepto.
    """
    detalle = calcular_flujo_y_devengado(agregar_conceptos(detalle, diccionario))
    centro_mes = sumar_por_centro_mes(detalle)
    centro_mes = agregar_flujo_por_categoria(centro_mes, detalle)
    contratos = listar_contratos_con_pago(marcar_movimientos(nomina, diccionario))
    centro_mes = agregar_personal_y_rotacion(centro_mes, contratos)
    centro_mes = agregar_ficha(centro_mes, ficha)
    consolidado = agregar_plan_mensual(centro_mes, plan)
    return ordenar_consolidado(consolidado), tabla_por_concepto(detalle)
