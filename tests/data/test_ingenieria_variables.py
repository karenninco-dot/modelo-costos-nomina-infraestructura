"""Pruebas de la ingeniería de variables con datos ficticios (sin datos reales)."""

import numpy as np
import pandas as pd
import pytest

from data.ingenieria_variables import (
    COLUMNAS_MODELO,
    LLAVE,
    agregar_calendario,
    agregar_etapa_proyecto,
    agregar_flujo_por_persona_tipo,
    agregar_historia,
    agregar_logaritmos,
    agregar_plan,
    agregar_valor_mensual_contrato,
    construir_variables,
    meses_entre,
    ordenar_columnas,
)

TIPOS = ["Administrativo", "Propio", "Proyecto"]
FLUJO_FEBRERO = 100
PERSONAL = 10


def consolidado_ficticio(filas: list[tuple[int, str, str, int, int]]) -> pd.DataFrame:
    """Arma un consolidado con (centro, mes, tipo de centro, flujo, personal)."""
    tabla = pd.DataFrame(
        filas, columns=["centro", "periodo", "tipo_centro", "flujo_caja", "personal_activo"]
    )
    tabla["periodo"] = pd.to_datetime(tabla["periodo"])
    tabla["tipo_centro"] = pd.Categorical(tabla["tipo_centro"], categories=TIPOS)
    proyecto = tabla["tipo_centro"] == "Proyecto"
    tabla["nombre_centro"] = "Centro " + tabla["centro"].astype(str)
    tabla["tipo_infraestructura"] = pd.Categorical(["Vías"] * len(tabla))
    tabla["zona"] = pd.Categorical(["RURAL"] * len(tabla))
    tabla["fecha_inicio"] = pd.Series(pd.Timestamp("2024-03-15"), index=tabla.index).where(proyecto)
    tabla["fecha_terminacion"] = pd.Series(pd.Timestamp("2024-06-30"), index=tabla.index).where(
        proyecto
    )
    tabla["valor_contrato"] = np.where(proyecto, 1_000.0, np.nan)
    tabla["ingreso_planificado"] = np.where(proyecto, 100.0, np.nan)
    tabla["costo_devengado"] = tabla["flujo_caja"]
    return tabla


@pytest.fixture
def consolidado() -> pd.DataFrame:
    """Proyecto 1 con nómina de febrero a agosto de 2024; centro 2 sin nómina en junio."""
    meses = pd.date_range("2024-02-01", "2024-08-01", freq="MS").strftime("%Y-%m-%d")
    filas = [
        (1, mes, "Proyecto", FLUJO_FEBRERO * (numero + 1), PERSONAL)
        for numero, mes in enumerate(meses)
    ]
    filas += [(2, mes, "Administrativo", 50, 5) for mes in meses if mes != "2024-06-01"]
    return consolidado_ficticio(filas)


def fila(tabla: pd.DataFrame, centro: int, mes: str) -> pd.Series:
    """Devuelve la fila de un centro en un mes."""
    elegida = tabla[(tabla["centro"] == centro) & (tabla["periodo"] == mes)]
    assert len(elegida) == 1
    return elegida.iloc[0]


def test_meses_entre_cuenta_meses_calendario() -> None:
    """De enero a marzo hay 2 meses; de marzo a enero, menos 2."""
    enero = pd.Series(pd.to_datetime(["2024-01-31"]))
    marzo = pd.Series(pd.to_datetime(["2024-03-01"]))
    assert meses_entre(enero, marzo).tolist() == [2]
    assert meses_entre(marzo, enero).tolist() == [-2]
    noviembre = pd.Series(pd.to_datetime(["2023-11-01"]))
    assert meses_entre(noviembre, enero).tolist() == [2]


def test_calendario_marca_junio_y_diciembre() -> None:
    """Solo junio y diciembre son meses de prima."""
    tabla = pd.DataFrame({"periodo": pd.date_range("2024-01-01", periods=12, freq="MS")})
    variables = agregar_calendario(tabla)
    assert variables["mes_del_anio"].tolist() == list(range(1, 13))
    assert variables.loc[variables["es_mes_prima"], "mes_del_anio"].tolist() == [6, 12]


def test_etapa_del_proyecto(consolidado: pd.DataFrame) -> None:
    """Contrato de marzo a junio: febrero antes, marzo a mayo primeros, julio después."""
    variables = agregar_etapa_proyecto(consolidado)
    esperado = {
        "2024-02-01": (-1, 4, True, False, False),
        "2024-03-01": (0, 3, False, True, False),
        "2024-05-01": (2, 1, False, True, False),
        "2024-06-01": (3, 0, False, False, False),
        "2024-07-01": (4, -1, False, False, True),
    }
    for mes, valores in esperado.items():
        datos = fila(variables, 1, mes)
        assert (
            datos["meses_desde_inicio_contrato"],
            datos["meses_para_terminar_contrato"],
            datos["antes_del_inicio"],
            datos["primeros_meses_contrato"],
            datos["despues_de_terminacion"],
        ) == valores


def test_etapa_vale_cero_en_centros_sin_contrato(consolidado: pd.DataFrame) -> None:
    """Un centro que no es proyecto queda en 0 y falso."""
    otros = agregar_etapa_proyecto(consolidado).query("centro == 2")
    assert not otros["es_proyecto"].any()
    assert (otros[["meses_desde_inicio_contrato", "meses_para_terminar_contrato"]] == 0).all().all()
    indicadores = ["antes_del_inicio", "primeros_meses_contrato", "despues_de_terminacion"]
    assert not otros[indicadores].any().any()


def test_valor_mensual_del_contrato(consolidado: pd.DataFrame) -> None:
    """1.000 en 107 días (15 de marzo a 30 de junio) son 1.000 / (107 / 30,44) por mes."""
    variables = agregar_valor_mensual_contrato(consolidado)
    assert fila(variables, 1, "2024-04-01")["valor_mensual_contrato"] == pytest.approx(
        1_000 / (107 / 30.44)
    )
    assert fila(variables, 2, "2024-04-01")["valor_mensual_contrato"] == 0


def test_plan_acumula_el_ingreso_planificado(consolidado: pd.DataFrame) -> None:
    """Ingreso de 100 por mes sobre un contrato de 1.000: el tercer mes lleva 30 %."""
    variables = agregar_plan(agregar_etapa_proyecto(consolidado))
    tercer_mes = fila(variables, 1, "2024-04-01")
    assert tercer_mes["ingreso_planificado_mes"] == pytest.approx(100)
    assert tercer_mes["avance_acumulado_planificado"] == pytest.approx(0.3)
    otro = fila(variables, 2, "2024-04-01")
    assert not otro["tiene_ingreso_planificado"]
    assert otro["ingreso_planificado_mes"] == 0
    assert otro["avance_acumulado_planificado"] == 0


def test_historia_usa_el_mismo_centro_tres_meses_antes(consolidado: pd.DataFrame) -> None:
    """En mayo se usa febrero: flujo 100 y 10 personas."""
    mayo = fila(agregar_historia(consolidado), 1, "2024-05-01")
    assert mayo["flujo_hace_3_meses"] == FLUJO_FEBRERO
    assert mayo["tenia_nomina_hace_3_meses"]
    assert mayo["flujo_por_persona_hace_3_meses"] == FLUJO_FEBRERO / PERSONAL


def test_historia_sin_nomina_vale_cero(consolidado: pd.DataFrame) -> None:
    """El centro 2 no tuvo nómina en junio: en septiembre se vería 0, no vacío."""
    agregado = consolidado_ficticio([(2, "2024-09-01", "Administrativo", 50, 5)])
    tabla = pd.concat([consolidado, agregado], ignore_index=True)
    septiembre = fila(agregar_historia(tabla), 2, "2024-09-01")
    assert septiembre["flujo_hace_3_meses"] == 0
    assert not septiembre["tenia_nomina_hace_3_meses"]
    assert septiembre["flujo_por_persona_hace_3_meses"] == 0


def test_historia_con_un_mes_sin_nomina_en_toda_la_empresa() -> None:
    """Si en marzo ningún centro tuvo nómina, en junio se ve 0 de marzo, no vacío."""
    meses = ["2024-01-01", "2024-02-01", "2024-04-01", "2024-05-01", "2024-06-01"]
    tabla = consolidado_ficticio([(1, mes, "Propio", 100, 10) for mes in meses])
    junio = fila(agregar_historia(tabla), 1, "2024-06-01")
    assert junio["flujo_hace_3_meses"] == 0
    assert not junio["tenia_nomina_hace_3_meses"]


def test_historia_vacia_antes_del_primer_mes(consolidado: pd.DataFrame) -> None:
    """Abril necesita enero, que no está en los datos: queda vacío, no en cero."""
    abril = fila(agregar_historia(consolidado), 1, "2024-04-01")
    assert pd.isna(abril["flujo_hace_3_meses"])
    assert pd.isna(abril["tenia_nomina_hace_3_meses"])
    assert pd.isna(abril["flujo_por_persona_hace_3_meses"])
    assert pd.isna(abril["flujo_hace_12_meses"])


def test_flujo_por_persona_del_tipo_hasta_tres_meses_antes(consolidado: pd.DataFrame) -> None:
    """En julio, Proyecto suma febrero a abril: (100 + 200 + 300) / 30 personas = 20."""
    variables = agregar_flujo_por_persona_tipo(consolidado)
    assert fila(variables, 1, "2024-07-01")["flujo_por_persona_tipo_centro"] == pytest.approx(20)
    assert pd.isna(fila(variables, 1, "2024-04-01")["flujo_por_persona_tipo_centro"])


def test_la_historia_no_usa_el_mes_proyectado(consolidado: pd.DataFrame) -> None:
    """Sin fuga de datos: cambiar el flujo de agosto no cambia las variables de agosto."""
    cambiado = consolidado.copy()
    cambiado.loc[cambiado["periodo"] == "2024-08-01", "flujo_caja"] = 999_999
    historia = ["flujo_hace_3_meses", "flujo_por_persona_hace_3_meses"]
    original = agregar_flujo_por_persona_tipo(agregar_historia(consolidado))
    nueva = agregar_flujo_por_persona_tipo(agregar_historia(cambiado))
    columnas = [*historia, "flujo_por_persona_tipo_centro"]
    agosto_original = original[original["periodo"] == "2024-08-01"][columnas]
    agosto_nuevo = nueva[nueva["periodo"] == "2024-08-01"][columnas]
    pd.testing.assert_frame_equal(agosto_original, agosto_nuevo)


def test_logaritmos(consolidado: pd.DataFrame) -> None:
    """El logaritmo en base 10 de 100 es 2 y el de 10 es 1."""
    febrero = fila(agregar_logaritmos(consolidado), 1, "2024-02-01")
    assert febrero["log10_flujo_caja"] == pytest.approx(2)
    assert febrero["log10_personal_activo"] == pytest.approx(1)


def test_construir_variables_ordena_la_salida(consolidado: pd.DataFrame) -> None:
    """Llave, objetivo y candidatas primero, referencia al final, ordenado por centro y mes."""
    variables = construir_variables(consolidado)
    assert list(variables.columns[: len(LLAVE) + len(COLUMNAS_MODELO)]) == LLAVE + COLUMNAS_MODELO
    assert list(variables.columns[len(LLAVE) + len(COLUMNAS_MODELO) :]) == [
        "fecha_inicio",
        "fecha_terminacion",
        "valor_contrato",
        "ingreso_planificado",
        "costo_devengado",
    ]
    assert variables[["centro", "periodo"]].equals(
        variables[["centro", "periodo"]].sort_values(["centro", "periodo"]).reset_index(drop=True)
    )
    assert len(variables) == len(consolidado)


def test_ordenar_columnas_ordena_las_filas(consolidado: pd.DataFrame) -> None:
    """Filas desordenadas quedan por centro y mes."""
    variables = construir_variables(consolidado)
    desordenada = variables.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(ordenar_columnas(desordenada), variables)


def test_construir_variables_no_cambia_el_consolidado(consolidado: pd.DataFrame) -> None:
    """Construir las variables no altera la tabla que recibe."""
    copia = consolidado.copy()
    construir_variables(consolidado)
    pd.testing.assert_frame_equal(consolidado, copia)
