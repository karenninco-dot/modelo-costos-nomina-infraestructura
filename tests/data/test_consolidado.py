"""Pruebas de la construcción del consolidado con datos ficticios (sin datos reales)."""

import pandas as pd
import pytest

from data.consolidado import (
    COLUMNAS_CATEGORIA,
    COLUMNAS_CONSOLIDADO,
    COLUMNAS_DETALLE,
    agregar_conceptos,
    agregar_ficha,
    agregar_flujo_por_categoria,
    calcular_flujo_y_devengado,
    construir_consolidado,
    contar_ingresos_retiros,
    listar_contratos_con_pago,
    marcar_ingresos_retiros,
    marcar_movimientos,
    ordenar_consolidado,
    sumar_por_centro_mes,
    tabla_por_concepto,
)
from data.consolidar_nomina import consolidar_por_mes

SALARIO, APORTE, PROVISION, DESCUENTO = 1, 900, 800, 500
PROYECTO, OFICINA = 10, 20
MESES = 4


@pytest.fixture
def diccionario() -> pd.DataFrame:
    """Salario y aporte salen de caja; la provisión es costo sin salida; el descuento, ninguno."""
    return pd.DataFrame(
        {
            "id_concepto": [SALARIO, APORTE, PROVISION, DESCUENTO],
            "nombre_concepto": ["SUELDO", "APORTE PENSION", "PROVISION PRIMA", "PRESTAMO"],
            "categoria_costo_macro": [
                "1. Salario y conceptos salariales base",
                "8b. Seguridad social y parafiscales - aporte empleador",
                "9. Provisiones",
                "11. Deducciones",
            ],
            "es_flujo_caja": ["SI", "SI", "NO", "NO"],
            "es_costo_mano_obra": ["SI", "SI", "SI", "NO"],
        }
    )


@pytest.fixture
def nomina() -> pd.DataFrame:
    """Enero a abril de 2024 en dos centros.

    Proyecto: el contrato 1 cobra 100 todos los meses; el contrato 2, de febrero a marzo; el
    contrato 3 solo tiene una provisión de 30 en abril. Oficina: el contrato 4 cobra 50 y su
    aporte de 10 todos los meses, con un descuento de 5.
    """
    filas = []
    for mes in range(1, 5):
        filas.append((mes, PROYECTO, SALARIO, 1, 100))
        if mes in (2, 3):
            filas.append((mes, PROYECTO, SALARIO, 2, 100))
        filas += [(mes, OFICINA, SALARIO, 4, 50), (mes, OFICINA, APORTE, 4, 10)]
        filas.append((mes, OFICINA, DESCUENTO, 4, 5))
    filas.append((4, PROYECTO, PROVISION, 3, 30))
    tabla = pd.DataFrame(filas, columns=["mes", "centro", "id_concepto", "contrato", "debito"])
    tabla["ano"] = 2024
    tabla["descripcion_centro"] = tabla["centro"].map({PROYECTO: "PUENTE", OFICINA: "OFICINA"})
    return tabla


@pytest.fixture
def ficha() -> pd.DataFrame:
    """Ficha de los dos centros."""
    return pd.DataFrame(
        {
            "centro": [PROYECTO, OFICINA],
            "nombre_centro": ["PUENTE", "OFICINA"],
            "tipo_centro": pd.Categorical(["Proyecto", "Administrativo"]),
            "tipo_infraestructura": pd.Categorical(["Cielo abierto", "Administración"]),
            "subcategoria_infraestructura": pd.Categorical(["Puentes", "Administración"]),
            "zona": pd.Categorical(["RURAL", "URBANA"]),
            "departamento": ["Antioquia", "Antioquia"],
            "municipio": ["Medellín", "Medellín"],
            "cliente": ["CLIENTE", None],
            "fecha_inicio": pd.to_datetime(["2024-01-01", None]).astype("datetime64[us]"),
            "fecha_terminacion": pd.to_datetime(["2024-12-31", None]).astype("datetime64[us]"),
            "valor_contrato": [1_000.0, None],
        }
    )


@pytest.fixture
def plan() -> pd.DataFrame:
    """Plan mensual solo del proyecto."""
    meses = pd.date_range("2024-01-01", periods=4, freq="MS").astype("datetime64[us]")
    return pd.DataFrame(
        {
            "centro": PROYECTO,
            "periodo": meses,
            "ingreso_planificado": 250.0,
            "ejecucion_mensual_real": 250.0,
            "pct_avance_economico_mes": 0.25,
            "pct_avance_economico_acum": [0.25, 0.5, 0.75, 1.0],
        }
    )


@pytest.fixture
def consolidado(
    nomina: pd.DataFrame, ficha: pd.DataFrame, plan: pd.DataFrame, diccionario: pd.DataFrame
) -> pd.DataFrame:
    """Consolidado completo de la nómina ficticia."""
    tabla, _ = construir_consolidado(consolidar_por_mes(nomina), nomina, ficha, plan, diccionario)
    return tabla


def valores(tabla: pd.DataFrame, centro: int, columna: str) -> list[object]:
    """Valores de una columna para un centro, de enero a abril."""
    lista: list[object] = tabla.loc[tabla["centro"] == centro, columna].tolist()
    return lista


def test_flujo_de_caja_y_costo_devengado(consolidado: pd.DataFrame) -> None:
    """La provisión suma al costo devengado pero no al flujo; el descuento a ninguno."""
    assert valores(consolidado, PROYECTO, "flujo_caja") == [100, 200, 200, 100]
    assert valores(consolidado, PROYECTO, "costo_devengado") == [100, 200, 200, 130]
    assert valores(consolidado, OFICINA, "flujo_caja") == [60, 60, 60, 60]


def test_flujo_por_categoria_suma_el_flujo(consolidado: pd.DataFrame) -> None:
    """Salario 50 y aporte 10 en la oficina; las categorías suman el flujo de caja."""
    assert valores(consolidado, OFICINA, "flujo_cat_01_salario_base") == [50] * 4
    assert valores(consolidado, OFICINA, "flujo_cat_08b_seguridad_social_empleador") == [10] * 4
    columnas = list(COLUMNAS_CATEGORIA.values())
    assert consolidado[columnas].sum(axis=1).equals(consolidado["flujo_caja"])


def test_categoria_sin_columna_detiene(nomina: pd.DataFrame, diccionario: pd.DataFrame) -> None:
    """Una categoría nueva con flujo de caja no se pierde en silencio."""
    diccionario.loc[diccionario["id_concepto"] == APORTE, "categoria_costo_macro"] = "Nueva"
    detalle = calcular_flujo_y_devengado(agregar_conceptos(consolidar_por_mes(nomina), diccionario))
    with pytest.raises(ValueError, match="Nueva"):
        agregar_flujo_por_categoria(sumar_por_centro_mes(detalle), detalle)


def test_personal_activo_cuenta_contratos_con_pago(consolidado: pd.DataFrame) -> None:
    """El contrato 3 solo tiene una provisión en abril: no se cuenta."""
    assert valores(consolidado, PROYECTO, "personal_activo") == [1, 2, 2, 1]
    assert valores(consolidado, OFICINA, "personal_activo") == [1, 1, 1, 1]


def test_ingresos_y_retiros(consolidado: pd.DataFrame) -> None:
    """El contrato 2 ingresa en febrero y se retira en marzo; los bordes quedan vacíos."""
    ingresos = consolidado.loc[consolidado["centro"] == PROYECTO, "ingresos"]
    retiros = consolidado.loc[consolidado["centro"] == PROYECTO, "retiros"]
    assert ingresos.isna().tolist() == [True, False, False, False]
    assert ingresos.iloc[1:].tolist() == [1, 0, 0]
    assert retiros.isna().tolist() == [False, False, False, True]
    assert retiros.iloc[:3].tolist() == [0, 0, 1]


def test_traslado_de_ida_y_vuelta_cuenta_en_los_dos_centros() -> None:
    """El contrato 7 va del centro 1 al 2 en marzo y vuelve en mayo: cada centro ve sus cambios."""
    meses = ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01", "2024-06-01"]
    centros = [1, 1, 2, 2, 1, 1]
    contratos = pd.DataFrame({"centro": centros, "periodo": pd.to_datetime(meses), "contrato": 7})
    rotacion = contar_ingresos_retiros(contratos).set_index(["centro", "periodo"])
    cambios_de_centro = 2
    assert rotacion.loc[(1, pd.Timestamp("2024-02-01")), "retiros"] == 1
    assert rotacion.loc[(2, pd.Timestamp("2024-03-01")), "ingresos"] == 1
    assert rotacion.loc[(2, pd.Timestamp("2024-04-01")), "retiros"] == 1
    assert rotacion.loc[(1, pd.Timestamp("2024-05-01")), "ingresos"] == 1
    assert rotacion["ingresos"].sum() == rotacion["retiros"].sum() == cambios_de_centro


def test_marcar_ingresos_retiros_no_marca_los_bordes() -> None:
    """Primer y último mes de los datos: sin ingreso ni retiro marcados."""
    contratos = pd.DataFrame(
        {"centro": 1, "periodo": pd.to_datetime(["2024-01-01", "2024-02-01"]), "contrato": 7}
    )
    marcas = marcar_ingresos_retiros(contratos)
    assert marcas["mes_de_ingreso"].tolist() == [False, False]
    assert marcas["mes_de_retiro"].tolist() == [False, False]


def test_contratos_con_pago_excluye_debitos_en_cero(diccionario: pd.DataFrame) -> None:
    """Un salario con débito 0 no es un pago."""
    nomina = pd.DataFrame(
        {
            "ano": 2024,
            "mes": [1, 1],
            "centro": 1,
            "id_concepto": SALARIO,
            "contrato": [1, 2],
            "debito": [100, 0],
        }
    )
    contratos = listar_contratos_con_pago(marcar_movimientos(nomina, diccionario))
    assert contratos["contrato"].tolist() == [1]


def test_integracion_con_ficha_y_plan(consolidado: pd.DataFrame) -> None:
    """La oficina no tiene plan: sus columnas quedan vacías, no en cero."""
    assert valores(consolidado, PROYECTO, "ingreso_planificado") == [250.0] * 4
    assert consolidado.loc[consolidado["centro"] == OFICINA, "ingreso_planificado"].isna().all()
    assert valores(consolidado, OFICINA, "nombre_centro") == ["OFICINA"] * 4
    assert len(consolidado) == 2 * MESES


def test_centro_sin_ficha_detiene(nomina: pd.DataFrame, ficha: pd.DataFrame) -> None:
    """Un centro de la nómina que no está en la ficha no puede quedar sin características."""
    centro_mes = nomina[["centro", "descripcion_centro"]].assign(periodo=pd.Timestamp("2024-01-01"))
    with pytest.raises(ValueError, match=str(OFICINA)):
        agregar_ficha(centro_mes, ficha[ficha["centro"] == PROYECTO])


def test_ficha_reemplaza_el_nombre_de_la_nomina(nomina: pd.DataFrame, ficha: pd.DataFrame) -> None:
    """Se conserva el nombre de la ficha y se quita el de la nómina."""
    centro_mes = nomina[["centro", "descripcion_centro"]].assign(periodo=pd.Timestamp("2024-01-01"))
    datos = agregar_ficha(centro_mes, ficha)
    assert "descripcion_centro" not in datos.columns
    assert datos["nombre_centro"].notna().all()


def test_columnas_y_orden_del_consolidado(consolidado: pd.DataFrame) -> None:
    """Las columnas están en el orden definido y las filas por centro y mes."""
    assert list(consolidado.columns) == COLUMNAS_CONSOLIDADO
    assert consolidado["periodo"].dtype == "datetime64[us]"
    desordenado = consolidado.sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(ordenar_consolidado(desordenado), consolidado)


def test_tabla_por_concepto(
    nomina: pd.DataFrame, ficha: pd.DataFrame, plan: pd.DataFrame, diccionario: pd.DataFrame
) -> None:
    """El detalle conserva cada concepto con su flujo y su costo devengado."""
    _, detalle = construir_consolidado(consolidar_por_mes(nomina), nomina, ficha, plan, diccionario)
    assert list(detalle.columns) == COLUMNAS_DETALLE
    provision = detalle[detalle["id_concepto"] == PROVISION].iloc[0]
    assert (provision["flujo_caja"], provision["costo_devengado"]) == (0, 30)
    descuento = detalle[detalle["id_concepto"] == DESCUENTO]
    assert (descuento["flujo_caja"] == 0).all()
    assert (descuento["costo_devengado"] == 0).all()
    assert detalle["debito"].sum() == nomina["debito"].sum()
    desordenado = calcular_flujo_y_devengado(
        agregar_conceptos(consolidar_por_mes(nomina), diccionario)
    ).sample(frac=1, random_state=0)
    pd.testing.assert_frame_equal(tabla_por_concepto(desordenado), detalle)


def test_construir_no_cambia_las_entradas(
    nomina: pd.DataFrame, ficha: pd.DataFrame, plan: pd.DataFrame, diccionario: pd.DataFrame
) -> None:
    """Construir el consolidado no altera las tablas que recibe."""
    copias = [tabla.copy() for tabla in (nomina, ficha, plan, diccionario)]
    construir_consolidado(consolidar_por_mes(nomina), nomina, ficha, plan, diccionario)
    for original, copia in zip((nomina, ficha, plan, diccionario), copias, strict=True):
        pd.testing.assert_frame_equal(original, copia)
