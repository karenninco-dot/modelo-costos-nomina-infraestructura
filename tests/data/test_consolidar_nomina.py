"""Pruebas de la consolidación de nómina con datos ficticios (sin datos reales)."""

from pathlib import Path

import pandas as pd
import pytest

from data.consolidar_nomina import (
    COLUMNAS_SALIDA,
    consolidar_nomina,
    consolidar_por_mes,
    identificar_concepto,
    leer_extractos,
    limpiar_extractos,
)


@pytest.fixture
def diccionario() -> pd.DataFrame:
    """Diccionario de conceptos reducido."""
    return pd.DataFrame(
        {
            "id_concepto": [1, 501, 901],
            "nombre_concepto": [
                "SUELDO ORDINARIO",
                "APORTE PENSION",
                "APORTE PENSION EMPLEADOR",
            ],
        }
    )


@pytest.fixture
def alias() -> pd.DataFrame:
    """Tabla de alias reducida."""
    return pd.DataFrame(
        {
            "nombre_erp": ["APORTE PENSION EMPRESA"],
            "id_concepto": [901],
            "pierna": ["debito"],
        }
    )


CENTRO_PRUEBA = 1001


def fila(
    concepto: int,
    nombre: str | None,
    debito: int,
    centro: int = CENTRO_PRUEBA,
    mes: int = 1,
) -> dict[str, object]:
    """Construye una fila con la estructura de los extractos del ERP."""
    return {
        "ano": 2026,
        "mes": mes,
        "concepto": concepto,
        "desc_concepto": nombre,
        "debito": debito,
        "centro": centro,
        "descripcion_centro": "OFICINA PRINCIPAL" if centro == CENTRO_PRUEBA else "--sin asignar--",
    }


def test_limpiar_descarta_filas_sin_concepto_y_sin_centro() -> None:
    """Las filas sin nombre de concepto o con centro 0 no deben quedar."""
    extractos = pd.DataFrame(
        [
            fila(1, "SUELDO ORDINARIO", 100),
            fila(0, None, 0),
            fila(1, "SUELDO ORDINARIO", 50, centro=0),
        ]
    )
    limpio = limpiar_extractos(extractos)
    assert limpio["debito"].tolist() == [100]


def test_identificar_usa_codigo_numerico_cuando_no_es_cero(
    diccionario: pd.DataFrame, alias: pd.DataFrame
) -> None:
    """Con código distinto de 0 se usa el código, aunque el nombre sea diferente."""
    extractos = limpiar_extractos(pd.DataFrame([fila(1, "NOMBRE DISTINTO", 100)]))
    resultado = identificar_concepto(extractos, diccionario, alias)
    assert resultado["id_concepto"].tolist() == [1]


def test_identificar_usa_nombre_del_diccionario_cuando_codigo_es_cero(
    diccionario: pd.DataFrame, alias: pd.DataFrame
) -> None:
    """Con código 0 y nombre exacto del diccionario se usa ese concepto."""
    extractos = limpiar_extractos(pd.DataFrame([fila(0, "APORTE PENSION", 0)]))
    resultado = identificar_concepto(extractos, diccionario, alias)
    assert resultado["id_concepto"].tolist() == [501]


def test_identificar_usa_alias_cuando_el_nombre_no_esta_en_el_diccionario(
    diccionario: pd.DataFrame, alias: pd.DataFrame
) -> None:
    """Con código 0 y un nombre del ERP distinto al del diccionario se usa el alias."""
    extractos = limpiar_extractos(pd.DataFrame([fila(0, "APORTE PENSION EMPRESA", 300)]))
    resultado = identificar_concepto(extractos, diccionario, alias)
    assert resultado["id_concepto"].tolist() == [901]


def test_identificar_falla_con_nombre_desconocido(
    diccionario: pd.DataFrame, alias: pd.DataFrame
) -> None:
    """Un nombre nuevo del ERP debe detener el proceso para no perder costo."""
    extractos = limpiar_extractos(pd.DataFrame([fila(0, "CONCEPTO NUEVO", 10)]))
    with pytest.raises(ValueError, match="sin reconocer"):
        identificar_concepto(extractos, diccionario, alias)


def test_identificar_falla_con_codigo_desconocido(
    diccionario: pd.DataFrame, alias: pd.DataFrame
) -> None:
    """Un código que no está en el diccionario debe detener el proceso."""
    extractos = limpiar_extractos(pd.DataFrame([fila(777, "OTRO", 10)]))
    with pytest.raises(ValueError, match="no existen en el diccionario"):
        identificar_concepto(extractos, diccionario, alias)


def test_consolidar_suma_quincenas_del_mismo_mes() -> None:
    """Dos filas del mismo centro, mes y concepto se suman en una sola."""
    extractos = pd.DataFrame(
        [
            fila(1, "SUELDO ORDINARIO", 100),
            fila(1, "SUELDO ORDINARIO", 150),
            fila(1, "X", 70, mes=2),
        ]
    )
    extractos["id_concepto"] = 1
    resultado = consolidar_por_mes(extractos)
    assert list(resultado.columns) == COLUMNAS_SALIDA
    assert resultado["debito"].tolist() == [250, 70]
    assert resultado["periodo"].tolist() == [
        pd.Timestamp("2026-01-01"),
        pd.Timestamp("2026-02-01"),
    ]


def test_consolidar_descarta_conceptos_con_debito_cero() -> None:
    """Un concepto que en el mes solo tuvo crédito (débito 0) no queda en el resultado."""
    extractos = pd.DataFrame([fila(1, "SUELDO ORDINARIO", 100), fila(501, "APORTE PENSION", 0)])
    extractos["id_concepto"] = extractos["concepto"]
    resultado = consolidar_por_mes(extractos)
    assert resultado["id_concepto"].tolist() == [1]


def test_leer_extractos_falla_si_la_carpeta_esta_vacia(tmp_path: Path) -> None:
    """Sin extractos no se puede consolidar."""
    with pytest.raises(FileNotFoundError):
        leer_extractos(tmp_path)


def test_consolidar_nomina_completo(
    tmp_path: Path, diccionario: pd.DataFrame, alias: pd.DataFrame
) -> None:
    """Proceso completo con dos extractos ficticios y solo débito sumado."""
    carpeta = tmp_path / "nomina" / "2026"
    carpeta.mkdir(parents=True)
    quincena_1 = pd.DataFrame(
        [fila(1, "SUELDO ORDINARIO", 1000), fila(0, "APORTE PENSION EMPRESA", 120)]
    )
    quincena_2 = pd.DataFrame([fila(1, "SUELDO ORDINARIO", 1000), fila(0, "APORTE PENSION", 0)])
    quincena_1.assign(credito=0).to_excel(carpeta / "q1.xlsx", index=False)
    quincena_2.assign(credito=120).to_excel(carpeta / "q2.xlsx", index=False)
    ruta_diccionario = tmp_path / "diccionario.csv"
    ruta_alias = tmp_path / "alias.csv"
    diccionario.to_csv(ruta_diccionario, index=False)
    alias.to_csv(ruta_alias, index=False)

    resultado = consolidar_nomina(tmp_path / "nomina", ruta_diccionario, ruta_alias)

    por_concepto = resultado.set_index("id_concepto")["debito"].to_dict()
    assert por_concepto == {1: 2000, 901: 120}
