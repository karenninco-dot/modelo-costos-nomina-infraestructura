"""Pruebas de la entrada del modelo con datos ficticios (sin datos reales)."""

import pandas as pd
import pytest

from data.entrada_modelo import crear_vueltas_validacion, excluir_sin_historia, separar_por_tiempo


@pytest.fixture
def centro_mes() -> pd.DataFrame:
    """Centro 1 de enero a junio; centro 2 solo en junio; enero sin flujo de hace 3 meses."""
    meses = pd.date_range("2024-01-01", "2024-06-01", freq="MS")
    tabla = pd.DataFrame({"centro": 1, "periodo": meses, "flujo_hace_3_meses": 1.0})
    tabla.loc[0, "flujo_hace_3_meses"] = float("nan")
    junio = pd.DataFrame(
        {"centro": [2], "periodo": [pd.Timestamp("2024-06-01")], "flujo_hace_3_meses": [0.0]}
    )
    return pd.concat([tabla, junio], ignore_index=True)


def test_separar_por_tiempo(centro_mes: pd.DataFrame) -> None:
    """Los meses antes de mayo van al entrenamiento y desde mayo a la prueba."""
    entrenamiento, prueba = separar_por_tiempo(centro_mes, pd.Timestamp("2024-05-01"))
    assert entrenamiento["periodo"].max() == pd.Timestamp("2024-04-01")
    assert prueba["periodo"].min() == pd.Timestamp("2024-05-01")
    assert len(entrenamiento) + len(prueba) == len(centro_mes)


def test_excluir_sin_historia_no_rellena_con_cero(centro_mes: pd.DataFrame) -> None:
    """Sale enero (vacío) y se conserva junio del centro 2 (0 es un dato, no un vacío)."""
    con_historia = excluir_sin_historia(centro_mes)
    assert pd.Timestamp("2024-01-01") not in set(con_historia["periodo"])
    assert len(con_historia) == len(centro_mes) - 1
    assert con_historia["centro"].tolist().count(2) == 1


def test_vueltas_validacion(centro_mes: pd.DataFrame) -> None:
    """Orígenes de marzo y abril con horizontes de 1 y 2 meses."""
    vueltas = crear_vueltas_validacion(
        centro_mes, pd.Timestamp("2024-03-01"), pd.Timestamp("2024-04-01"), [1, 2]
    )
    assert vueltas["vuelta"].tolist() == [1, 1, 2, 2]
    assert vueltas["horizonte"].tolist() == [1, 2, 1, 2]
    meses = vueltas["mes_validado"].dt.strftime("%Y-%m").tolist()
    assert meses == ["2024-04", "2024-05", "2024-05", "2024-06"]
    assert (vueltas["mes_validado"] > vueltas["origen"]).all()
    assert vueltas["filas"].tolist() == [1, 1, 1, 2]


def test_vueltas_cuentan_centros_nuevos(centro_mes: pd.DataFrame) -> None:
    """El centro 2 aparece por primera vez en junio: es nuevo para la vuelta que lo valida."""
    vueltas = crear_vueltas_validacion(
        centro_mes, pd.Timestamp("2024-04-01"), pd.Timestamp("2024-04-01"), [2]
    )
    assert vueltas["centros_sin_historia_en_aprendizaje"].tolist() == [1]
