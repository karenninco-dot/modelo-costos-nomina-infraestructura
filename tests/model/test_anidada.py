"""Pruebas de las vueltas internas de la validación anidada, con datos ficticios."""

import pandas as pd
import pytest

from model.anidada import vueltas_internas

MESES = pd.date_range("2023-01-01", periods=24, freq="MS")
VUELTAS = 4


@pytest.fixture
def entrenamiento() -> pd.DataFrame:
    """Dos centros durante 24 meses."""
    return pd.DataFrame([{"centro": c, "periodo": m} for m in MESES for c in [1, 2]])


def test_no_validan_meses_despues_del_origen_externo(entrenamiento: pd.DataFrame) -> None:
    """Ninguna vuelta interna valida un mes posterior al origen externo (sin fuga de datos)."""
    origen = pd.Timestamp("2024-06-01")
    internas = vueltas_internas(entrenamiento, origen, cantidad=VUELTAS)
    assert internas["mes_validado"].max() == origen
    assert (internas["origen"] < origen).all()
    assert internas["vuelta"].nunique() == VUELTAS
    assert sorted(internas["horizonte"].unique()) == [1, 2, 3]


def test_origenes_internos_consecutivos(entrenamiento: pd.DataFrame) -> None:
    """Los orígenes internos son meses consecutivos que terminan tres meses antes del externo."""
    internas = vueltas_internas(entrenamiento, pd.Timestamp("2024-06-01"), cantidad=VUELTAS)
    origenes = pd.Series(sorted(internas["origen"].unique()))
    esperados = pd.date_range("2023-12-01", "2024-03-01", freq="MS")
    assert list(origenes) == list(esperados)
    assert (internas["filas"] == entrenamiento["centro"].nunique()).all()


def test_ignora_meses_posteriores_al_origen_externo(entrenamiento: pd.DataFrame) -> None:
    """Agregar meses después del origen externo no cambia las vueltas internas."""
    origen = pd.Timestamp("2024-06-01")
    hasta_origen = entrenamiento[entrenamiento["periodo"] <= origen]
    pd.testing.assert_frame_equal(
        vueltas_internas(entrenamiento, origen, cantidad=VUELTAS),
        vueltas_internas(hasta_origen, origen, cantidad=VUELTAS),
    )


def test_sin_meses_de_aprendizaje_se_detiene(entrenamiento: pd.DataFrame) -> None:
    """Si la primera vuelta interna no tiene meses de aprendizaje, se detiene con mensaje."""
    with pytest.raises(ValueError, match="no tiene meses de aprendizaje"):
        vueltas_internas(entrenamiento, pd.Timestamp("2023-06-01"), cantidad=VUELTAS)
