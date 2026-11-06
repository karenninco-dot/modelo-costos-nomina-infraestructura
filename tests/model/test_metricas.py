"""Pruebas de las métricas de error con datos ficticios (sin datos reales)."""

import pandas as pd
import pytest

from model.metricas import (
    MILLON,
    error_total_millones,
    error_total_pct,
    metricas_proyeccion,
    sesgo_total_pct,
)


@pytest.fixture
def real() -> pd.Series:
    """Flujo real de dos centros en un mes: total de 300 millones."""
    return pd.Series([100 * MILLON, 200 * MILLON])


@pytest.fixture
def proyectado() -> pd.Series:
    """Proyección de los dos centros: total de 280 millones."""
    return pd.Series([110 * MILLON, 170 * MILLON])


def test_sesgo_negativo_si_proyecta_por_debajo(real: pd.Series, proyectado: pd.Series) -> None:
    """Se proyectan 20 millones menos sobre 300: el sesgo es de menos 6,67 %."""
    assert sesgo_total_pct(real, proyectado) == pytest.approx(-20 / 300 * 100)


def test_sesgo_positivo_si_proyecta_por_encima(real: pd.Series, proyectado: pd.Series) -> None:
    """Al intercambiar real y proyectado el sesgo es 20 / 280 = 7,14 %."""
    assert sesgo_total_pct(proyectado, real) == pytest.approx(20 / 280 * 100)


def test_error_total_es_positivo(real: pd.Series, proyectado: pd.Series) -> None:
    """El error del total es el sesgo sin signo, en porcentaje y en millones."""
    assert error_total_pct(real, proyectado) == pytest.approx(20 / 300 * 100)
    assert error_total_millones(real, proyectado) == pytest.approx(20)


def test_errores_por_centro_se_compensan_en_el_total() -> None:
    """Si un centro sube lo que otro baja, el total no tiene error pero el MAE sí."""
    real = pd.Series([100 * MILLON, 200 * MILLON])
    proyectado = pd.Series([130 * MILLON, 170 * MILLON])
    metricas = metricas_proyeccion(real, proyectado)
    assert metricas["error_total_pct"] == pytest.approx(0)
    assert metricas["mae_millones"] == pytest.approx(30)


def test_metricas_proyeccion_calcula_todas(real: pd.Series, proyectado: pd.Series) -> None:
    """MAE (10 + 30) / 2, RMSE raíz de (100 + 900) / 2, MAPE (10 % + 15 %) / 2."""
    assert metricas_proyeccion(real, proyectado) == pytest.approx(
        {
            "error_total_pct": 20 / 300 * 100,
            "sesgo_total_pct": -20 / 300 * 100,
            "error_total_millones": 20,
            "mae_millones": 20,
            "rmse_millones": 500**0.5,
            "mape_pct": 12.5,
        }
    )
