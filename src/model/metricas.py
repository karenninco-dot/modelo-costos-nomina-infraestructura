"""Métricas de error de las proyecciones del flujo de caja de la nómina.

Cada función recibe el flujo real y el proyectado de los centros de un mes. Las métricas del
total comparan la suma de los centros, que es la nómina a pagar de la empresa en el mes; las
demás promedian el error de cada centro-mes.
"""

import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

MILLON = 1e6


def sesgo_total_pct(real: pd.Series, proyectado: pd.Series) -> float:
    """Calcula la diferencia del total proyectado frente al real, como % del real, con signo.

    Args:
        real: Flujo de caja real de cada centro.
        proyectado: Flujo de caja proyectado de cada centro.

    Returns:
        Porcentaje positivo si se proyecta por encima del real y negativo si por debajo.
    """
    return float((proyectado.sum() - real.sum()) / real.sum() * 100)


def error_total_pct(real: pd.Series, proyectado: pd.Series) -> float:
    """Calcula la diferencia absoluta del total proyectado frente al real, como % del real.

    Args:
        real: Flujo de caja real de cada centro.
        proyectado: Flujo de caja proyectado de cada centro.

    Returns:
        Error porcentual del total de la empresa en el mes.
    """
    return abs(sesgo_total_pct(real, proyectado))


def error_total_millones(real: pd.Series, proyectado: pd.Series) -> float:
    """Calcula la diferencia absoluta del total proyectado frente al real, en millones de pesos.

    Args:
        real: Flujo de caja real de cada centro.
        proyectado: Flujo de caja proyectado de cada centro.

    Returns:
        Error del total de la empresa en el mes, en millones de pesos.
    """
    return float(abs(proyectado.sum() - real.sum()) / MILLON)


def metricas_proyeccion(real: pd.Series, proyectado: pd.Series) -> dict[str, float]:
    """Calcula todas las métricas de la proyección de un mes.

    Args:
        real: Flujo de caja real de cada centro.
        proyectado: Flujo de caja proyectado de cada centro.

    Returns:
        Métricas del total de la empresa y métricas por centro-mes (MAE y RMSE en millones de
        pesos, MAPE en porcentaje).
    """
    return {
        "error_total_pct": error_total_pct(real, proyectado),
        "sesgo_total_pct": sesgo_total_pct(real, proyectado),
        "error_total_millones": error_total_millones(real, proyectado),
        "mae_millones": float(mean_absolute_error(real, proyectado) / MILLON),
        "rmse_millones": float(root_mean_squared_error(real, proyectado) / MILLON),
        "mape_pct": float(mean_absolute_percentage_error(real, proyectado) * 100),
    }
