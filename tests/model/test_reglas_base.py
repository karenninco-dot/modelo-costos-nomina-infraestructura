"""Pruebas de las reglas del modelo base con datos ficticios (sin datos reales)."""

import pandas as pd
import pytest
from sklearn.base import clone

from model.reglas_base import COLUMNAS_REGLAS, ReglaPersonal, ReglaUltimoMes, factor_prima


def centro_mes(filas: list[tuple[int, str, str, int, int]]) -> pd.DataFrame:
    """Arma una tabla centro-mes con (centro, mes, tipo de centro, personal, flujo)."""
    tabla = pd.DataFrame(
        filas, columns=["centro", "periodo", "tipo_centro", "personal_activo", "flujo_caja"]
    )
    tabla["periodo"] = pd.to_datetime(tabla["periodo"])
    tabla["tipo_centro"] = tabla["tipo_centro"].astype("category")
    tabla["es_mes_prima"] = tabla["periodo"].dt.month.isin([6, 12])
    return tabla


def por_proyectar(filas: list[tuple[int, str, str, int]]) -> pd.DataFrame:
    """Arma los centro-mes por proyectar con (centro, mes, tipo de centro, personal)."""
    tabla = centro_mes([(*fila, 0) for fila in filas])
    return tabla[COLUMNAS_REGLAS]


@pytest.fixture
def aprendizaje() -> pd.DataFrame:
    """Tres meses de dos centros; en junio el flujo por persona sube 30 %."""
    return centro_mes(
        [
            (1, "2024-05-01", "Proyecto", 10, 1_000),
            (2, "2024-05-01", "Administrativo", 5, 1_000),
            (1, "2024-06-01", "Proyecto", 10, 1_300),
            (2, "2024-06-01", "Administrativo", 5, 1_300),
            (1, "2024-07-01", "Proyecto", 10, 1_000),
            (2, "2024-07-01", "Administrativo", 5, 1_000),
        ]
    )


def test_factor_prima(aprendizaje: pd.DataFrame) -> None:
    """Flujo por persona: 2.600 / 15 en junio frente a 4.000 / 30 en los demás meses."""
    assert factor_prima(aprendizaje) == pytest.approx(1.3)


@pytest.mark.parametrize("mes", ["2024-05-01", "2024-06-01"], ids=["sin_prima", "solo_prima"])
def test_factor_prima_necesita_los_dos_tipos_de_mes(aprendizaje: pd.DataFrame, mes: str) -> None:
    """Sin meses de prima o sin meses normales no hay con qué comparar."""
    un_mes = aprendizaje[aprendizaje["periodo"] == mes]
    with pytest.raises(ValueError, match="factor de prima"):
        factor_prima(un_mes)


def test_r4_repite_el_ultimo_mes_conocido(aprendizaje: pd.DataFrame) -> None:
    """De julio (sin prima) a agosto (sin prima) se repite el flujo de julio."""
    regla = ReglaUltimoMes().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar([(1, "2024-08-01", "Proyecto", 99)])
    assert regla.predict(futuro) == pytest.approx([1_000])


def test_r4_usa_el_mes_mas_reciente(aprendizaje: pd.DataFrame) -> None:
    """Con un flujo distinto en julio, la proyección parte de julio y no de mayo."""
    aprendizaje.loc[aprendizaje["periodo"] == "2024-07-01", "flujo_caja"] = 1_100
    regla = ReglaUltimoMes().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar([(1, "2024-08-01", "Proyecto", 99)])
    assert regla.predict(futuro) == pytest.approx([1_100])


def test_r4_sube_si_el_mes_proyectado_es_de_prima(aprendizaje: pd.DataFrame) -> None:
    """De julio a diciembre se multiplica por el factor de prima."""
    regla = ReglaUltimoMes().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar([(1, "2024-12-01", "Proyecto", 99)])
    assert regla.predict(futuro) == pytest.approx([1_300])


def test_r4_baja_si_el_ultimo_mes_conocido_es_de_prima(aprendizaje: pd.DataFrame) -> None:
    """De junio a julio se divide entre el factor de prima."""
    hasta_junio = aprendizaje[aprendizaje["periodo"] <= "2024-06-01"]
    regla = ReglaUltimoMes().fit(hasta_junio[COLUMNAS_REGLAS], hasta_junio["flujo_caja"])
    futuro = por_proyectar([(1, "2024-07-01", "Proyecto", 99)])
    assert regla.predict(futuro) == pytest.approx([1_000])


def test_r4_mantiene_el_flujo_entre_dos_meses_de_prima(aprendizaje: pd.DataFrame) -> None:
    """De junio a diciembre el factor se multiplica y se divide: queda el flujo de junio."""
    hasta_junio = aprendizaje[aprendizaje["periodo"] <= "2024-06-01"]
    regla = ReglaUltimoMes().fit(hasta_junio[COLUMNAS_REGLAS], hasta_junio["flujo_caja"])
    futuro = por_proyectar([(1, "2024-12-01", "Proyecto", 99)])
    assert regla.predict(futuro) == pytest.approx([1_300])


def test_r4_proyecta_cero_sin_nomina_en_el_ultimo_mes(aprendizaje: pd.DataFrame) -> None:
    """Un centro sin nómina en el último mes conocido se proyecta en cero."""
    regla = ReglaUltimoMes().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar([(3, "2024-08-01", "Proyecto", 50)])
    assert regla.predict(futuro) == pytest.approx([0])


def test_r5_usa_el_flujo_por_persona_de_cada_tipo(aprendizaje: pd.DataFrame) -> None:
    """Flujo por persona sin prima: 100 en Proyecto y 200 en Administrativo."""
    regla = ReglaPersonal().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar(
        [(1, "2024-08-01", "Proyecto", 20), (2, "2024-08-01", "Administrativo", 3)]
    )
    assert regla.predict(futuro) == pytest.approx([2_000, 600])


def test_r5_sube_si_el_mes_proyectado_es_de_prima(aprendizaje: pd.DataFrame) -> None:
    """En diciembre: 20 personas por 100 por el factor de prima de 1,3."""
    regla = ReglaPersonal().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar([(1, "2024-12-01", "Proyecto", 20)])
    assert regla.predict(futuro) == pytest.approx([2_600])


def test_r5_solo_aprende_de_los_doce_meses_sin_prima() -> None:
    """Julio de 2023 queda por fuera, agosto de 2023 entra y junio de 2024 no cuenta."""
    aprendizaje = centro_mes(
        [
            (1, "2023-07-01", "Proyecto", 1, 999),
            (1, "2023-08-01", "Proyecto", 1, 100),
            (1, "2024-06-01", "Proyecto", 1, 999),
            (1, "2024-07-01", "Proyecto", 1, 300),
        ]
    )
    regla = ReglaPersonal().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    assert regla.flujo_por_persona_tipo_["Proyecto"] == pytest.approx(200)


def test_r5_no_proyecta_un_tipo_de_centro_sin_aprender(aprendizaje: pd.DataFrame) -> None:
    """Un tipo de centro desconocido se detiene con un mensaje, no queda vacío en silencio."""
    regla = ReglaPersonal().fit(aprendizaje[COLUMNAS_REGLAS], aprendizaje["flujo_caja"])
    futuro = por_proyectar([(3, "2024-08-01", "Propio", 10)])
    with pytest.raises(ValueError, match="Propio"):
        regla.predict(futuro)


def test_las_reglas_no_reciben_el_flujo_del_mes_proyectado() -> None:
    """Sin fuga de datos: el flujo solo llega por `y` en `fit`, nunca entre las columnas."""
    assert "flujo_caja" not in COLUMNAS_REGLAS


@pytest.mark.parametrize("regla", [ReglaUltimoMes(), ReglaPersonal()], ids=["R4", "R5"])
def test_fit_no_cambia_los_datos_de_entrada(
    aprendizaje: pd.DataFrame, regla: ReglaUltimoMes | ReglaPersonal
) -> None:
    """Ajustar la regla no altera la tabla que recibe."""
    entrada = aprendizaje[COLUMNAS_REGLAS].copy()
    clone(regla).fit(entrada, aprendizaje["flujo_caja"])
    pd.testing.assert_frame_equal(entrada, aprendizaje[COLUMNAS_REGLAS])
