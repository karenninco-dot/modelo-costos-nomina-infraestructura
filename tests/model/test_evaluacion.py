"""Pruebas de la evaluación con un ajuste por vuelta, con datos ficticios."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor

from model.evaluacion import (
    errores_por_vuelta,
    metricas_por_vuelta,
    proyectar_candidatos,
    proyectar_por_vuelta,
)
from model.metricas import error_total_pct, metricas_proyeccion

MESES = pd.date_range("2024-01-01", periods=8, freq="MS")


@pytest.fixture(autouse=True)
def vueltas_en_hilos() -> Iterator[None]:
    """Las vueltas corren en hilos para que la cobertura mida el código que corre en paralelo."""
    with parallel_config(backend="threading"):
        yield


@pytest.fixture
def datos() -> pd.DataFrame:
    """Dos centros durante ocho meses con un flujo que crece mes a mes."""
    filas = []
    for paso, mes in enumerate(MESES):
        for centro, base in [(1, 100.0), (2, 10.0)]:
            filas.append(
                {"centro": centro, "periodo": mes, "x": paso, "flujo_caja": base + 7 * paso}
            )
    return pd.DataFrame(filas)


@pytest.fixture
def origenes() -> pd.DataFrame:
    """Dos vueltas (orígenes en el mes 4 y 5) con horizontes de uno y dos meses."""
    filas = [
        {"vuelta": vuelta, "origen": MESES[o], "horizonte": h, "mes_validado": MESES[o + h]}
        for vuelta, o in [(1, 3), (2, 4)]
        for h in [1, 2]
    ]
    return pd.DataFrame(filas)


def test_usa_solo_los_meses_hasta_el_origen(datos: pd.DataFrame, origenes: pd.DataFrame) -> None:
    """El error de cada vuelta-horizonte se calcula con un modelo que solo vio hasta el origen."""
    errores = errores_por_vuelta(DummyRegressor, datos, ["x"], origenes, error_total_pct)
    for indice, fila in origenes.iterrows():
        aprende = datos[datos["periodo"] <= fila["origen"]]
        valida = datos[datos["periodo"] == fila["mes_validado"]]
        proyectado = pd.Series(aprende["flujo_caja"].mean(), index=valida.index)
        assert errores[indice] == pytest.approx(error_total_pct(valida["flujo_caja"], proyectado))


def test_igual_a_un_ajuste_por_vuelta_horizonte(
    datos: pd.DataFrame, origenes: pd.DataFrame
) -> None:
    """Con semilla fija, da lo mismo que ajustar un modelo por cada vuelta-horizonte."""

    def crear() -> DecisionTreeRegressor:
        return DecisionTreeRegressor(max_depth=2, random_state=0)

    errores = errores_por_vuelta(crear, datos, ["x"], origenes, error_total_pct)
    for indice, fila in origenes.iterrows():
        aprende = datos[datos["periodo"] <= fila["origen"]]
        valida = datos[datos["periodo"] == fila["mes_validado"]]
        modelo = crear().fit(aprende[["x"]], aprende["flujo_caja"])
        proyectado = pd.Series(modelo.predict(valida[["x"]]), index=valida.index)
        assert errores[indice] == error_total_pct(valida["flujo_caja"], proyectado)


def test_conserva_el_orden_de_las_filas(datos: pd.DataFrame, origenes: pd.DataFrame) -> None:
    """Los errores salen en el orden de las filas recibidas, aunque estén desordenadas."""
    desordenadas = origenes.iloc[[3, 0, 2, 1]]
    ordenados = errores_por_vuelta(DummyRegressor, datos, ["x"], origenes, error_total_pct)
    errores = errores_por_vuelta(DummyRegressor, datos, ["x"], desordenadas, error_total_pct)
    assert np.allclose(errores, ordenados[[3, 0, 2, 1]])


def test_mes_validado_no_posterior_se_detiene(datos: pd.DataFrame, origenes: pd.DataFrame) -> None:
    """Validar un mes que no es posterior al origen sería fuga de datos: se detiene."""
    mal = origenes.copy()
    mal.loc[0, "mes_validado"] = mal.loc[0, "origen"]
    with pytest.raises(ValueError, match="posterior al origen"):
        errores_por_vuelta(DummyRegressor, datos, ["x"], mal, error_total_pct)


def test_proyecciones_coinciden_con_los_errores(
    datos: pd.DataFrame, origenes: pd.DataFrame
) -> None:
    """Las proyecciones por centro-mes dan exactamente los mismos errores por vuelta-horizonte."""

    def crear() -> DecisionTreeRegressor:
        return DecisionTreeRegressor(max_depth=2, random_state=0)

    proyecciones = proyectar_por_vuelta(crear, datos, ["x"], origenes)
    errores = errores_por_vuelta(crear, datos, ["x"], origenes, error_total_pct)
    assert len(proyecciones) == len(origenes) * datos["centro"].nunique()
    assert list(proyecciones.columns) == [
        "centro",
        "periodo",
        "flujo_caja",
        "vuelta",
        "horizonte",
        "proyectado",
    ]
    for indice, fila in origenes.iterrows():
        grupo = proyecciones[
            (proyecciones["vuelta"] == fila["vuelta"])
            & (proyecciones["horizonte"] == fila["horizonte"])
        ]
        assert (grupo["periodo"] == fila["mes_validado"]).all()
        assert errores[indice] == error_total_pct(grupo["flujo_caja"], grupo["proyectado"])


def test_proyectar_mes_no_posterior_se_detiene(datos: pd.DataFrame, origenes: pd.DataFrame) -> None:
    """Proyectar un mes que no es posterior al origen sería fuga de datos: se detiene."""
    mal = origenes.copy()
    mal.loc[1, "mes_validado"] = mal.loc[1, "origen"] - pd.DateOffset(months=1)
    with pytest.raises(ValueError, match="posterior al origen"):
        proyectar_por_vuelta(DummyRegressor, datos, ["x"], mal)


def test_candidatos_en_las_mismas_vueltas(datos: pd.DataFrame, origenes: pd.DataFrame) -> None:
    """Cada candidato se proyecta como con proyectar_por_vuelta y en el orden recibido."""

    def crear() -> DecisionTreeRegressor:
        return DecisionTreeRegressor(max_depth=2, random_state=0)

    candidatos = {"arbol": (["x"], crear), "promedio": (["x"], DummyRegressor)}
    proyecciones = proyectar_candidatos(candidatos, datos, origenes)
    assert proyecciones["candidato"].unique().tolist() == ["arbol", "promedio"]
    for nombre, (variables, crear_candidato) in candidatos.items():
        esperado = proyectar_por_vuelta(crear_candidato, datos, variables, origenes)
        obtenido = proyecciones[proyecciones["candidato"] == nombre].drop(columns="candidato")
        pd.testing.assert_frame_equal(obtenido.reset_index(drop=True), esperado)


def test_metricas_de_cada_candidato_vuelta_y_horizonte(
    datos: pd.DataFrame, origenes: pd.DataFrame
) -> None:
    """Una fila por candidato, vuelta y horizonte con las métricas de ese mes, ordenada."""
    candidatos = {"z": (["x"], DummyRegressor), "a": (["x"], DummyRegressor)}
    proyecciones = proyectar_candidatos(candidatos, datos, origenes)
    metricas = metricas_por_vuelta(proyecciones)
    assert len(metricas) == len(origenes) * len(candidatos)
    assert list(metricas.columns[:4]) == ["candidato", "vuelta", "horizonte", "mes_validado"]
    assert metricas["candidato"].tolist() == ["a"] * 4 + ["z"] * 4
    for fila in metricas.itertuples():
        grupo = proyecciones[
            (proyecciones["candidato"] == fila.candidato)
            & (proyecciones["vuelta"] == fila.vuelta)
            & (proyecciones["horizonte"] == fila.horizonte)
        ]
        assert fila.mes_validado == grupo["periodo"].iloc[0]
        esperado = metricas_proyeccion(grupo["flujo_caja"], grupo["proyectado"])
        for nombre, valor in esperado.items():
            assert getattr(fila, nombre) == valor


def test_metricas_con_valores_calculados_a_mano() -> None:
    """Dos centros proyectados en un mes: error del total y MAE calculados a mano."""
    proyecciones = pd.DataFrame(
        {
            "centro": [1, 2],
            "periodo": [MESES[4]] * 2,
            "flujo_caja": [100e6, 50e6],
            "vuelta": [1, 1],
            "horizonte": [1, 1],
            "proyectado": [110e6, 46e6],
            "candidato": ["m", "m"],
        }
    )
    fila = metricas_por_vuelta(proyecciones).iloc[0]
    assert fila["error_total_pct"] == pytest.approx(4.0)  # |156 - 150| / 150
    assert fila["sesgo_total_pct"] == pytest.approx(4.0)
    assert fila["mae_millones"] == pytest.approx(7.0)  # (10 + 4) / 2
