"""Pruebas de las pruebas de hipótesis con bloques, con datos ficticios calculados a mano."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from model import pruebas_hipotesis as ph


def _metricas(tabla: dict[str, list[float]]) -> pd.DataFrame:
    """Formato largo (una fila por candidato y bloque) desde columnas por candidato."""
    filas = []
    for candidato, valores in tabla.items():
        for i, valor in enumerate(valores):
            filas.append(
                {
                    "vuelta": i // 2 + 1,
                    "horizonte": i % 2 + 1,
                    "candidato": candidato,
                    "error_total_pct": valor,
                }
            )
    return pd.DataFrame(filas)


@pytest.fixture
def tabla() -> pd.DataFrame:
    """Tres candidatos en seis bloques; 'a' casi siempre gana y 'c' casi siempre pierde."""
    metricas = _metricas(
        {
            "a": [1.0, 2.0, 1.5, 3.0, 2.0, 1.0],
            "b": [2.0, 2.5, 1.0, 3.5, 3.0, 2.0],
            "c": [3.0, 4.0, 3.5, 3.2, 5.0, 2.0],
        }
    )
    return ph.tabla_bloques(metricas)


def test_tabla_de_bloques(tabla: pd.DataFrame) -> None:
    """Una fila por vuelta y horizonte, una columna por candidato, en orden."""
    assert tabla.shape == (6, 3)
    assert list(tabla.columns) == ["a", "b", "c"]
    assert list(tabla.index.names) == ph.BLOQUE
    assert tabla.loc[(2, 1), "b"] == 1.0


def test_tabla_exige_todos_los_bloques_sin_repetidos() -> None:
    """Se detiene si un candidato no tiene todos los bloques o si tiene un bloque repetido."""
    metricas = _metricas({"a": [1.0, 2.0], "b": [1.0, 2.0]})
    with pytest.raises(ValueError, match="todos los bloques"):
        ph.tabla_bloques(metricas.iloc[:-1])
    with pytest.raises(ValueError, match="más de un error"):
        ph.tabla_bloques(pd.concat([metricas, metricas.iloc[[0]]]))


def test_puestos_promedio_con_empates(tabla: pd.DataFrame) -> None:
    """Puesto 1 = menor error; en un empate cada uno recibe el promedio de los puestos."""
    rangos = ph.rangos_promedio(tabla)
    # Bloques: a 1,1,2,1,1,1 ; b 2,2,1,3,2,2.5 ; c 3,3,3,2,3,2.5 (empate b y c en el último)
    assert rangos["a"] == pytest.approx(7 / 6)
    assert rangos["b"] == pytest.approx(12.5 / 6)
    assert rangos["c"] == pytest.approx(16.5 / 6)
    assert list(rangos.index) == ["a", "b", "c"]


def test_friedman_igual_a_scipy(tabla: pd.DataFrame) -> None:
    """El chi-cuadrado (con corrección por empates) coincide con scipy; F de Iman y Davenport."""
    resultado = ph.friedman(tabla)
    esperado = stats.friedmanchisquare(*[tabla[c] for c in tabla])
    assert resultado["chi2"] == pytest.approx(esperado.statistic)
    assert resultado["p_chi2"] == pytest.approx(esperado.pvalue)
    bloques, candidatos = 6, 3
    f_id = (bloques - 1) * resultado["chi2"] / (bloques * (candidatos - 1) - resultado["chi2"])
    assert resultado["f_iman_davenport"] == pytest.approx(f_id)
    assert resultado["p_iman_davenport"] == pytest.approx(stats.f.sf(f_id, 2, 10))
    assert (resultado["candidatos"], resultado["bloques"]) == (3, 6)


def test_friedman_sin_diferencias_y_con_orden_perfecto() -> None:
    """Todos iguales: estadístico 0 y p 1. Mismo orden en todos los bloques: F infinito, p 0."""
    iguales = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0]})
    resultado = ph.friedman(iguales)
    assert resultado["chi2"] == 0.0
    assert resultado["p_chi2"] == 1.0
    ordenados = pd.DataFrame({"a": [1.0] * 4, "b": [2.0] * 4, "c": [3.0] * 4})
    perfecto = ph.friedman(ordenados)
    assert perfecto["chi2"] == pytest.approx(8.0)  # bloques * (candidatos - 1)
    assert math.isinf(perfecto["f_iman_davenport"])
    assert perfecto["p_iman_davenport"] == 0.0


def test_nemenyi_diferencia_critica_y_valores_p(tabla: pd.DataFrame) -> None:
    """Diferencia crítica de Demšar (2006); un par difiere si su distancia supera esa diferencia."""
    diferencia_critica, valores_p = ph.nemenyi(tabla)
    q = stats.studentized_range.ppf(0.95, 3, np.inf) / math.sqrt(2)
    assert diferencia_critica == pytest.approx(q * math.sqrt(3 * 4 / (6 * 6)))
    assert np.allclose(valores_p.to_numpy(), valores_p.to_numpy().T)
    assert (np.diag(valores_p) == 1.0).all()
    rangos = ph.rangos_promedio(tabla)
    for i in rangos.index:
        for j in rangos.index:
            if i != j:
                difiere = abs(rangos[i] - rangos[j]) > diferencia_critica
                assert (valores_p.loc[i, j] < ph.ALFA) == difiere


def test_holm() -> None:
    """Holm: el p más pequeño por m, el siguiente por m - 1, etc., sin bajar ni pasar de 1."""
    ajustados = ph.holm(pd.Series({"w": 0.01, "x": 0.035, "y": 0.03, "z": 0.2, "v": 0.5}))
    assert ajustados["w"] == pytest.approx(0.05)
    assert ajustados["y"] == pytest.approx(0.12)
    assert ajustados["x"] == pytest.approx(0.12)  # 0.035 * 3 = 0.105, pero no baja del anterior
    assert ajustados["z"] == pytest.approx(0.4)
    assert ajustados["v"] == pytest.approx(0.5)
    assert list(ajustados.index) == ["w", "x", "y", "z", "v"]


def test_contra_control() -> None:
    """Solo es mejor que el control quien tiene menor puesto con diferencia significativa."""
    bloques = 40
    tabla = pd.DataFrame(
        {
            "bueno": [1.0] * bloques,
            "control": [2.0] * bloques,
            "parecido": [2.0 + (0.1 if i % 2 else -0.1) for i in range(bloques)],
            "malo": [3.0] * bloques,
        }
    )
    resultado = ph.contra_control(tabla, "control")
    assert "control" not in resultado.index
    error = math.sqrt(4 * 5 / (6 * bloques))
    # Puestos promedio: bueno 1; control y parecido se alternan entre 2 y 3 (2,5); malo 4
    assert resultado.loc["bueno", "diferencia_puesto"] == pytest.approx(-1.5)
    assert resultado.loc["bueno", "z"] == pytest.approx(-1.5 / error)
    assert resultado.loc["bueno", "p"] == pytest.approx(2 * stats.norm.sf(1.5 / error))
    assert resultado.loc["bueno", "mejor_que_control"]
    assert resultado.loc["malo", "significativo"]
    assert not resultado.loc["malo", "mejor_que_control"]
    assert not resultado.loc["parecido", "significativo"]
    assert (resultado["p_holm"] >= resultado["p"]).all()


def test_anova_con_bloques_igual_a_minimos_cuadrados(tabla: pd.DataFrame) -> None:
    """Las sumas de cuadrados coinciden con un modelo aditivo (candidato + bloque) ajustado aparte."""
    resultado = ph.anova_bloques(tabla)
    valores = tabla.to_numpy().ravel()
    bloques, candidatos = tabla.shape
    fila = np.repeat(np.arange(bloques), candidatos)
    columna = np.tile(np.arange(candidatos), bloques)
    completo = np.column_stack(
        [np.ones(len(valores))]
        + [(columna == j).astype(float) for j in range(1, candidatos)]
        + [(fila == i).astype(float) for i in range(1, bloques)]
    )
    solo_bloques = np.column_stack(
        [np.ones(len(valores))] + [(fila == i).astype(float) for i in range(1, bloques)]
    )

    def suma_residuos(matriz: np.ndarray) -> float:
        coeficientes = np.linalg.lstsq(matriz, valores, rcond=None)[0]
        return float(np.sum((valores - matriz @ coeficientes) ** 2))

    error = suma_residuos(completo)
    gl_error = (candidatos - 1) * (bloques - 1)
    f_candidatos = ((suma_residuos(solo_bloques) - error) / (candidatos - 1)) / (error / gl_error)
    assert resultado["cuadrado_medio_error"] == pytest.approx(error / gl_error)
    assert resultado["f_candidatos"] == pytest.approx(f_candidatos)
    assert resultado["p_candidatos"] == pytest.approx(stats.f.sf(f_candidatos, 2, gl_error))
    assert (resultado["gl_candidatos"], resultado["gl_bloques"], resultado["gl_error"]) == (
        2,
        5,
        10,
    )
    assert resultado["f_bloques"] > 0
    assert 0 <= resultado["p_bloques"] <= 1
    residuos = ph.residuos_anova_bloques(tabla)
    assert np.sum(residuos**2) == pytest.approx(error)
    assert np.allclose(residuos.reshape(bloques, candidatos).sum(axis=0), 0)
    assert np.allclose(residuos.reshape(bloques, candidatos).sum(axis=1), 0)


def test_tukey_con_bloques(tabla: pd.DataFrame) -> None:
    """Diferencia honestamente significativa con el error del análisis con bloques."""
    diferencia, valores_p = ph.tukey_bloques(tabla)
    anova = ph.anova_bloques(tabla)
    q = stats.studentized_range.ppf(0.95, 3, anova["gl_error"])
    assert diferencia == pytest.approx(q * math.sqrt(anova["cuadrado_medio_error"] / 6))
    medias = tabla.mean()
    assert list(valores_p.index) == list(medias.sort_values().index)
    for i in medias.index:
        for j in medias.index:
            if i != j:
                difiere = abs(medias[i] - medias[j]) > diferencia
                assert (valores_p.loc[i, j] < ph.ALFA) == difiere
    assert (np.diag(valores_p) == 1.0).all()
