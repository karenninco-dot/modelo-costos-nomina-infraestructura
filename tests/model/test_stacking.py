"""Pruebas del stacking con pesos no negativos, con datos ficticios."""

from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config

from model.espacios import Entrada, crear_modelo
from model.evaluacion import proyectar_por_vuelta
from model.stacking import ModeloBase, ajustar_pesos, combinar, escoger_tecnicas, proyectar_modelo

MESES = pd.date_range("2024-01-01", periods=10, freq="MS")


@pytest.fixture(autouse=True)
def vueltas_en_hilos() -> Iterator[None]:
    """Las vueltas corren en hilos para que la cobertura mida el código que corre en paralelo."""
    with parallel_config(backend="threading"):
        yield


def _resumen(errores: dict[str, dict[str, float]]) -> dict:
    return {
        "modelos": {
            modelo: {
                "tecnicas": {
                    tecnica: {"error_interno": error, "hiperparametros": {"t": tecnica}}
                    for tecnica, error in tecnicas.items()
                }
            }
            for modelo, tecnicas in errores.items()
        }
    }


def test_escoge_la_tecnica_de_menor_error_interno() -> None:
    """En cada modelo gana la técnica con menor error interno; los empates siguen un orden fijo."""
    resumen = _resumen(
        {
            "arbol": {"pso": 2.0, "rejilla": 3.0, "genetico": 1.0},
            "knn": {"genetico": 5.0, "pso": 5.0, "rejilla": 5.0},
            "red": {"rejilla": 4.0, "pso": 2.0, "genetico": 2.0},
        }
    )
    escogidos = escoger_tecnicas(resumen)
    assert [(b.modelo, b.tecnica) for b in escogidos] == [
        ("arbol", "genetico"),
        ("knn", "rejilla"),
        ("red", "genetico"),
    ]
    assert escogidos[0].error_interno == 1.0
    assert escogidos[0].hiperparametros == {"t": "genetico"}


def test_pesos_recuperan_una_combinacion_conocida() -> None:
    """Si el real es 0,3·A + 0,7·B, los pesos son 0,3 y 0,7; C no recibe peso."""
    rng = np.random.default_rng(0)
    proyecciones = pd.DataFrame(rng.uniform(1e6, 1e8, size=(50, 3)), columns=["A", "B", "C"])
    real = 0.3 * proyecciones["A"] + 0.7 * proyecciones["B"]
    pesos = ajustar_pesos(proyecciones, real)
    assert pesos["A"] == pytest.approx(0.3)
    assert pesos["B"] == pytest.approx(0.7)
    assert pesos["C"] == pytest.approx(0.0, abs=1e-9)
    assert list(pesos.index) == ["A", "B", "C"]


def test_pesos_nunca_negativos() -> None:
    """Aunque la mejor combinación libre restaría un modelo, su peso queda en cero."""
    rng = np.random.default_rng(1)
    proyecciones = pd.DataFrame(rng.uniform(1e6, 1e8, size=(40, 2)), columns=["A", "B"])
    real = 1.2 * proyecciones["A"] - 0.5 * proyecciones["B"]
    libres = np.linalg.lstsq(proyecciones.to_numpy(), real.to_numpy(), rcond=None)[0]
    assert libres[1] < 0
    pesos = ajustar_pesos(proyecciones, real)
    assert (pesos >= 0).all()
    assert pesos["B"] == 0.0


def test_pesos_se_detienen_con_datos_invalidos() -> None:
    """Se detiene con vacíos, infinitos, filas que no coinciden o sin filas."""
    proyecciones = pd.DataFrame({"A": [1.0, 2.0], "B": [1.0, np.nan]})
    with pytest.raises(ValueError, match="vacíos"):
        ajustar_pesos(proyecciones, pd.Series([1.0, 2.0]))
    with pytest.raises(ValueError, match="vacíos"):
        ajustar_pesos(proyecciones.fillna(1.0), pd.Series([1.0, np.inf]))
    with pytest.raises(ValueError, match="mismas filas"):
        ajustar_pesos(proyecciones.fillna(1.0), pd.Series([1.0]))
    with pytest.raises(ValueError, match="mismas filas"):
        ajustar_pesos(proyecciones.iloc[0:0], pd.Series([], dtype=float))


def test_combinar() -> None:
    """La proyección combinada es la suma de cada proyección por su peso."""
    proyecciones = pd.DataFrame({"A": [10.0, 20.0], "B": [1.0, 3.0], "C": [5.0, 5.0]})
    pesos = pd.Series({"B": 2.0, "A": 0.5, "C": 0.0})
    assert np.allclose(combinar(proyecciones, pesos), [7.0, 16.0])


def test_proyectar_modelo_aprende_hasta_el_origen() -> None:
    """Proyecta igual que el modelo armado a mano y solo meses posteriores al origen."""
    filas = []
    for paso, mes in enumerate(MESES):
        for centro, tipo, base in [(1, "A", 30), (2, "B", 8)]:
            filas.append(
                {
                    "centro": centro,
                    "periodo": mes,
                    "personal_activo": base + paso,
                    "tipo_centro": tipo,
                    "es_mes_prima": mes.month in (6, 12),
                    "flujo_caja": (base + paso) * 5e6,
                }
            )
    datos = pd.DataFrame(filas)
    datos["tipo_centro"] = pd.Categorical(datos["tipo_centro"], ["A", "B"])
    origenes = pd.DataFrame(
        [
            {"vuelta": v, "origen": MESES[o], "horizonte": h, "mes_validado": MESES[o + h]}
            for v, o in [(1, 5), (2, 6)]
            for h in [1, 2]
        ]
    )
    conjuntos = {"minimo": ["personal_activo", "es_mes_prima", "tipo_centro"]}
    categorias = {"tipo_centro": ["A", "B"]}
    hiperparametros = {"conjunto": "minimo", "forma": "flujo", "profundidad": 3, "minimo_hoja": 1}
    base = ModeloBase("arbol", "rejilla", hiperparametros, 1.0)
    entrada_dict = {
        "conjuntos": conjuntos,
        "categorias": categorias,
        "indicadores": ["es_mes_prima"],
    }
    resultado = proyectar_modelo(base, datos, origenes, entrada_dict)
    entrada = Entrada(conjuntos["minimo"], categorias, ["es_mes_prima"])
    regresor = {"profundidad": 3, "minimo_hoja": 1}
    esperado = proyectar_por_vuelta(
        lambda: crear_modelo("arbol", regresor, entrada, "flujo"),
        datos,
        conjuntos["minimo"],
        origenes,
    )
    pd.testing.assert_frame_equal(resultado, esperado)
    origen_fila = resultado["vuelta"].map({1: MESES[5], 2: MESES[6]})
    assert (resultado["periodo"] > origen_fila).all()
