"""Pruebas de la búsqueda en dos etapas con datos ficticios pequeños."""

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config

from model import etapas as et
from model.busqueda import limites
from model.espacios import ESPACIOS
from model.formas_objetivo import FORMAS

MESES = pd.date_range("2023-01-01", periods=12, freq="MS")
PEQUENO = et.Tamanos(configuraciones_etapa_1=2, poblacion=4, generaciones=2, maximo_rejilla=3)


@pytest.fixture(autouse=True)
def vueltas_en_hilos() -> Iterator[None]:
    """Las vueltas corren en hilos para que la cobertura mida el código que corre en paralelo."""
    with parallel_config(backend="threading"):
        yield


@pytest.fixture
def contexto() -> et.Contexto:
    """Cuatro centros durante 12 meses (32 filas de aprendizaje o más) y dos vueltas."""
    rng = np.random.default_rng(0)
    filas = []
    for paso, mes in enumerate(MESES):
        for centro, tipo, base in [
            (1, "A", 20),
            (2, "B", 5),
            (3, "A", 60),
            (4, "B", 12),
        ]:
            personal = base + paso
            filas.append(
                {
                    "centro": centro,
                    "periodo": mes,
                    "personal_activo": personal,
                    "valor": float(rng.uniform(0, 1)),
                    "tipo_centro": tipo,
                    "es_mes_prima": mes.month in (6, 12),
                    "flujo_caja": personal * 5.0 * (1.3 if mes.month in (6, 12) else 1.0),
                }
            )
    datos = pd.DataFrame(filas)
    datos["tipo_centro"] = pd.Categorical(datos["tipo_centro"], categories=["A", "B"])
    origenes = pd.DataFrame(
        [
            {
                "vuelta": v,
                "origen": MESES[o],
                "horizonte": h,
                "mes_validado": MESES[o + h],
            }
            for v, o in [(1, 7), (2, 8)]
            for h in [1, 2]
        ]
    )
    conjuntos = {
        "pequeno": ["personal_activo", "tipo_centro"],
        "grande": ["personal_activo", "tipo_centro", "valor", "es_mes_prima"],
    }
    return et.Contexto(datos, origenes, conjuntos, {"tipo_centro": ["A", "B"]}, ["es_mes_prima"])


def test_combinaciones_de_opciones() -> None:
    """Todas las combinaciones de conjunto, forma y opciones del modelo, sin repetir."""
    combinaciones = et.combinaciones_opciones("knn", ["a", "b"])
    assert len(combinaciones) == 2 * len(FORMAS) * 2 * 2
    assert len({tuple(sorted(c.items())) for c in combinaciones}) == len(combinaciones)
    assert set(combinaciones[0]) == {"conjunto", "forma", "peso", "distancia_p"}
    assert len(et.combinaciones_opciones("arbol", ["a"])) == len(FORMAS)


def test_configuraciones_al_azar_repetibles_y_en_rango() -> None:
    """Con la misma semilla salen las mismas configuraciones, dentro del rango."""
    espacio = ESPACIOS["boosting"].numeros
    primera = et.configuraciones_al_azar(espacio, 5, 42)
    assert primera == et.configuraciones_al_azar(espacio, 5, 42)
    assert primera != et.configuraciones_al_azar(espacio, 5, 7)
    minimo, maximo = limites(espacio)
    for configuracion in primera:
        assert minimo[0] <= configuracion["arboles"] <= maximo[0]
        assert 10 ** minimo[1] - 1e-9 <= configuracion["tasa"] <= 10 ** maximo[1] + 1e-9
    assert et.configuraciones_al_azar([], 5, 42) == [{}]


def test_etapa_opciones_escoge_el_menor_error(contexto: et.Contexto, tmp_path: Path) -> None:
    """La etapa 1 evalúa cada combinación con las mismas configuraciones y escoge la mejor."""
    resultado = et.etapa_opciones("arbol", contexto, tmp_path, PEQUENO)
    tabla = resultado.tabla
    assert len(tabla) == len(contexto.conjuntos) * len(FORMAS)
    mejor = tabla.loc[tabla["error_minimo"].idxmin()]
    assert resultado.opciones == {"conjunto": mejor["conjunto"], "forma": mejor["forma"]}
    assert (tabla["error_minimo"] <= tabla["error_mediana"]).all()
    lineas = (tmp_path / "arbol_etapa1.csv").read_text(encoding="utf-8").splitlines()
    assert len(lineas) - 1 == len(tabla) * PEQUENO.configuraciones_etapa_1
    registro = pd.read_csv(tmp_path / "arbol_etapa1.csv")
    numeros = registro["hiperparametros"].map(
        lambda texto: tuple(
            sorted((k, v) for k, v in json.loads(texto).items() if k not in ("conjunto", "forma"))
        )
    )
    por_combinacion = numeros.groupby(
        registro["hiperparametros"].map(
            lambda texto: (json.loads(texto)["conjunto"], json.loads(texto)["forma"])
        )
    ).apply(frozenset)
    assert por_combinacion.nunique() == 1  # mismas configuraciones en todas las combinaciones


def test_etapa_opciones_retoma_sin_repetir(contexto: et.Contexto, tmp_path: Path) -> None:
    """Repetir la etapa 1 con el registro lleno da lo mismo y no agrega evaluaciones."""
    primera = et.etapa_opciones("knn", contexto, tmp_path, PEQUENO)
    ruta = tmp_path / "knn_etapa1.csv"
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    segunda = et.etapa_opciones("knn", contexto, tmp_path, PEQUENO)
    assert segunda.opciones == primera.opciones
    pd.testing.assert_frame_equal(segunda.tabla, primera.tabla)
    assert ruta.read_text(encoding="utf-8").splitlines() == lineas
    assert isinstance(primera.opciones["distancia_p"], int)


def test_etapa_numeros_tres_tecnicas(contexto: et.Contexto, tmp_path: Path) -> None:
    """La etapa 2 corre rejilla, genético y PSO con las opciones fijas, cada una con su registro."""
    opciones = {"conjunto": "pequeno", "forma": "log_costo_persona"}
    resultados = et.etapa_numeros("arbol", opciones, contexto, tmp_path, PEQUENO)
    assert set(resultados) == set(et.TECNICAS)
    for tecnica, resultado in resultados.items():
        assert resultado.completa
        assert resultado.hiperparametros["conjunto"] == "pequeno"
        assert resultado.hiperparametros["forma"] == "log_costo_persona"
        assert {"profundidad", "minimo_hoja"} <= set(resultado.hiperparametros)
        assert (tmp_path / f"arbol_{tecnica}.csv").exists()
    assert resultados["rejilla"].evaluaciones_registro == PEQUENO.maximo_rejilla
    for tecnica in ("genetico", "pso"):
        tope = PEQUENO.poblacion * (PEQUENO.generaciones + 1)
        assert resultados[tecnica].evaluaciones_registro <= tope


def test_huella_cambia_con_las_vueltas(contexto: et.Contexto) -> None:
    """Con otras vueltas la huella cambia, para no reutilizar evaluaciones de otra ronda."""
    otra = et.Contexto(
        contexto.datos,
        contexto.origenes.iloc[:2],
        contexto.conjuntos,
        contexto.categorias,
        contexto.indicadores,
    )
    corridas = contexto.origenes.assign(
        origen=contexto.origenes["origen"] + pd.DateOffset(months=1),
        mes_validado=contexto.origenes["mes_validado"] + pd.DateOffset(months=1),
    )
    misma_cantidad = et.Contexto(
        contexto.datos,
        corridas,
        contexto.conjuntos,
        contexto.categorias,
        contexto.indicadores,
    )
    assert et.huella_contexto(contexto) != et.huella_contexto(otra)
    assert et.huella_contexto(contexto) != et.huella_contexto(misma_cantidad)
    assert et.huella_contexto(contexto) == et.huella_contexto(contexto)


def test_calculador_usa_conjunto_y_forma(contexto: et.Contexto) -> None:
    """El cálculo usa el conjunto y la forma de la combinación y devuelve un error por fila."""
    calcular = et.calculador("knn", contexto)
    base = {"peso": "uniform", "distancia_p": 2, "vecinos": 2}
    flujo = calcular({"conjunto": "pequeno", "forma": "flujo", **base})
    costo = calcular({"conjunto": "pequeno", "forma": "log_costo_persona", **base})
    grande = calcular({"conjunto": "grande", "forma": "flujo", **base})
    assert len(flujo) == len(contexto.origenes)
    assert not np.allclose(flujo, costo)
    assert not np.allclose(flujo, grande)


def test_etapa_numeros_rejilla_completa(contexto: et.Contexto, tmp_path: Path) -> None:
    """Sin máximo, la rejilla evalúa todas sus combinaciones (30 en el KNN)."""
    opciones = {
        "conjunto": "pequeno",
        "forma": "flujo",
        "peso": "distance",
        "distancia_p": 1,
    }
    tamanos = et.Tamanos(configuraciones_etapa_1=2, poblacion=4, generaciones=2)
    resultados = et.etapa_numeros("knn", opciones, contexto, tmp_path, tamanos)
    assert resultados["rejilla"].evaluaciones_registro == len(range(1, 31))
