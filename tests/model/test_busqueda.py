"""Pruebas de la búsqueda reanudable con datos y errores ficticios (sin datos reales)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeRegressor

from model import busqueda as bq
from model.metricas import error_total_pct

ESPACIO: bq.Espacio = [("a", 0, 10, "entero"), ("b", -2, 0, "log10")]
REJILLA: dict[str, list[Any]] = {"a": [1, 3, 5], "b": [0.1, 1.0]}
COMBINACIONES_REJILLA = 6
HUELLA = "huella_prueba"
OTRA_HUELLA = "otra_huella"
METAHEURISTICAS: list[tuple[str, Callable[..., bq.ResultadoBusqueda]]] = [
    ("genetico", bq.algoritmo_genetico),
    ("pso", bq.pso),
]


class ErroresFicticios:
    """Errores de tres vueltas que dependen de los hiperparámetros y cuentan las llamadas."""

    def __init__(self, interrumpir_en: int | None = None) -> None:
        self.llamadas = 0
        self.interrumpir_en = interrumpir_en

    def __call__(self, hiperparametros: dict[str, Any]) -> np.ndarray:
        self.llamadas += 1
        if self.llamadas == self.interrumpir_en:
            raise KeyboardInterrupt
        base = (hiperparametros["a"] - 3) ** 2 + 10 * hiperparametros["b"]
        return np.array([base + 0.1, base + 1 / 3, base + 0.2])


def crear_busqueda(
    ruta: Path, errores: ErroresFicticios, tecnica: str = "rejilla", **opciones: Any
) -> bq.BusquedaReanudable:
    """Búsqueda con un registro en la ruta indicada."""
    registro = bq.RegistroBusqueda(ruta, "modelo", "conjunto", tecnica, HUELLA)
    return bq.BusquedaReanudable(registro, errores, **opciones)


def test_clave_ordena_y_convierte() -> None:
    """Claves en orden alfabético, números de numpy como números y tuplas como listas."""
    clave = bq.clave_hiperparametros({"b": 1.5, "a": np.int64(2), "c": (50,)})
    assert clave == '{"a": 2, "b": 1.5, "c": [50]}'


def test_clave_rechaza_objetos() -> None:
    """Un valor que no se puede escribir en JSON se detiene con mensaje."""
    with pytest.raises(TypeError, match="no convertible"):
        bq.clave_hiperparametros({"a": object()})


def test_guardar_y_leer_sin_perder_decimales(tmp_path: Path) -> None:
    """Cada evaluación queda en una línea y se lee con los mismos errores exactos."""
    ruta = tmp_path / "registro.csv"
    registro = bq.RegistroBusqueda(ruta, "modelo", "conjunto", "rejilla", HUELLA)
    errores = np.array([0.1 + 0.2, 1 / 3, 2 / 7])
    registro.guardar({"a": 1}, errores, segundos=1.25)
    registro.guardar({"a": 2}, errores * 2, segundos=0.5)
    assert len(ruta.read_text(encoding="utf-8").splitlines()) == 1 + len(registro)
    leido = bq.RegistroBusqueda(ruta, "modelo", "conjunto", "rejilla", HUELLA)
    guardada = leido.buscar({"a": 1})
    assert guardada is not None
    assert np.array_equal(guardada.errores, errores)
    assert guardada.error_promedio == errores.mean()
    assert leido.mejor().hiperparametros == {"a": 1}


def test_registro_vacio(tmp_path: Path) -> None:
    """Sin evaluaciones no hay mejor combinación y la búsqueda devuelve None."""
    registro = bq.RegistroBusqueda(tmp_path / "nuevo.csv", "modelo", "conjunto", "pso", HUELLA)
    assert registro.buscar({"a": 1}) is None
    with pytest.raises(ValueError, match="no tiene evaluaciones"):
        registro.mejor()


def test_otra_huella_no_se_reutiliza(tmp_path: Path) -> None:
    """Las evaluaciones con otros datos, otro modelo u otra técnica se ignoran."""
    ruta = tmp_path / "registro.csv"
    bq.RegistroBusqueda(ruta, "modelo", "conjunto", "rejilla", HUELLA).guardar(
        {"a": 1}, np.array([1.0]), 1.0
    )
    for otro in [
        ("modelo", "conjunto", "rejilla", OTRA_HUELLA),
        ("otro_modelo", "conjunto", "rejilla", HUELLA),
        ("modelo", "otro_conjunto", "rejilla", HUELLA),
        ("modelo", "conjunto", "pso", HUELLA),
    ]:
        registro = bq.RegistroBusqueda(ruta, *otro)
        assert len(registro) == 0
        assert registro.lineas_ignoradas == 1


def test_linea_danada_se_cuenta_y_se_salta(tmp_path: Path) -> None:
    """Una línea incompleta (corte al escribir) no impide leer las demás."""
    ruta = tmp_path / "registro.csv"
    registro = bq.RegistroBusqueda(ruta, "modelo", "conjunto", "rejilla", HUELLA)
    registro.guardar({"a": 1}, np.array([1.0, 2.0]), 1.0)
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write('modelo,conjunto,rejilla,huella_prueba,"{""a"": 2}",1.5,"[1.0,')
    leido = bq.RegistroBusqueda(ruta, "modelo", "conjunto", "rejilla", HUELLA)
    assert len(leido) == 1
    assert leido.lineas_danadas == 1


def test_tabla_ordenada(tmp_path: Path) -> None:
    """La tabla va de menor a mayor error; con un solo error no hay desviación."""
    registro = bq.RegistroBusqueda(tmp_path / "r.csv", "modelo", "conjunto", "rejilla", HUELLA)
    registro.guardar({"a": 1}, np.array([3.0, 5.0]), 1.0)
    registro.guardar({"a": 2}, np.array([1.0]), 1.0)
    tabla = registro.tabla()
    assert tabla["hiperparametros"].tolist() == ['{"a": 2}', '{"a": 1}']
    assert tabla["error_promedio"].tolist() == [1.0, 4.0]
    assert np.isnan(tabla["desviacion"].iloc[0])
    assert tabla["desviacion"].iloc[1] == pytest.approx(np.sqrt(2))


def test_rejilla_encuentra_la_mejor(tmp_path: Path) -> None:
    """La rejilla evalúa todas las combinaciones y escoge la de menor error."""
    errores = ErroresFicticios()
    resultado = bq.busqueda_rejilla(crear_busqueda(tmp_path / "r.csv", errores), REJILLA)
    assert resultado.hiperparametros == {"a": 3, "b": 0.1}
    assert resultado.completa
    assert errores.llamadas == COMBINACIONES_REJILLA
    assert resultado.evaluaciones_nuevas == COMBINACIONES_REJILLA
    assert resultado.evolucion == sorted(resultado.evolucion, reverse=True)


def test_retomar_no_vuelve_a_entrenar(tmp_path: Path) -> None:
    """Con todo guardado, repetir la búsqueda no entrena nada y da el mismo resultado."""
    ruta = tmp_path / "r.csv"
    primera = bq.busqueda_rejilla(crear_busqueda(ruta, ErroresFicticios()), REJILLA)
    errores = ErroresFicticios()
    segunda = bq.busqueda_rejilla(crear_busqueda(ruta, errores), REJILLA)
    assert errores.llamadas == 0
    assert segunda.evaluaciones_nuevas == 0
    assert segunda == bq.ResultadoBusqueda(**{**primera.__dict__, "evaluaciones_nuevas": 0})


@pytest.mark.parametrize(
    ("tecnica", "ejecutar"),
    [
        ("rejilla", lambda busqueda: bq.busqueda_rejilla(busqueda, REJILLA)),
        ("genetico", lambda busqueda: bq.algoritmo_genetico(busqueda, ESPACIO)),
        ("pso", lambda busqueda: bq.pso(busqueda, ESPACIO)),
    ],
)
def test_interrumpir_y_retomar_da_lo_mismo(tmp_path: Path, tecnica: str, ejecutar: Any) -> None:
    """Interrumpida a la mitad y retomada, cada técnica termina igual que sin interrupción."""
    sin_corte = ejecutar(crear_busqueda(tmp_path / "completa.csv", ErroresFicticios(), tecnica))
    ruta = tmp_path / "interrumpida.csv"
    interrumpir_en = sin_corte.evaluaciones_nuevas // 2 + 1
    with pytest.raises(KeyboardInterrupt):
        ejecutar(crear_busqueda(ruta, ErroresFicticios(interrumpir_en), tecnica))
    errores = ErroresFicticios()
    retomada = ejecutar(crear_busqueda(ruta, errores, tecnica))
    assert retomada.hiperparametros == sin_corte.hiperparametros
    assert retomada.error_promedio == sin_corte.error_promedio
    assert retomada.evolucion == sin_corte.evolucion
    assert retomada.evaluaciones_registro == sin_corte.evaluaciones_registro
    assert errores.llamadas == sin_corte.evaluaciones_nuevas - (interrumpir_en - 1)


def test_genetico_y_pso_mejoran_o_se_mantienen(tmp_path: Path) -> None:
    """El mejor error nunca sube entre generaciones o iteraciones y queda dentro del rango."""
    for tecnica, funcion in METAHEURISTICAS:
        resultado = funcion(
            crear_busqueda(tmp_path / f"{tecnica}.csv", ErroresFicticios()), ESPACIO
        )
        assert len(resultado.evolucion) == bq.ConfiguracionPSO().ciclos
        assert resultado.evolucion == sorted(resultado.evolucion, reverse=True)
        assert resultado.error_promedio == resultado.evolucion[-1]
        assert 0 <= resultado.hiperparametros["a"] <= ESPACIO[0][2]


class RelojFicticio:
    """Reloj que avanza un segundo cada vez que se consulta."""

    def __init__(self) -> None:
        self.ahora = 0.0

    def __call__(self) -> float:
        self.ahora += 1
        return self.ahora


def test_limite_de_tiempo_entrega_la_mejor(tmp_path: Path, monkeypatch: Any) -> None:
    """Al pasar el límite se detiene antes de una evaluación nueva y entrega la mejor guardada."""
    monkeypatch.setattr(bq.time, "monotonic", RelojFicticio())
    errores = ErroresFicticios()
    busqueda = crear_busqueda(tmp_path / "r.csv", errores, limite_segundos=6)
    resultado = bq.busqueda_rejilla(busqueda, REJILLA)
    assert not resultado.completa
    assert 0 < errores.llamadas < COMBINACIONES_REJILLA
    assert resultado.hiperparametros == busqueda.registro.mejor().hiperparametros
    assert len(resultado.evolucion) == errores.llamadas


def test_limite_de_tiempo_en_genetico_y_pso(tmp_path: Path, monkeypatch: Any) -> None:
    """El genético y PSO también se detienen con el límite y devuelven la mejor guardada."""
    for tecnica, funcion in METAHEURISTICAS:
        monkeypatch.setattr(bq.time, "monotonic", RelojFicticio())
        errores = ErroresFicticios()
        busqueda = crear_busqueda(tmp_path / f"{tecnica}.csv", errores, tecnica, limite_segundos=40)
        resultado = funcion(busqueda, ESPACIO)
        assert not resultado.completa
        assert errores.llamadas > 0
        assert resultado.error_promedio == busqueda.registro.mejor().error_promedio


def test_decodificar() -> None:
    """Los enteros se redondean y la escala logarítmica se convierte a 10 elevado al valor."""
    assert bq.decodificar(ESPACIO, [2.6, -1.0]) == {"a": 3, "b": 0.1}
    assert bq.decodificar(ESPACIO, [0.4, -0.5]) == {"a": 0, "b": round(10**-0.5, 6)}


@pytest.fixture
def datos() -> tuple[pd.DataFrame, pd.Series, bq.Particiones]:
    """Doce filas con dos variables y dos vueltas que aprenden con el pasado."""
    rng = np.random.default_rng(0)
    x = pd.DataFrame({"v1": rng.uniform(0, 10, 12), "v2": rng.uniform(0, 5, 12)})
    y = pd.Series(100 + 20 * x["v1"] + rng.normal(0, 5, 12), name="flujo_caja")
    particiones = [(np.arange(0, 8), np.arange(8, 10)), (np.arange(0, 10), np.arange(10, 12))]
    return x, y, particiones


def test_rejilla_igual_a_gridsearchcv(
    tmp_path: Path, datos: tuple[pd.DataFrame, pd.Series, bq.Particiones]
) -> None:
    """La rejilla reanudable da exactamente los mismos errores por vuelta que GridSearchCV."""
    x, y, particiones = datos
    rejilla = {"max_depth": [1, 2, 3], "min_samples_leaf": [1, 2]}

    def calcular(hiperparametros: dict[str, Any]) -> np.ndarray:
        modelo = DecisionTreeRegressor(random_state=0, **hiperparametros)
        return bq.errores_validacion(modelo, x, y, particiones, error_total_pct)

    registro = bq.RegistroBusqueda(tmp_path / "r.csv", "arbol", "v", "rejilla", HUELLA)
    resultado = bq.busqueda_rejilla(bq.BusquedaReanudable(registro, calcular), rejilla)
    referencia = GridSearchCV(
        DecisionTreeRegressor(random_state=0),
        rejilla,
        scoring=bq.make_scorer(error_total_pct, greater_is_better=False),
        cv=particiones,
    ).fit(x, y)
    tabla = pd.DataFrame(referencia.cv_results_)
    for fila in tabla.itertuples():
        guardada = registro.buscar(fila.params)
        assert guardada is not None
        assert guardada.errores.tolist() == [-fila.split0_test_score, -fila.split1_test_score]
    assert resultado.hiperparametros == referencia.best_params_


def test_errores_validacion_por_vuelta(
    datos: tuple[pd.DataFrame, pd.Series, bq.Particiones],
) -> None:
    """El error de cada vuelta se calcula solo con el aprendizaje de esa vuelta."""
    x, y, particiones = datos
    errores = bq.errores_validacion(
        DecisionTreeRegressor(max_depth=1, random_state=0), x, y, particiones, error_total_pct
    )
    for (aprendizaje, validacion), error in zip(particiones, errores, strict=True):
        modelo = DecisionTreeRegressor(max_depth=1, random_state=0).fit(
            x.iloc[aprendizaje], y.iloc[aprendizaje]
        )
        proyectado = pd.Series(modelo.predict(x.iloc[validacion]))
        assert error == error_total_pct(y.iloc[validacion].reset_index(drop=True), proyectado)


def test_huella_cambia_con_los_datos(
    datos: tuple[pd.DataFrame, pd.Series, bq.Particiones],
) -> None:
    """La huella es estable y cambia con un valor, una columna, el objetivo o las vueltas."""
    x, y, particiones = datos
    huella = bq.huella_datos(x, y, particiones)
    assert huella == bq.huella_datos(x.copy(), y.copy(), particiones)
    assert len(huella) == bq.LONGITUD_HUELLA
    x_cambiado = x.copy()
    x_cambiado.loc[0, "v1"] += 1
    y_cambiado = y.copy()
    y_cambiado.iloc[-1] += 1
    otras = [
        bq.huella_datos(x_cambiado, y, particiones),
        bq.huella_datos(x[["v1"]], y, particiones),
        bq.huella_datos(x, y_cambiado, particiones),
        bq.huella_datos(x, y, particiones[:1]),
        bq.huella_datos(x, y, [(np.arange(0, 9), np.arange(9, 10)), particiones[1]]),
    ]
    assert huella not in otras
    assert len(set(otras)) == len(otras)


def test_registro_escribe_columnas_esperadas(tmp_path: Path) -> None:
    """El archivo tiene las columnas del registro y los errores como lista JSON."""
    ruta = tmp_path / "r.csv"
    bq.RegistroBusqueda(ruta, "modelo", "conjunto", "pso", HUELLA).guardar(
        {"neuronas": 50}, np.array([1.0, 2.0]), 3.04
    )
    tabla = pd.read_csv(ruta)
    assert tabla.columns.tolist() == bq.COLUMNAS_REGISTRO
    assert json.loads(tabla.loc[0, "errores"]) == [1.0, 2.0]
    assert tabla.loc[0, "segundos"] == pytest.approx(3.0)


RECORRIDOS = {
    "genetico": {
        "hiperparametros": {"a": 3, "b": 0.104918},
        "error": 1.260291111111111,
        "evolucion": [1.495871, 1.415971, 1.415971, 1.333031, 1.333031, 1.260291],
        "evaluadas": 29,
    },
    "pso": {
        "hiperparametros": {"a": 3, "b": 0.01},
        "error": 0.3111111111111111,
        "evolucion": [1.495871, 0.431581, 0.431581, 0.311111, 0.311111, 0.311111],
        "evaluadas": 36,
    },
}


@pytest.mark.parametrize("tecnica", list(RECORRIDOS))
def test_recorrido_fijo_con_la_semilla(tmp_path: Path, tecnica: str) -> None:
    """Con la semilla 42 cada algoritmo sigue siempre el mismo recorrido (valores de referencia).

    Los valores se tomaron de esta implementación, que reproduce los resultados del algoritmo
    genético y de PSO del notebook de ajuste con los datos reales; cualquier cambio en el
    algoritmo (élite, torneo, cruce, mutación, inercia o atracción) cambia el recorrido.
    """
    esperado = RECORRIDOS[tecnica]
    funcion = dict(METAHEURISTICAS)[tecnica]
    resultado = funcion(crear_busqueda(tmp_path / "r.csv", ErroresFicticios(), tecnica), ESPACIO)
    assert resultado.hiperparametros == esperado["hiperparametros"]
    assert resultado.error_promedio == pytest.approx(esperado["error"], abs=1e-12)
    assert resultado.evolucion == pytest.approx(esperado["evolucion"], abs=1e-6)
    assert resultado.evaluaciones_registro == esperado["evaluadas"]


@pytest.mark.parametrize("tecnica", list(RECORRIDOS))
def test_todas_las_combinaciones_dentro_del_rango(tmp_path: Path, tecnica: str) -> None:
    """Ninguna combinación evaluada sale del rango de búsqueda, ni con mutaciones grandes."""
    funcion = dict(METAHEURISTICAS)[tecnica]
    busqueda = crear_busqueda(tmp_path / "r.csv", ErroresFicticios(), tecnica)
    opciones = (
        bq.ConfiguracionGenetico(prob_mutacion=1.0, ciclos=10)
        if tecnica == "genetico"
        else bq.ConfiguracionPSO(ciclos=10)
    )
    funcion(busqueda, ESPACIO, opciones)
    tabla = pd.DataFrame([e.hiperparametros for e in busqueda.registro.evaluaciones.values()])
    assert tabla["a"].between(ESPACIO[0][1], ESPACIO[0][2]).all()
    assert tabla["b"].between(10 ** ESPACIO[1][1], 10 ** ESPACIO[1][2]).all()


def test_decodificar_escala_real_y_desconocida() -> None:
    """La escala real redondea a 6 decimales; una escala desconocida se detiene con mensaje."""
    assert bq.decodificar([("f", 0.5, 1.0, "real")], [0.12345678]) == {"f": 0.123457}
    with pytest.raises(ValueError, match="Escala desconocida"):
        bq.decodificar([("f", 0, 1, "cuadrada")], [0.5])


def test_normalizar_evalua_una_sola_vez_el_mismo_modelo(tmp_path: Path) -> None:
    """Dos combinaciones que solo difieren en algo que no aplica se evalúan una sola vez."""
    errores = ErroresFicticios()

    def sin_b_si_a_es_1(hiperparametros: dict[str, Any]) -> dict[str, Any]:
        if hiperparametros["a"] == 1:
            return {"a": 1, "b": 0.0}
        return dict(hiperparametros)

    busqueda = crear_busqueda(tmp_path / "r.csv", errores, normalizar=sin_b_si_a_es_1)
    resultado = bq.busqueda_rejilla(busqueda, REJILLA)
    assert errores.llamadas == COMBINACIONES_REJILLA - 1
    assert len(busqueda.registro) == COMBINACIONES_REJILLA - 1
    assert busqueda.preparar({"a": 1, "b": 1.0}) == {"a": 1, "b": 0.0}
    assert resultado.hiperparametros == {"a": 3, "b": 0.1}


def test_rejilla_como_lista_de_rejillas(tmp_path: Path) -> None:
    """La rejilla acepta una lista de rejillas, como ParameterGrid, sin repetir combinaciones."""
    errores = ErroresFicticios()
    rejillas: list[dict[str, list[Any]]] = [{"a": [1], "b": [0.1]}, {"a": [3, 5], "b": [1.0]}]
    resultado = bq.busqueda_rejilla(crear_busqueda(tmp_path / "r.csv", errores), rejillas)
    assert errores.llamadas == 1 + 2
    assert resultado.hiperparametros == {"a": 1, "b": 0.1}
