"""Búsqueda de hiperparámetros en dos etapas para un modelo.

- Etapa 1 (opciones): se prueban todas las combinaciones de opciones sin orden (conjunto de
  variables, forma de proyectar y opciones del modelo, como el kernel o la activación). Cada
  combinación se evalúa con las mismas configuraciones numéricas sorteadas al azar (semilla
  fija), para que todas tengan el mismo esfuerzo; gana la combinación con el menor error
  alcanzado entre sus configuraciones.
- Etapa 2 (números): con las opciones ganadoras fijas, se buscan los hiperparámetros numéricos
  con búsqueda en rejilla, algoritmo genético y PSO, cada una con su propio registro.

Cada evaluación se guarda en un registro (ver `model.busqueda`), así que la búsqueda se puede
interrumpir y retomar sin repetir trabajo.
"""

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model import busqueda as bq
from model.espacios import ESPACIOS, Entrada, Hiperparametros, crear_modelo
from model.evaluacion import errores_por_vuelta
from model.formas_objetivo import FORMAS
from model.metricas import error_total_pct

CONFIGURACIONES_ETAPA_1 = 20
SEMILLA = 42
TECNICAS = ["rejilla", "genetico", "pso"]
CLAVES_OPCIONES_COMUNES = ["conjunto", "forma"]


@dataclass(frozen=True)
class Contexto:
    """Datos y vueltas con que se busca."""

    datos: pd.DataFrame
    origenes: pd.DataFrame
    conjuntos: dict[str, list[str]]
    categorias: dict[str, list[str]]
    indicadores: list[str]


@dataclass(frozen=True)
class Tamanos:
    """Tamaño de la búsqueda."""

    configuraciones_etapa_1: int = CONFIGURACIONES_ETAPA_1
    poblacion: int = 20
    generaciones: int = 20
    maximo_rejilla: int | None = None
    semilla: int = SEMILLA


def combinaciones_opciones(modelo: str, conjuntos: list[str]) -> list[Hiperparametros]:
    """Todas las combinaciones de conjunto, forma de proyectar y opciones del modelo.

    Args:
        modelo: Nombre del modelo en ESPACIOS.
        conjuntos: Nombres de los conjuntos de variables.

    Returns:
        Una combinación por elemento, en un orden fijo.
    """
    opciones = {"conjunto": conjuntos, "forma": FORMAS, **ESPACIOS[modelo].opciones}
    return [
        dict(zip(opciones, valores, strict=True))
        for valores in itertools.product(*opciones.values())
    ]


def configuraciones_al_azar(
    espacio: bq.Espacio, cantidad: int, semilla: int
) -> list[dict[str, Any]]:
    """Configuraciones numéricas sorteadas de manera uniforme en el espacio de búsqueda.

    Args:
        espacio: Rango de cada hiperparámetro numérico.
        cantidad: Número de configuraciones.
        semilla: Semilla del sorteo (las mismas configuraciones para todas las opciones).

    Returns:
        Las configuraciones decodificadas (enteros redondeados, escala logarítmica aplicada).
    """
    if not espacio:
        return [{}]
    minimo, maximo = bq.limites(espacio)
    posiciones = np.random.default_rng(semilla).uniform(
        minimo, maximo, size=(cantidad, len(minimo))
    )
    return [bq.decodificar(espacio, posicion) for posicion in posiciones]


def calculador(modelo: str, contexto: Contexto) -> Callable[[Hiperparametros], np.ndarray]:
    """Función que entrena y evalúa una combinación completa en las vueltas del contexto."""

    def calcular(hiperparametros: Hiperparametros) -> np.ndarray:
        variables = contexto.conjuntos[hiperparametros["conjunto"]]
        entrada = Entrada(variables, contexto.categorias, contexto.indicadores)
        regresor = {k: v for k, v in hiperparametros.items() if k not in CLAVES_OPCIONES_COMUNES}
        errores: np.ndarray = errores_por_vuelta(
            lambda: crear_modelo(modelo, regresor, entrada, hiperparametros["forma"]),
            contexto.datos,
            variables,
            contexto.origenes,
            error_total_pct,
        )
        return errores

    return calcular


def huella_contexto(contexto: Contexto) -> str:
    """Huella de los datos y las vueltas de la búsqueda (cambia si cambia cualquiera)."""
    variables = sorted({v for lista in contexto.conjuntos.values() for v in lista})
    datos = contexto.datos.reset_index(drop=True)
    particiones = [
        (
            np.flatnonzero(datos["periodo"] <= fila.origen),
            np.flatnonzero(datos["periodo"] == fila.mes_validado),
        )
        for fila in contexto.origenes.itertuples()
    ]
    huella: str = bq.huella_datos(datos[variables], datos["flujo_caja"], particiones)
    return huella


def _busqueda(
    modelo: str,
    contexto: Contexto,
    ruta: Path,
    tecnica: str,
    fijas: Hiperparametros | None = None,
) -> bq.BusquedaReanudable:
    """Búsqueda con registro; `fijas` son las opciones que se agregan a cada combinación."""
    fijas = fijas or {}
    conjunto = fijas.get("conjunto", "todos")
    registro = bq.RegistroBusqueda(ruta, modelo, conjunto, tecnica, huella_contexto(contexto))
    normalizar_modelo = ESPACIOS[modelo].normalizar
    return bq.BusquedaReanudable(
        registro,
        calculador(modelo, contexto),
        normalizar=lambda h: normalizar_modelo({**fijas, **h}),
    )


@dataclass
class ResultadoEtapa1:
    """Opciones ganadoras y error alcanzado por cada combinación de opciones."""

    opciones: Hiperparametros
    tabla: pd.DataFrame


def etapa_opciones(
    modelo: str, contexto: Contexto, carpeta: Path, tamanos: Tamanos | None = None
) -> ResultadoEtapa1:
    """Etapa 1: escoge el conjunto, la forma de proyectar y las opciones del modelo.

    Args:
        modelo: Nombre del modelo en ESPACIOS.
        contexto: Datos y vueltas con que se busca.
        carpeta: Carpeta de los registros.
        tamanos: Número de configuraciones al azar y semilla.

    Returns:
        Las opciones con menor error alcanzado (la primera, si hay empates) y la tabla con el
        error mínimo y la mediana de cada combinación.
    """
    tamanos = tamanos or Tamanos()
    busqueda = _busqueda(modelo, contexto, carpeta / f"{modelo}_etapa1.csv", "etapa1")
    configuraciones = configuraciones_al_azar(
        ESPACIOS[modelo].numeros, tamanos.configuraciones_etapa_1, tamanos.semilla
    )
    filas = []
    for opciones in combinaciones_opciones(modelo, list(contexto.conjuntos)):
        errores = [busqueda.evaluar({**opciones, **numeros}) for numeros in configuraciones]
        filas.append(
            {**opciones, "error_minimo": min(errores), "error_mediana": np.median(errores)}
        )
    tabla = pd.DataFrame(filas)
    mejor = tabla.loc[tabla["error_minimo"].idxmin()]
    claves = [c for c in tabla.columns if c not in ("error_minimo", "error_mediana")]
    return ResultadoEtapa1({clave: _a_python(mejor[clave]) for clave in claves}, tabla)


def _a_python(valor: Any) -> Any:
    """Convierte los valores de numpy de una tabla en valores de Python."""
    return valor.item() if isinstance(valor, np.generic) else valor


def etapa_numeros(
    modelo: str,
    opciones: Hiperparametros,
    contexto: Contexto,
    carpeta: Path,
    tamanos: Tamanos | None = None,
) -> dict[str, bq.ResultadoBusqueda]:
    """Etapa 2: con las opciones fijas, busca los números con rejilla, genético y PSO.

    Args:
        modelo: Nombre del modelo en ESPACIOS.
        opciones: Opciones ganadoras de la etapa 1 (incluye conjunto y forma).
        contexto: Datos y vueltas con que se busca.
        carpeta: Carpeta de los registros (uno por técnica).
        tamanos: Población, generaciones, máximo de la rejilla (None = toda) y semilla.

    Returns:
        El resultado de cada técnica; sus hiperparámetros incluyen las opciones.
    """
    tamanos = tamanos or Tamanos()
    espacio = ESPACIOS[modelo]
    rejilla = espacio.rejilla(opciones)
    if tamanos.maximo_rejilla is not None:
        primeras = itertools.islice(bq.ParameterGrid(rejilla), tamanos.maximo_rejilla)
        rejilla = [{k: [v] for k, v in combinacion.items()} for combinacion in primeras]
    resultados = {}
    for tecnica in TECNICAS:
        busqueda = _busqueda(
            modelo, contexto, carpeta / f"{modelo}_{tecnica}.csv", tecnica, opciones
        )
        if tecnica == "rejilla":
            resultados[tecnica] = bq.busqueda_rejilla(busqueda, rejilla)
        elif tecnica == "genetico":
            configuracion = bq.ConfiguracionGenetico(
                tamano=tamanos.poblacion, ciclos=tamanos.generaciones, semilla=tamanos.semilla
            )
            resultados[tecnica] = bq.algoritmo_genetico(busqueda, espacio.numeros, configuracion)
        else:
            configuracion_pso = bq.ConfiguracionPSO(
                tamano=tamanos.poblacion, ciclos=tamanos.generaciones, semilla=tamanos.semilla
            )
            resultados[tecnica] = bq.pso(busqueda, espacio.numeros, configuracion_pso)
    return resultados
