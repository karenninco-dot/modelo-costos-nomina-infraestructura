"""Búsqueda de hiperparámetros que se puede interrumpir y retomar.

Cada combinación de hiperparámetros se evalúa en todas las vueltas de validación y su resultado
se escribe en un registro (archivo CSV) apenas termina. Antes de evaluar una combinación se busca
en el registro: si ya está, se usa el resultado guardado sin volver a entrenar. Así una búsqueda
detenida (por el usuario, por un límite de tiempo o por un corte) se retoma sin repetir trabajo,
y en cualquier momento se puede consultar la mejor combinación encontrada.

El algoritmo genético y la optimización por enjambre de partículas (PSO) usan una semilla fija:
con los mismos resultados guardados repiten exactamente el mismo recorrido, por lo que al
retomarlos pasan rápido por las combinaciones ya evaluadas y continúan donde quedaron.

Cada evaluación lleva la huella de los datos con que se calculó; si los datos cambian, las
evaluaciones anteriores no se reutilizan.
"""

import csv
import hashlib
import json
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import ParameterGrid, cross_val_score

COLUMNAS_REGISTRO = [
    "modelo",
    "conjunto",
    "tecnica",
    "huella_datos",
    "hiperparametros",
    "error_promedio",
    "errores",
    "segundos",
    "fecha_hora",
]
LONGITUD_HUELLA = 12

Espacio = list[tuple[str, float, float, str]]
Particiones = list[tuple[np.ndarray, np.ndarray]]


class TiempoAgotado(Exception):
    """Se alcanzó el límite de tiempo antes de empezar una evaluación nueva."""


def _a_json(valor: Any) -> Any:
    """Convierte los números de numpy a números de Python para escribirlos en JSON."""
    if isinstance(valor, np.generic):
        return valor.item()
    raise TypeError(f"Valor no convertible a JSON: {valor!r}")


def clave_hiperparametros(hiperparametros: dict[str, Any]) -> str:
    """Escribe los hiperparámetros como texto JSON con las claves en orden alfabético.

    Args:
        hiperparametros: Hiperparámetros de una combinación.

    Returns:
        Texto que identifica la combinación (las tuplas quedan como listas).
    """
    return json.dumps(hiperparametros, sort_keys=True, default=_a_json)


def huella_datos(x: pd.DataFrame, y: pd.Series, particiones: Particiones) -> str:
    """Calcula un código corto que cambia si cambian las variables, el objetivo o las vueltas.

    Args:
        x: Variables de entrada (solo las del conjunto que se evalúa).
        y: Flujo de caja real.
        particiones: Índices de aprendizaje y de validación de cada vuelta.

    Returns:
        Los primeros caracteres del resumen SHA-256 de los datos.
    """
    resumen = hashlib.sha256()
    resumen.update(json.dumps(list(x.columns)).encode())
    resumen.update(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes())
    resumen.update(pd.util.hash_pandas_object(y, index=True).to_numpy().tobytes())
    for aprendizaje, validacion in particiones:
        resumen.update(np.asarray(aprendizaje, dtype=np.int64).tobytes() + b"|")
        resumen.update(np.asarray(validacion, dtype=np.int64).tobytes() + b"#")
    return resumen.hexdigest()[:LONGITUD_HUELLA]


def errores_validacion(
    modelo: Any,
    x: pd.DataFrame,
    y: pd.Series,
    particiones: Particiones,
    metrica: Callable[[Any, Any], float],
) -> np.ndarray:
    """Entrena y evalúa un modelo en cada vuelta de validación, con todos los núcleos.

    Args:
        modelo: Modelo de scikit-learn sin ajustar (con su preprocesamiento).
        x: Variables de entrada.
        y: Flujo de caja real.
        particiones: Índices de aprendizaje y de validación de cada vuelta.
        metrica: Error de una vuelta (menor es mejor), con argumentos (real, proyectado).

    Returns:
        El error de cada vuelta, en el orden de las particiones.
    """
    puntaje = make_scorer(metrica, greater_is_better=False)
    return np.asarray(
        -cross_val_score(modelo, x, y, scoring=puntaje, cv=particiones, n_jobs=-1),
        dtype=float,
    )


@dataclass
class Evaluacion:
    """Resultado guardado de una combinación."""

    hiperparametros: dict[str, Any]
    errores: np.ndarray
    error_promedio: float


class RegistroBusqueda:
    """Registro en CSV de las evaluaciones de un modelo, un conjunto y una técnica."""

    def __init__(self, ruta: Path, modelo: str, conjunto: str, tecnica: str, huella: str) -> None:
        """Lee las evaluaciones ya guardadas con la misma huella de datos.

        Args:
            ruta: Archivo CSV del registro (se crea al guardar la primera evaluación).
            modelo: Nombre del modelo.
            conjunto: Nombre del conjunto de variables.
            tecnica: Técnica de búsqueda (rejilla, genetico, pso u otra).
            huella: Huella de los datos (ver `huella_datos`).
        """
        self.ruta = Path(ruta)
        self.modelo, self.conjunto, self.tecnica, self.huella = modelo, conjunto, tecnica, huella
        self.evaluaciones: dict[str, Evaluacion] = {}
        self.lineas_ignoradas = 0
        self.lineas_danadas = 0
        if self.ruta.exists():
            self._leer()

    def _leer(self) -> None:
        """Carga las líneas válidas del archivo y cuenta las ignoradas y las dañadas."""
        with self.ruta.open(newline="", encoding="utf-8") as archivo:
            for fila in csv.DictReader(archivo):
                try:
                    errores = np.array(json.loads(fila["errores"]), dtype=float)
                    hiperparametros = json.loads(fila["hiperparametros"])
                except (TypeError, ValueError, KeyError):
                    self.lineas_danadas += 1
                    continue
                propia = (fila["modelo"], fila["conjunto"], fila["tecnica"], fila["huella_datos"])
                if propia != (self.modelo, self.conjunto, self.tecnica, self.huella):
                    self.lineas_ignoradas += 1
                    continue
                self.evaluaciones[fila["hiperparametros"]] = Evaluacion(
                    hiperparametros, errores, float(errores.mean())
                )

    def __len__(self) -> int:
        """Número de combinaciones distintas guardadas."""
        return len(self.evaluaciones)

    def buscar(self, hiperparametros: dict[str, Any]) -> Evaluacion | None:
        """Devuelve la evaluación guardada de una combinación, o None si no está."""
        return self.evaluaciones.get(clave_hiperparametros(hiperparametros))

    def guardar(
        self, hiperparametros: dict[str, Any], errores: np.ndarray, segundos: float
    ) -> Evaluacion:
        """Agrega una línea al archivo con la evaluación de una combinación.

        Args:
            hiperparametros: Hiperparámetros de la combinación.
            errores: Error de cada vuelta de validación.
            segundos: Tiempo que tomó la evaluación.

        Returns:
            La evaluación guardada.
        """
        clave = clave_hiperparametros(hiperparametros)
        errores = np.asarray(errores, dtype=float)
        evaluacion = Evaluacion(json.loads(clave), errores, float(errores.mean()))
        nuevo = not self.ruta.exists() or self.ruta.stat().st_size == 0
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        with self.ruta.open("a", newline="", encoding="utf-8") as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS_REGISTRO)
            if nuevo:
                escritor.writeheader()
            escritor.writerow(
                {
                    "modelo": self.modelo,
                    "conjunto": self.conjunto,
                    "tecnica": self.tecnica,
                    "huella_datos": self.huella,
                    "hiperparametros": clave,
                    "error_promedio": repr(evaluacion.error_promedio),
                    "errores": json.dumps(errores.tolist()),
                    "segundos": round(segundos, 1),
                    "fecha_hora": datetime.now().isoformat(timespec="seconds"),
                }
            )
        self.evaluaciones[clave] = evaluacion
        return evaluacion

    def mejor(self) -> Evaluacion:
        """Devuelve la combinación con menor error promedio entre las guardadas.

        Raises:
            ValueError: Si todavía no hay evaluaciones.
        """
        if not self.evaluaciones:
            raise ValueError(f"El registro {self.ruta} no tiene evaluaciones con esta huella")
        return min(self.evaluaciones.values(), key=lambda evaluacion: evaluacion.error_promedio)

    def tabla(self) -> pd.DataFrame:
        """Tabla de las evaluaciones guardadas, de menor a mayor error promedio."""
        return pd.DataFrame(
            [
                {
                    "hiperparametros": clave,
                    "error_promedio": evaluacion.error_promedio,
                    "desviacion": float(evaluacion.errores.std(ddof=1))
                    if len(evaluacion.errores) > 1
                    else float("nan"),
                }
                for clave, evaluacion in self.evaluaciones.items()
            ],
            columns=["hiperparametros", "error_promedio", "desviacion"],
        ).sort_values("error_promedio", ignore_index=True)


class BusquedaReanudable:
    """Evalúa combinaciones usando el registro y respetando un límite de tiempo opcional."""

    def __init__(
        self,
        registro: RegistroBusqueda,
        calcular_errores: Callable[[dict[str, Any]], np.ndarray],
        limite_segundos: float | None = None,
        normalizar: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        """Prepara la búsqueda.

        Args:
            registro: Registro donde se buscan y se guardan las evaluaciones.
            calcular_errores: Entrena y evalúa una combinación; devuelve el error de cada vuelta.
            limite_segundos: Tiempo máximo para empezar evaluaciones nuevas (None = sin límite).
            normalizar: Quita los hiperparámetros que no aplican antes de buscar o evaluar, para
                que dos combinaciones que dan el mismo modelo se evalúen una sola vez.
        """
        self.registro = registro
        self.calcular_errores = calcular_errores
        self.limite_segundos = limite_segundos
        self.normalizar = normalizar
        self.inicio = time.monotonic()
        self.evaluaciones_nuevas = 0

    def preparar(self, hiperparametros: dict[str, Any]) -> dict[str, Any]:
        """Hiperparámetros normalizados (sin cambios si no hay normalizador)."""
        return self.normalizar(hiperparametros) if self.normalizar else dict(hiperparametros)

    def evaluar(self, hiperparametros: dict[str, Any]) -> float:
        """Devuelve el error promedio de una combinación (guardado o calculado ahora).

        Raises:
            TiempoAgotado: Si hay que calcular una combinación nueva y ya pasó el límite.
        """
        hiperparametros = self.preparar(hiperparametros)
        guardada = self.registro.buscar(hiperparametros)
        if guardada is not None:
            return guardada.error_promedio
        if (
            self.limite_segundos is not None
            and time.monotonic() - self.inicio >= self.limite_segundos
        ):
            raise TiempoAgotado
        comienzo = time.monotonic()
        errores = self.calcular_errores(hiperparametros)
        evaluacion = self.registro.guardar(hiperparametros, errores, time.monotonic() - comienzo)
        self.evaluaciones_nuevas += 1
        return evaluacion.error_promedio


@dataclass
class ResultadoBusqueda:
    """Resultado de una técnica de búsqueda."""

    hiperparametros: dict[str, Any]
    error_promedio: float
    evolucion: list[float]
    evaluaciones_nuevas: int
    evaluaciones_registro: int
    completa: bool


def _resultado(
    busqueda: BusquedaReanudable,
    evolucion: list[float],
    mejor: dict[str, Any] | None = None,
) -> ResultadoBusqueda:
    """Arma el resultado; si la búsqueda no terminó, toma la mejor del registro."""
    if mejor is None:
        guardada = busqueda.registro.mejor()
        hiperparametros, error = guardada.hiperparametros, guardada.error_promedio
    else:
        hiperparametros = json.loads(clave_hiperparametros(busqueda.preparar(mejor)))
        error = busqueda.evaluar(mejor)
    return ResultadoBusqueda(
        hiperparametros=hiperparametros,
        error_promedio=error,
        evolucion=evolucion,
        evaluaciones_nuevas=busqueda.evaluaciones_nuevas,
        evaluaciones_registro=len(busqueda.registro),
        completa=mejor is not None,
    )


def busqueda_rejilla(
    busqueda: BusquedaReanudable,
    rejilla: dict[str, list[Any]] | list[dict[str, list[Any]]],
) -> ResultadoBusqueda:
    """Evalúa todas las combinaciones de la rejilla en el mismo orden de GridSearchCV.

    Args:
        busqueda: Búsqueda con su registro.
        rejilla: Valores de cada hiperparámetro, o una lista de rejillas (como en ParameterGrid).

    Returns:
        La combinación con menor error promedio (la primera, si hay empates) y la evolución
        del mejor error después de cada combinación.
    """
    mejor: dict[str, Any] | None = None
    menor = float("inf")
    evolucion: list[float] = []
    try:
        for combinacion in ParameterGrid(rejilla):
            error = busqueda.evaluar(dict(combinacion))
            if error < menor:
                mejor, menor = busqueda.preparar(dict(combinacion)), error
            evolucion.append(menor)
    except TiempoAgotado:
        return _resultado(busqueda, evolucion)
    return _resultado(busqueda, evolucion, mejor)


def decodificar(espacio: Espacio, posicion: Iterable[float]) -> dict[str, Any]:
    """Convierte una posición del espacio de búsqueda en hiperparámetros.

    Args:
        espacio: Lista de (nombre, mínimo, máximo, escala); la escala es "entero" (se redondea),
            "real" (se redondea a 6 decimales) o "log10" (la posición es el exponente y el valor
            se redondea a 6 decimales).
        posicion: Valor de cada dimensión.

    Returns:
        Hiperparámetros con su nombre.

    Raises:
        ValueError: Si una escala no es "entero", "real" ni "log10".
    """
    valores: dict[str, Any] = {}
    for (nombre, _, _, escala), valor in zip(espacio, posicion, strict=True):
        if escala == "entero":
            valores[nombre] = int(np.rint(valor))
        elif escala == "real":
            valores[nombre] = float(round(valor, 6))
        elif escala == "log10":
            valores[nombre] = float(round(10**valor, 6))
        else:
            raise ValueError(f"Escala desconocida: {escala}")
    return valores


def limites(espacio: Espacio) -> tuple[np.ndarray, np.ndarray]:
    """Mínimos y máximos de cada dimensión del espacio de búsqueda."""
    return (
        np.array([minimo for _, minimo, _, _ in espacio], dtype=float),
        np.array([maximo for _, _, maximo, _ in espacio], dtype=float),
    )


@dataclass
class ConfiguracionGenetico:
    """Parámetros del algoritmo genético."""

    tamano: int = 8
    ciclos: int = 6
    elite: int = 2
    prob_mutacion: float = 0.3
    semilla: int = 42


def _hijo(
    rng: np.random.Generator,
    poblacion: np.ndarray,
    aptitud: np.ndarray,
    configuracion: ConfiguracionGenetico,
    rango: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Crea un individuo: dos padres por torneo, cruce aritmético y mutación gaussiana."""
    minimo, maximo = rango
    padres = []
    for _ in range(2):
        competidores = rng.choice(configuracion.tamano, size=2, replace=False)
        padres.append(poblacion[competidores[np.argmin(aptitud[competidores])]])
    peso = rng.uniform(size=len(minimo))
    hijo = peso * padres[0] + (1 - peso) * padres[1]
    mutar = rng.uniform(size=len(minimo)) < configuracion.prob_mutacion
    hijo = hijo + mutar * rng.normal(0, 0.1 * (maximo - minimo))
    return np.asarray(np.clip(hijo, minimo, maximo))


def algoritmo_genetico(
    busqueda: BusquedaReanudable,
    espacio: Espacio,
    configuracion: ConfiguracionGenetico | None = None,
) -> ResultadoBusqueda:
    """Algoritmo genético con elitismo, selección por torneo, cruce aritmético y mutación.

    Args:
        busqueda: Búsqueda con su registro.
        espacio: Rango de cada hiperparámetro (ver `decodificar`).
        configuracion: Tamaño de la población, generaciones, élite, mutación y semilla.

    Returns:
        La mejor combinación de la última generación y la evolución del mejor error.
    """
    configuracion = configuracion or ConfiguracionGenetico()
    rng = np.random.default_rng(configuracion.semilla)
    minimo, maximo = limites(espacio)
    evolucion: list[float] = []

    def aptitudes(individuos: np.ndarray) -> np.ndarray:
        return np.array([busqueda.evaluar(decodificar(espacio, i)) for i in individuos])

    try:
        poblacion = rng.uniform(minimo, maximo, size=(configuracion.tamano, len(minimo)))
        aptitud = aptitudes(poblacion)
        evolucion.append(float(aptitud.min()))
        for _ in range(configuracion.ciclos - 1):
            orden = np.argsort(aptitud)
            nueva = [poblacion[i] for i in orden[: configuracion.elite]]
            while len(nueva) < configuracion.tamano:
                nueva.append(_hijo(rng, poblacion, aptitud, configuracion, (minimo, maximo)))
            poblacion = np.array(nueva)
            aptitud = aptitudes(poblacion)
            evolucion.append(min(evolucion[-1], float(aptitud.min())))
    except TiempoAgotado:
        return _resultado(busqueda, evolucion)
    return _resultado(busqueda, evolucion, decodificar(espacio, poblacion[np.argmin(aptitud)]))


@dataclass
class ConfiguracionPSO:
    """Parámetros de la optimización por enjambre de partículas."""

    tamano: int = 8
    ciclos: int = 6
    inercia: float = 0.7
    atraccion_propia: float = 1.5
    atraccion_enjambre: float = 1.5
    semilla: int = 42


@dataclass
class _Enjambre:
    """Estado del enjambre durante la búsqueda."""

    posiciones: np.ndarray
    velocidades: np.ndarray
    mejores_propias: np.ndarray
    aptitud_propia: np.ndarray
    mejor_enjambre: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.mejor_enjambre = self.mejores_propias[np.argmin(self.aptitud_propia)].copy()


def _mover(
    rng: np.random.Generator,
    enjambre: _Enjambre,
    configuracion: ConfiguracionPSO,
    rango: tuple[np.ndarray, np.ndarray],
) -> None:
    """Actualiza velocidades y posiciones hacia la mejor posición propia y la del enjambre."""
    azar_propio = rng.uniform(size=enjambre.posiciones.shape)
    azar_enjambre = rng.uniform(size=enjambre.posiciones.shape)
    enjambre.velocidades = (
        configuracion.inercia * enjambre.velocidades
        + configuracion.atraccion_propia
        * azar_propio
        * (enjambre.mejores_propias - enjambre.posiciones)
        + configuracion.atraccion_enjambre
        * azar_enjambre
        * (enjambre.mejor_enjambre - enjambre.posiciones)
    )
    enjambre.posiciones = np.clip(enjambre.posiciones + enjambre.velocidades, *rango)


def pso(
    busqueda: BusquedaReanudable,
    espacio: Espacio,
    configuracion: ConfiguracionPSO | None = None,
) -> ResultadoBusqueda:
    """Optimización por enjambre de partículas (PSO).

    Args:
        busqueda: Búsqueda con su registro.
        espacio: Rango de cada hiperparámetro (ver `decodificar`).
        configuracion: Partículas, iteraciones, inercia, coeficientes de atracción y semilla.

    Returns:
        La mejor posición encontrada por el enjambre y la evolución del mejor error.
    """
    configuracion = configuracion or ConfiguracionPSO()
    rng = np.random.default_rng(configuracion.semilla)
    rango = limites(espacio)
    evolucion: list[float] = []

    def aptitudes(particulas: np.ndarray) -> np.ndarray:
        return np.array([busqueda.evaluar(decodificar(espacio, p)) for p in particulas])

    try:
        posiciones = rng.uniform(*rango, size=(configuracion.tamano, len(rango[0])))
        aptitud = aptitudes(posiciones)
        enjambre = _Enjambre(
            posiciones, np.zeros_like(posiciones), posiciones.copy(), aptitud.copy()
        )
        evolucion.append(float(aptitud.min()))
        for _ in range(configuracion.ciclos - 1):
            _mover(rng, enjambre, configuracion, rango)
            aptitud = aptitudes(enjambre.posiciones)
            mejora = aptitud < enjambre.aptitud_propia
            enjambre.mejores_propias[mejora] = enjambre.posiciones[mejora]
            enjambre.aptitud_propia[mejora] = aptitud[mejora]
            enjambre.mejor_enjambre = enjambre.mejores_propias[
                np.argmin(enjambre.aptitud_propia)
            ].copy()
            evolucion.append(float(enjambre.aptitud_propia.min()))
    except TiempoAgotado:
        return _resultado(busqueda, evolucion)
    return _resultado(busqueda, evolucion, decodificar(espacio, enjambre.mejor_enjambre))
