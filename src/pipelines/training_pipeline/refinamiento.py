"""Refinamiento de los hiperparámetros del modelo seleccionado (programa para la terminal).

El modelo seleccionado en el notebook 05.3 es el boosting ajustado con algoritmo genético en la
ronda final de la búsqueda anidada. Aquí se buscan sus hiperparámetros numéricos en un rango
cercano al ganador, con las mismas opciones (conjunto, forma de proyectar y pérdida) y con las
mismas 10 vueltas de la validación de la ronda final; la prueba no se usa.

Pasos (cada uno con su registro CSV):
1. original: se evalúa otra vez la configuración ganadora de la ronda final (comprobación de que
   se reproduce y punto de comparación);
2. rejilla_fina: rejilla de 300 combinaciones alrededor del ganador;
3. genetico y pso: algoritmo genético y enjambre de partículas, 50 individuos o partículas
   durante 50 generaciones o iteraciones, en el mismo rango.

Regla para escoger (fijada antes de correrlo): entre todas las evaluaciones de los cuatro pasos
gana la de menor error del total; si hay empate, la de menos árboles; así, si ninguna mejora a
la original, se conserva la original. El error de validación del refinado es optimista, porque
se escoge con las mismas vueltas con que se mide.

Cada evaluación se guarda al terminarla, así que el programa se puede detener (Ctrl+C) y volver a
ejecutar con la misma orden: retoma donde quedó sin repetir trabajo.

Uso (desde la raíz del repositorio):
    PYTHONPATH=src uv run python -m pipelines.training_pipeline.refinamiento [--pequena]
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from model import busqueda as bq
from model.espacios import ESPACIOS, Hiperparametros
from model.etapas import Contexto, calculador, huella_contexto
from pipelines.training_pipeline.busqueda_anidada import (
    CARPETA_SALIDA as CARPETA_ANIDADA,
)
from pipelines.training_pipeline.busqueda_anidada import (
    cargar_entrada,
    contexto_ronda,
)

MODELO = "boosting"
TECNICA_SELECCIONADA = "genetico"
CARPETA_SALIDA = Path("data") / "07_model_output" / "busquedas" / "refinamiento"
OPCIONES = ["conjunto", "forma", "perdida"]
PASOS = ["original", "rejilla_fina", "genetico", "pso"]
TOLERANCIA_EMPATE = 1e-9
SEMILLA = 42

ESPACIO_REFINADO: bq.Espacio = [
    ("arboles", 230, 910, "entero"),
    ("tasa", math.log10(0.005), math.log10(0.0152), "log10"),
    ("profundidad", 3, 5, "entero"),
    ("fraccion_filas", 0.6, 0.9, "real"),
]
REJILLA_FINA: dict[str, list[Any]] = {
    "arboles": [230, 340, 456, 610, 910],
    "tasa": [0.005, 0.0062, 0.007585, 0.0107, 0.0152],
    "profundidad": [3, 4, 5],
    "fraccion_filas": [0.6, 0.7, 0.8, 0.9],
}
REGLA = (
    "Gana la evaluación de menor error del total entre los cuatro pasos; si hay empate "
    f"(diferencia menor que {TOLERANCIA_EMPATE}), la de menos árboles y después la del paso "
    "anterior en el orden original, rejilla_fina, genetico, pso."
)


@dataclass(frozen=True)
class TamanosRefinamiento:
    """Tamaño del refinamiento."""

    poblacion: int = 50
    generaciones: int = 50
    maximo_rejilla: int | None = None
    semilla: int = SEMILLA


def leer_seleccionado(raiz: Path) -> Hiperparametros:
    """Hiperparámetros del modelo seleccionado, leídos del resumen de la ronda final.

    Returns:
        Opciones y números del boosting ajustado con algoritmo genético en la ronda final.
    """
    ruta = raiz / CARPETA_ANIDADA / "ronda_final" / "resumen.json"
    resumen = json.loads(ruta.read_text(encoding="utf-8"))
    tecnica = resumen["modelos"][MODELO]["tecnicas"][TECNICA_SELECCIONADA]
    hiperparametros: Hiperparametros = tecnica["hiperparametros"]
    return hiperparametros


def separar(hiperparametros: Hiperparametros) -> tuple[Hiperparametros, Hiperparametros]:
    """Separa las opciones fijas (conjunto, forma y pérdida) de los números que se refinan.

    Raises:
        ValueError: Si los números no son exactamente los del espacio refinado o si alguno
            queda fuera de su rango.
    """
    opciones = {clave: hiperparametros[clave] for clave in OPCIONES}
    numeros = {k: v for k, v in hiperparametros.items() if k not in OPCIONES}
    nombres = [nombre for nombre, _, _, _ in ESPACIO_REFINADO]
    if sorted(numeros) != sorted(nombres):
        raise ValueError(f"Los números {sorted(numeros)} no coinciden con {sorted(nombres)}")
    for nombre, minimo, maximo, escala in ESPACIO_REFINADO:
        valor = math.log10(numeros[nombre]) if escala == "log10" else numeros[nombre]
        if not minimo <= valor <= maximo:
            raise ValueError(f"{nombre} = {numeros[nombre]} queda fuera del rango refinado")
    return opciones, numeros


def crear_busqueda(
    contexto: Contexto, carpeta: Path, paso: str, opciones: Hiperparametros
) -> bq.BusquedaReanudable:
    """Búsqueda con su propio registro; las opciones fijas se agregan a cada combinación."""
    registro = bq.RegistroBusqueda(
        carpeta / f"{MODELO}_{paso}.csv",
        MODELO,
        opciones["conjunto"],
        paso,
        huella_contexto(contexto),
    )
    normalizar = ESPACIOS[MODELO].normalizar
    return bq.BusquedaReanudable(
        registro,
        calculador(MODELO, contexto),
        normalizar=lambda h: normalizar({**opciones, **h}),
    )


def escoger(registros: dict[str, bq.RegistroBusqueda]) -> dict[str, Any]:
    """Aplica la regla fijada (ver REGLA) a todas las evaluaciones de los registros.

    Args:
        registros: Registro de cada paso, con nombres de PASOS.

    Returns:
        Hiperparámetros, error del total y paso de la evaluación ganadora.

    Raises:
        ValueError: Si no hay ninguna evaluación.
    """
    candidatos = [
        (ev.error_promedio, ev.hiperparametros["arboles"], PASOS.index(paso), ev)
        for paso, registro in registros.items()
        for ev in registro.evaluaciones.values()
    ]
    if not candidatos:
        raise ValueError("No hay evaluaciones para escoger")
    menor = min(error for error, _, _, _ in candidatos)
    empatados = [c for c in candidatos if c[0] - menor < TOLERANCIA_EMPATE]
    error, _, orden, evaluacion = min(empatados, key=lambda c: (c[1], c[2]))
    return {
        "hiperparametros": evaluacion.hiperparametros,
        "error_total_pct": error,
        "paso": PASOS[orden],
    }


def _avisar(texto: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {texto}", flush=True)


def _resultado_json(resultado: bq.ResultadoBusqueda) -> dict[str, Any]:
    return {
        "hiperparametros": resultado.hiperparametros,
        "error_total_pct": resultado.error_promedio,
        "evaluaciones": resultado.evaluaciones_registro,
        "evaluaciones_nuevas": resultado.evaluaciones_nuevas,
        "completa": resultado.completa,
    }


def refinar(
    contexto: Contexto,
    seleccionado: Hiperparametros,
    carpeta: Path,
    tamanos: TamanosRefinamiento,
) -> dict[str, Any]:
    """Ejecuta los cuatro pasos, aplica la regla y guarda el resumen.

    Args:
        contexto: Datos y vueltas de la ronda final (todo el entrenamiento y las 10 vueltas).
        seleccionado: Hiperparámetros del modelo seleccionado (opciones y números).
        carpeta: Carpeta de los registros y del resumen.
        tamanos: Población, generaciones, máximo de la rejilla (None = toda) y semilla.

    Returns:
        El resumen que también se escribe en `resumen.json`.
    """
    opciones, numeros = separar(seleccionado)
    carpeta.mkdir(parents=True, exist_ok=True)
    busquedas = {paso: crear_busqueda(contexto, carpeta, paso, opciones) for paso in PASOS}
    rejilla: dict[str, list[Any]] | list[dict[str, list[Any]]] = REJILLA_FINA
    if tamanos.maximo_rejilla is not None:
        primeras = list(bq.ParameterGrid(REJILLA_FINA))[: tamanos.maximo_rejilla]
        rejilla = [{k: [v] for k, v in combinacion.items()} for combinacion in primeras]
    resumen: dict[str, Any] = {
        "modelo": MODELO,
        "tecnica_seleccionada": TECNICA_SELECCIONADA,
        "opciones": opciones,
        "huella_datos": huella_contexto(contexto),
        "espacio": ESPACIO_REFINADO,
        "rejilla": REJILLA_FINA,
        "tamanos": asdict(tamanos),
        "regla": REGLA,
        "pasos": {},
    }
    for paso in PASOS:
        inicio = time.monotonic()
        _avisar(f"refinamiento | {paso}")
        busqueda = busquedas[paso]
        if paso == "original":
            error = busqueda.evaluar(numeros)
            resultado = bq.ResultadoBusqueda(
                hiperparametros=busqueda.preparar(numeros),
                error_promedio=error,
                evolucion=[error],
                evaluaciones_nuevas=busqueda.evaluaciones_nuevas,
                evaluaciones_registro=len(busqueda.registro),
                completa=True,
            )
        elif paso == "rejilla_fina":
            resultado = bq.busqueda_rejilla(busqueda, rejilla)
        elif paso == "genetico":
            configuracion = bq.ConfiguracionGenetico(
                tamano=tamanos.poblacion, ciclos=tamanos.generaciones, semilla=tamanos.semilla
            )
            resultado = bq.algoritmo_genetico(busqueda, ESPACIO_REFINADO, configuracion)
        else:
            configuracion_pso = bq.ConfiguracionPSO(
                tamano=tamanos.poblacion, ciclos=tamanos.generaciones, semilla=tamanos.semilla
            )
            resultado = bq.pso(busqueda, ESPACIO_REFINADO, configuracion_pso)
        resumen["pasos"][paso] = {
            **_resultado_json(resultado),
            "minutos": round((time.monotonic() - inicio) / 60, 1),
        }
        _avisar(
            f"refinamiento | {paso} | error {resultado.error_promedio:.4f} % | "
            f"{resumen['pasos'][paso]['minutos']} min"
        )
        (carpeta / "resumen.json").write_text(
            json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    escogido = escoger({paso: busqueda.registro for paso, busqueda in busquedas.items()})
    escogido["mejora_puntos"] = (
        resumen["pasos"]["original"]["error_total_pct"] - (escogido["error_total_pct"])
    )
    resumen["escogido"] = escogido
    (carpeta / "resumen.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _avisar(f"refinamiento | TERMINADO | escogido {escogido}")
    return resumen


def _argumentos(argv: list[str] | None) -> argparse.Namespace:
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("--pequena", action="store_true", help="refinamiento pequeño de prueba")
    lector.add_argument("--raiz", type=Path, default=Path.cwd())
    return lector.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Refina el modelo seleccionado con las vueltas de la ronda final."""
    argumentos = _argumentos(argv)
    carpeta = argumentos.raiz / CARPETA_SALIDA
    tamanos = TamanosRefinamiento()
    if argumentos.pequena:
        carpeta = carpeta.with_name("refinamiento_pequeno")
        tamanos = TamanosRefinamiento(poblacion=4, generaciones=2, maximo_rejilla=4)
    entrada = cargar_entrada(argumentos.raiz)
    contexto, _ = contexto_ronda("final", entrada)
    refinar(contexto, leer_seleccionado(argumentos.raiz), carpeta, tamanos)


if __name__ == "__main__":  # pragma: no cover
    main()
