"""Búsqueda amplia de hiperparámetros con validación anidada (programa para la terminal).

Rondas:
- Rondas 1 a 10 (una por vuelta de la validación): la búsqueda en dos etapas usa solo las
  vueltas internas, anteriores al origen de la vuelta; después, la mejor combinación de cada
  técnica se evalúa en esa vuelta, que la búsqueda no vio.
- Ronda "final": la búsqueda usa las 10 vueltas de la validación, para fijar los
  hiperparámetros definitivos (la prueba sigue reservada).

Cada evaluación se guarda en un registro CSV al terminarla, así que el programa se puede
detener (Ctrl+C) y volver a ejecutar con la misma orden: retoma donde quedó sin repetir trabajo.

Uso (desde la raíz del repositorio):
    PYTHONPATH=src uv run python -m pipelines.training_pipeline.busqueda_anidada \
        --rondas 1 2 3 --procesos 2
"""

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from model.anidada import vueltas_internas
from model.espacios import ESPACIOS, Entrada, crear_modelo
from model.etapas import Contexto, Tamanos, etapa_numeros, etapa_opciones
from model.evaluacion import proyectar_por_vuelta
from model.metricas import metricas_proyeccion

CARPETA_SALIDA = Path("data") / "07_model_output" / "busquedas" / "anidada"
RONDAS = [str(numero) for numero in range(1, 11)] + ["final"]


def cargar_entrada(raiz: Path) -> dict[str, Any]:
    """Entrenamiento, vueltas, conjuntos, categorías de la ficha e indicadores (notebook 04.3).

    Las categorías completas de la ficha están en el tipo de dato de las columnas de categorías.
    """
    carpeta = raiz / "data" / "05_model_input"
    entrenamiento = pd.read_parquet(carpeta / "entrenamiento.parquet")
    return {
        "entrenamiento": entrenamiento,
        "origenes": pd.read_parquet(carpeta / "origenes_validacion.parquet"),
        "conjuntos": json.loads((carpeta / "conjuntos_variables.json").read_text(encoding="utf-8")),
        "categorias": {
            columna: entrenamiento[columna].cat.categories.tolist()
            for columna in entrenamiento.columns
            if isinstance(entrenamiento[columna].dtype, pd.CategoricalDtype)
        },
        "indicadores": [c for c in entrenamiento.columns if entrenamiento[c].dtype == bool],
    }


def contexto_ronda(ronda: str, entrada: dict[str, Any]) -> tuple[Contexto, pd.DataFrame]:
    """Contexto de la búsqueda de una ronda y las vueltas externas que se evalúan después.

    Returns:
        El contexto (datos hasta el origen externo y vueltas internas; en la ronda final,
        todo el entrenamiento y las 10 vueltas) y las filas de la vuelta externa (vacío en la
        ronda final).
    """
    entrenamiento, origenes = entrada["entrenamiento"], entrada["origenes"]
    if ronda == "final":
        datos, internas, externas = entrenamiento, origenes, origenes.iloc[0:0]
    else:
        externas = origenes[origenes["vuelta"] == int(ronda)].reset_index(drop=True)
        origen = pd.Timestamp(externas["origen"].iloc[0])
        datos = entrenamiento[entrenamiento["periodo"] <= origen].reset_index(drop=True)
        internas = vueltas_internas(entrenamiento, origen)
    contexto = Contexto(
        datos, internas, entrada["conjuntos"], entrada["categorias"], entrada["indicadores"]
    )
    return contexto, externas


def evaluar_externa(
    modelo: str,
    hiperparametros: dict[str, Any],
    entrada: dict[str, Any],
    externas: pd.DataFrame,
) -> pd.DataFrame:
    """Proyecta la vuelta externa con una combinación, aprendiendo hasta su origen."""
    variables = entrada["conjuntos"][hiperparametros["conjunto"]]
    regresor = {k: v for k, v in hiperparametros.items() if k not in ("conjunto", "forma")}
    modelo_entrada = Entrada(variables, entrada["categorias"], entrada["indicadores"])
    return proyectar_por_vuelta(
        lambda: crear_modelo(modelo, regresor, modelo_entrada, hiperparametros["forma"]),
        entrada["entrenamiento"],
        variables,
        externas,
    )


def _avisar(texto: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {texto}", flush=True)


def ejecutar_ronda(
    ronda: str, entrada: dict[str, Any], carpeta: Path, tamanos: Tamanos, modelos: list[str]
) -> None:
    """Etapas 1 y 2 de cada modelo en una ronda y evaluación en la vuelta externa."""
    contexto, externas = contexto_ronda(ronda, entrada)
    carpeta_ronda = carpeta / f"ronda_{ronda.zfill(2) if ronda != 'final' else ronda}"
    carpeta_ronda.mkdir(parents=True, exist_ok=True)
    resumen: dict[str, Any] = {"ronda": ronda, "tamanos": asdict(tamanos), "modelos": {}}
    filas_metricas, proyecciones = [], []
    for modelo in modelos:
        inicio = time.monotonic()
        _avisar(f"ronda {ronda} | {modelo} | etapa 1")
        etapa1 = etapa_opciones(modelo, contexto, carpeta_ronda, tamanos)
        etapa1.tabla.to_csv(carpeta_ronda / f"{modelo}_etapa1_tabla.csv", index=False)
        _avisar(f"ronda {ronda} | {modelo} | opciones {etapa1.opciones} | etapa 2")
        tecnicas = etapa_numeros(modelo, etapa1.opciones, contexto, carpeta_ronda, tamanos)
        resumen["modelos"][modelo] = {
            "opciones": etapa1.opciones,
            "tecnicas": {
                tecnica: {
                    "hiperparametros": resultado.hiperparametros,
                    "error_interno": resultado.error_promedio,
                    "evaluaciones": resultado.evaluaciones_registro,
                    "completa": resultado.completa,
                }
                for tecnica, resultado in tecnicas.items()
            },
            "minutos": round((time.monotonic() - inicio) / 60, 1),
        }
        for tecnica, resultado in tecnicas.items():
            if externas.empty:
                continue
            proyeccion = evaluar_externa(modelo, resultado.hiperparametros, entrada, externas)
            proyecciones.append(proyeccion.assign(ronda=ronda, modelo=modelo, tecnica=tecnica))
            for horizonte, grupo in proyeccion.groupby("horizonte"):
                filas_metricas.append(
                    {
                        "ronda": ronda,
                        "modelo": modelo,
                        "tecnica": tecnica,
                        "horizonte": horizonte,
                        "mes_validado": grupo["periodo"].iloc[0],
                        "error_interno": resultado.error_promedio,
                        **metricas_proyeccion(grupo["flujo_caja"], grupo["proyectado"]),
                    }
                )
        _avisar(
            f"ronda {ronda} | {modelo} | terminado en {resumen['modelos'][modelo]['minutos']} min"
        )
        (carpeta_ronda / "resumen.json").write_text(
            json.dumps(resumen, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
    if filas_metricas:
        pd.DataFrame(filas_metricas).to_csv(carpeta_ronda / "metricas_externas.csv", index=False)
        pd.concat(proyecciones, ignore_index=True).to_parquet(
            carpeta_ronda / "proyecciones_externas.parquet", index=False
        )
    _avisar(f"ronda {ronda} | TERMINADA")


def _tamanos(pequena: bool) -> Tamanos:
    """Tamaño completo, o uno pequeño para probar el programa y medir tiempos."""
    if pequena:
        return Tamanos(configuraciones_etapa_1=2, poblacion=4, generaciones=2, maximo_rejilla=4)
    return Tamanos()


def _argumentos(argv: list[str] | None) -> argparse.Namespace:
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("--rondas", nargs="+", default=RONDAS, choices=RONDAS)
    lector.add_argument("--modelos", nargs="+", default=list(ESPACIOS), choices=list(ESPACIOS))
    lector.add_argument("--procesos", type=int, default=1, help="rondas en paralelo")
    lector.add_argument("--pequena", action="store_true", help="búsqueda pequeña de prueba")
    lector.add_argument("--raiz", type=Path, default=Path.cwd())
    return lector.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Ejecuta las rondas pedidas, en uno o varios procesos."""
    argumentos = _argumentos(argv)
    carpeta = argumentos.raiz / CARPETA_SALIDA
    if argumentos.pequena:
        carpeta = carpeta.with_name("anidada_pequena")
    if argumentos.procesos > 1 and len(argumentos.rondas) > 1:
        grupos = [argumentos.rondas[i :: argumentos.procesos] for i in range(argumentos.procesos)]
        base = [sys.executable, "-m", "pipelines.training_pipeline.busqueda_anidada"]
        extra = ["--modelos", *argumentos.modelos, "--raiz", str(argumentos.raiz)]
        extra += ["--pequena"] if argumentos.pequena else []
        procesos = [
            subprocess.Popen([*base, "--rondas", *grupo, *extra], env=os.environ.copy())  # noqa: S603
            for grupo in grupos
            if grupo
        ]
        codigos = [proceso.wait() for proceso in procesos]
        if any(codigos):
            raise SystemExit(f"Algún proceso terminó con error: {codigos}")
        return
    entrada = cargar_entrada(argumentos.raiz)
    for ronda in argumentos.rondas:
        ejecutar_ronda(ronda, entrada, carpeta, _tamanos(argumentos.pequena), argumentos.modelos)


if __name__ == "__main__":  # pragma: no cover
    main()
