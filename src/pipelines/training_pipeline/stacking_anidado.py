"""Stacking de los modelos ajustados en cada ronda de la validación anidada (programa).

En cada ronda (1 a 10) entran los 6 modelos con la técnica de menor error interno de esa ronda
(registro `resumen.json` de la búsqueda anidada):
1. Cada modelo proyecta las vueltas internas de la ronda, aprendiendo hasta el origen de cada
   una (los mismos datos que vio la búsqueda).
2. Con esas proyecciones se calculan los pesos no negativos del combinador.
3. El stacking proyecta la vuelta externa combinando las proyecciones externas de los modelos,
   que ya guardó la búsqueda (`proyecciones_externas.parquet`), con esos pesos.

En la ronda "final" se calculan los pesos con las 10 vueltas (para el modelo definitivo); no
tiene vuelta externa.

Las proyecciones internas de cada modelo se guardan al terminarlas, así que el programa se puede
detener (Ctrl+C) y volver a ejecutar con la misma orden: retoma sin repetir trabajo.

Uso (desde la raíz del repositorio, después de la búsqueda anidada):
    PYTHONPATH=src uv run python -m pipelines.training_pipeline.stacking_anidado
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from model.metricas import metricas_proyeccion
from model.stacking import LLAVE, ModeloBase, ajustar_pesos, combinar, escoger_tecnicas
from model.stacking import proyectar_modelo as proyectar_base
from pipelines.training_pipeline.busqueda_anidada import (
    CARPETA_SALIDA,
    RONDAS,
    cargar_entrada,
    contexto_ronda,
)

PREFIJO = "stacking"
NOMBRE = "stacking"
TECNICA = "pesos_no_negativos"


def _avisar(texto: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {texto}", flush=True)


def carpeta_de_ronda(carpeta: Path, ronda: str) -> Path:
    """Carpeta de una ronda de la búsqueda anidada."""
    return carpeta / f"ronda_{ronda.zfill(2) if ronda != 'final' else ronda}"


def proyecciones_internas(
    modelos: list[ModeloBase], entrada: dict[str, Any], ronda: str, carpeta_ronda: Path
) -> pd.DataFrame:
    """Proyección de cada modelo en las vueltas internas de la ronda, una columna por modelo.

    Cada modelo se guarda en su archivo al terminar; si ya existe, se lee en lugar de calcularlo.
    """
    contexto, _ = contexto_ronda(ronda, entrada)
    tabla: pd.DataFrame | None = None
    for base in modelos:
        archivo = carpeta_ronda / f"{PREFIJO}_internas_{base.modelo}_{base.tecnica}.parquet"
        if archivo.exists():
            proyeccion = pd.read_parquet(archivo)
        else:
            _avisar(f"ronda {ronda} | {base.modelo} ({base.tecnica}) | vueltas internas")
            proyeccion = proyectar_base(base, contexto.datos, contexto.origenes, entrada)
            proyeccion.to_parquet(archivo, index=False)
        columna = proyeccion[[*LLAVE, "proyectado"]].rename(columns={"proyectado": base.modelo})
        if tabla is None:
            tabla = proyeccion[[*LLAVE, "flujo_caja"]]
        tabla = tabla.merge(columna, on=LLAVE, how="inner", validate="1:1")
    if tabla is None:
        raise ValueError("Se necesita al menos un modelo")
    return tabla


def proyecciones_externas(modelos: list[ModeloBase], carpeta_ronda: Path) -> pd.DataFrame:
    """Proyecciones de la vuelta externa que guardó la búsqueda, una columna por modelo."""
    guardadas = pd.read_parquet(carpeta_ronda / "proyecciones_externas.parquet")
    tabla: pd.DataFrame | None = None
    for base in modelos:
        filas = guardadas[
            (guardadas["modelo"] == base.modelo) & (guardadas["tecnica"] == base.tecnica)
        ]
        if filas.empty:
            raise ValueError(f"No hay proyecciones externas de {base.modelo} ({base.tecnica})")
        columna = filas[[*LLAVE, "proyectado"]].rename(columns={"proyectado": base.modelo})
        if tabla is None:
            tabla = filas[[*LLAVE, "flujo_caja"]].reset_index(drop=True)
        tabla = tabla.merge(columna, on=LLAVE, how="inner", validate="1:1")
    if tabla is None:
        raise ValueError("Se necesita al menos un modelo")
    return tabla


def _error_interno(internas: pd.DataFrame, nombres: list[str], pesos: pd.Series) -> float:
    """Error del total promedio del stacking en las vueltas internas (con los pesos aprendidos)."""
    combinado = internas.assign(proyectado=combinar(internas[nombres], pesos))
    errores = [
        metricas_proyeccion(grupo["flujo_caja"], grupo["proyectado"])["error_total_pct"]
        for _, grupo in combinado.groupby(["vuelta", "horizonte"])
    ]
    return float(pd.Series(errores).mean())


def ejecutar_ronda(ronda: str, entrada: dict[str, Any], carpeta: Path) -> None:
    """Pesos del stacking de una ronda y, en las rondas 1 a 10, su evaluación externa."""
    carpeta_ronda = carpeta_de_ronda(carpeta, ronda)
    resumen = json.loads((carpeta_ronda / "resumen.json").read_text(encoding="utf-8"))
    modelos = escoger_tecnicas(resumen)
    nombres = [base.modelo for base in modelos]
    internas = proyecciones_internas(modelos, entrada, ronda, carpeta_ronda)
    pesos = ajustar_pesos(internas[nombres], internas["flujo_caja"])
    error_interno = _error_interno(internas, nombres, pesos)
    salida: dict[str, Any] = {
        "ronda": ronda,
        "modelos": [
            {
                "modelo": base.modelo,
                "tecnica": base.tecnica,
                "error_interno": base.error_interno,
                "peso": float(pesos[base.modelo]),
            }
            for base in modelos
        ],
        "filas_internas": len(internas),
        "error_interno": error_interno,
    }
    (carpeta_ronda / f"{PREFIJO}_pesos.json").write_text(
        json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if ronda != "final":
        externas = proyecciones_externas(modelos, carpeta_ronda)
        externas = externas.assign(proyectado=combinar(externas[nombres], pesos))
        proyeccion = externas[[*LLAVE, "flujo_caja", "proyectado"]].assign(
            ronda=ronda, modelo=NOMBRE, tecnica=TECNICA
        )
        proyeccion.to_parquet(
            carpeta_ronda / f"{PREFIJO}_proyecciones_externas.parquet", index=False
        )
        filas = [
            {
                "ronda": ronda,
                "modelo": NOMBRE,
                "tecnica": TECNICA,
                "horizonte": horizonte,
                "mes_validado": grupo["periodo"].iloc[0],
                "error_interno": error_interno,
                **metricas_proyeccion(grupo["flujo_caja"], grupo["proyectado"]),
            }
            for horizonte, grupo in proyeccion.groupby("horizonte")
        ]
        pd.DataFrame(filas).to_csv(carpeta_ronda / f"{PREFIJO}_metricas_externas.csv", index=False)
    _avisar(f"ronda {ronda} | stacking TERMINADO | pesos {pesos.round(3).to_dict()}")


def _argumentos(argv: list[str] | None) -> argparse.Namespace:
    lector = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    lector.add_argument("--rondas", nargs="+", default=RONDAS, choices=RONDAS)
    lector.add_argument("--raiz", type=Path, default=Path.cwd())
    lector.add_argument("--carpeta", type=Path, default=None, help="carpeta de la búsqueda")
    return lector.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Ejecuta el stacking de las rondas pedidas."""
    argumentos = _argumentos(argv)
    carpeta = argumentos.carpeta or argumentos.raiz / CARPETA_SALIDA
    entrada = cargar_entrada(argumentos.raiz)
    for ronda in argumentos.rondas:
        ejecutar_ronda(ronda, entrada, carpeta)


if __name__ == "__main__":  # pragma: no cover
    main()
