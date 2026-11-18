"""Pruebas del programa de la búsqueda con validación anidada, con datos ficticios pequeños."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config

from model.etapas import TECNICAS, Tamanos
from pipelines.training_pipeline import busqueda_anidada as ba

MESES = pd.date_range("2023-01-01", periods=24, freq="MS")
PEQUENO = Tamanos(configuraciones_etapa_1=2, poblacion=4, generaciones=2, maximo_rejilla=2)
HORIZONTES = 3


@pytest.fixture(autouse=True)
def vueltas_en_hilos() -> Iterator[None]:
    """Las vueltas corren en hilos para que la cobertura mida el código que corre en paralelo."""
    with parallel_config(backend="threading"):
        yield


@pytest.fixture
def raiz(tmp_path: Path) -> Path:
    """Repositorio ficticio con la entrada del modelo: 4 centros, 24 meses y 2 vueltas."""
    rng = np.random.default_rng(1)
    filas = []
    for mes in MESES:
        for centro, tipo, base in [
            (1, "A", 20),
            (2, "B", 5),
            (3, "A", 60),
            (4, "B", 12),
        ]:
            personal = base + int(rng.integers(0, 5))
            filas.append(
                {
                    "centro": centro,
                    "periodo": mes,
                    "personal_activo": personal,
                    "tipo_centro": tipo,
                    "es_mes_prima": mes.month in (6, 12),
                    "flujo_caja": personal * float(rng.uniform(4, 6)),
                }
            )
    entrenamiento = pd.DataFrame(filas)
    entrenamiento["tipo_centro"] = pd.Categorical(entrenamiento["tipo_centro"], ["A", "B"])
    origenes = pd.DataFrame(
        [
            {
                "vuelta": vuelta,
                "origen": MESES[o],
                "horizonte": h,
                "mes_validado": MESES[o + h],
                "filas": 4,
                "centros_sin_historia_en_aprendizaje": 0,
            }
            for vuelta, o in [(1, 11), (2, 12)]
            for h in range(1, HORIZONTES + 1)
        ]
    )
    carpeta = tmp_path / "data" / "05_model_input"
    carpeta.mkdir(parents=True)
    entrenamiento.to_parquet(carpeta / "entrenamiento.parquet", index=False)
    origenes.to_parquet(carpeta / "origenes_validacion.parquet", index=False)
    conjuntos = {"minimo": ["personal_activo", "es_mes_prima", "tipo_centro"]}
    (carpeta / "conjuntos_variables.json").write_text(json.dumps(conjuntos), encoding="utf-8")
    return tmp_path


def test_cargar_entrada(raiz: Path) -> None:
    """Lee el entrenamiento, las vueltas, los conjuntos, las categorías y los indicadores."""
    entrada = ba.cargar_entrada(raiz)
    assert len(entrada["entrenamiento"]) == len(MESES) * 4
    assert entrada["categorias"]["tipo_centro"] == ["A", "B"]
    assert entrada["indicadores"] == ["es_mes_prima"]
    assert list(entrada["conjuntos"]) == ["minimo"]


def test_contexto_de_una_ronda_sin_fuga(raiz: Path) -> None:
    """En una ronda, la búsqueda solo ve meses hasta el origen y la vuelta externa queda aparte."""
    entrada = ba.cargar_entrada(raiz)
    contexto, externas = ba.contexto_ronda("1", entrada)
    origen = MESES[11]
    assert contexto.datos["periodo"].max() == origen
    assert contexto.origenes["mes_validado"].max() <= origen
    assert len(externas) == HORIZONTES
    assert (externas["origen"] == origen).all()
    _, externas_2 = ba.contexto_ronda("2", entrada)
    assert (externas_2["origen"] == MESES[12]).all()
    final, sin_externas = ba.contexto_ronda("final", entrada)
    assert sin_externas.empty
    assert len(final.datos) == len(entrada["entrenamiento"])
    assert len(final.origenes) == len(entrada["origenes"])


def test_ronda_escribe_resumen_y_metricas_externas(raiz: Path) -> None:
    """Una ronda guarda el resumen, las métricas de la vuelta externa y las proyecciones."""
    entrada = ba.cargar_entrada(raiz)
    ba.ejecutar_ronda("1", entrada, raiz / "salida", PEQUENO, ["arbol"])
    carpeta = raiz / "salida" / "ronda_01"
    resumen = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
    assert set(resumen["modelos"]["arbol"]["tecnicas"]) == set(TECNICAS)
    assert resumen["modelos"]["arbol"]["opciones"]["conjunto"] == "minimo"
    metricas = pd.read_csv(carpeta / "metricas_externas.csv")
    assert len(metricas) == len(TECNICAS) * HORIZONTES
    assert {"error_total_pct", "mae_millones", "error_interno"} <= set(metricas.columns)
    proyecciones = pd.read_parquet(carpeta / "proyecciones_externas.parquet")
    assert len(proyecciones) == len(TECNICAS) * HORIZONTES * 4
    assert (proyecciones["periodo"] > MESES[11]).all()


def test_ronda_final_sin_vuelta_externa(raiz: Path) -> None:
    """La ronda final busca con todas las vueltas y no evalúa ninguna vuelta externa."""
    entrada = ba.cargar_entrada(raiz)
    ba.ejecutar_ronda("final", entrada, raiz / "salida", PEQUENO, ["arbol"])
    carpeta = raiz / "salida" / "ronda_final"
    assert (carpeta / "resumen.json").exists()
    assert not (carpeta / "metricas_externas.csv").exists()


def test_main_pequena(raiz: Path) -> None:
    """La orden de la terminal corre las rondas pedidas en la carpeta de la búsqueda pequeña."""
    ba.main(["--rondas", "2", "--modelos", "arbol", "--pequena", "--raiz", str(raiz)])
    carpeta = raiz / ba.CARPETA_SALIDA.with_name("anidada_pequena") / "ronda_02"
    assert (carpeta / "metricas_externas.csv").exists()
    assert ba._tamanos(pequena=False) == Tamanos()


class ProcesoFicticio:
    """Reemplaza a subprocess.Popen y guarda las órdenes."""

    ordenes: ClassVar[list[list[str]]] = []
    codigo: ClassVar[int] = 0

    def __init__(self, orden: list[str], env: dict[str, str]) -> None:
        ProcesoFicticio.ordenes.append(orden)
        self.env = env

    def wait(self) -> int:
        return ProcesoFicticio.codigo


def test_main_reparte_rondas_en_procesos(raiz: Path, monkeypatch: Any) -> None:
    """Con varios procesos, cada uno recibe una parte de las rondas; un error detiene todo."""
    monkeypatch.setattr(ba.subprocess, "Popen", ProcesoFicticio)
    ProcesoFicticio.ordenes = []
    argumentos = [
        "--rondas",
        "1",
        "2",
        "3",
        "--procesos",
        "2",
        "--pequena",
        "--raiz",
        str(raiz),
    ]
    ba.main(argumentos)
    rondas = [
        orden[orden.index("--rondas") + 1 : orden.index("--modelos")]
        for orden in ProcesoFicticio.ordenes
    ]
    assert rondas == [["1", "3"], ["2"]]
    assert all("--pequena" in orden for orden in ProcesoFicticio.ordenes)
    ProcesoFicticio.codigo = 1
    with pytest.raises(SystemExit, match="error"):
        ba.main(argumentos)
    ProcesoFicticio.codigo = 0


def test_main_mas_procesos_que_rondas(raiz: Path, monkeypatch: Any) -> None:
    """Si hay más procesos que rondas, no se abren procesos vacíos; sin --pequena no se pasa."""
    monkeypatch.setattr(ba.subprocess, "Popen", ProcesoFicticio)
    ProcesoFicticio.ordenes = []
    ba.main(["--rondas", "1", "final", "--procesos", "3", "--raiz", str(raiz)])
    assert len(ProcesoFicticio.ordenes) == 2  # noqa: PLR2004
    assert all("--pequena" not in orden for orden in ProcesoFicticio.ordenes)
