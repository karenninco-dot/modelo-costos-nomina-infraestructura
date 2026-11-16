"""Pruebas del programa del stacking por ronda, con una búsqueda anidada ficticia pequeña."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config

from model.etapas import Tamanos
from model.metricas import error_total_pct
from model.stacking import LLAVE, escoger_tecnicas
from pipelines.training_pipeline import busqueda_anidada as ba
from pipelines.training_pipeline import stacking_anidado as sa

MESES = pd.date_range("2023-01-01", periods=24, freq="MS")
PEQUENO = Tamanos(configuraciones_etapa_1=2, poblacion=4, generaciones=2, maximo_rejilla=2)
MODELOS = ["arbol", "knn"]
HORIZONTES = 3


@pytest.fixture(autouse=True)
def vueltas_en_hilos() -> Iterator[None]:
    """Las vueltas corren en hilos para que la cobertura mida el código que corre en paralelo."""
    with parallel_config(backend="threading"):
        yield


@pytest.fixture(scope="module")
def raiz(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Repositorio ficticio con la búsqueda anidada pequeña ya hecha (rondas 1 y final)."""
    raiz: Path = tmp_path_factory.mktemp("repo")
    rng = np.random.default_rng(1)
    filas = []
    for mes in MESES:
        for centro, tipo, base in [(1, "A", 20), (2, "B", 5), (3, "A", 60), (4, "B", 12)]:
            personal = base + int(rng.integers(0, 5))
            filas.append(
                {
                    "centro": centro,
                    "periodo": mes,
                    "personal_activo": personal,
                    "tipo_centro": tipo,
                    "es_mes_prima": mes.month in (6, 12),
                    "flujo_caja": personal * float(rng.uniform(4, 6)) * 1e6,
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
            for vuelta, o in [(1, 14), (2, 15)]
            for h in range(1, HORIZONTES + 1)
        ]
    )
    carpeta = raiz / "data" / "05_model_input"
    carpeta.mkdir(parents=True)
    entrenamiento.to_parquet(carpeta / "entrenamiento.parquet", index=False)
    origenes.to_parquet(carpeta / "origenes_validacion.parquet", index=False)
    conjuntos = {"minimo": ["personal_activo", "es_mes_prima", "tipo_centro"]}
    (carpeta / "conjuntos_variables.json").write_text(json.dumps(conjuntos), encoding="utf-8")
    with parallel_config(backend="threading"):
        entrada = ba.cargar_entrada(raiz)
        for ronda in ["1", "final"]:
            ba.ejecutar_ronda(ronda, entrada, raiz / ba.CARPETA_SALIDA, PEQUENO, MODELOS)
    return raiz


def test_carpeta_de_ronda() -> None:
    """Las rondas 1 a 10 llevan dos cifras; la final, su nombre."""
    assert sa.carpeta_de_ronda(Path("x"), "3") == Path("x") / "ronda_03"
    assert sa.carpeta_de_ronda(Path("x"), "final") == Path("x") / "ronda_final"


def test_ronda_guarda_pesos_metricas_y_proyecciones(raiz: Path) -> None:
    """La ronda guarda los pesos y evalúa la vuelta externa combinando las proyecciones guardadas."""
    carpeta = raiz / ba.CARPETA_SALIDA
    sa.main(["--rondas", "1", "--raiz", str(raiz)])
    ronda = carpeta / "ronda_01"
    pesos = json.loads((ronda / "stacking_pesos.json").read_text(encoding="utf-8"))
    escogidos = escoger_tecnicas(json.loads((ronda / "resumen.json").read_text(encoding="utf-8")))
    assert [m["modelo"] for m in pesos["modelos"]] == MODELOS
    assert [m["tecnica"] for m in pesos["modelos"]] == [b.tecnica for b in escogidos]
    assert all(m["peso"] >= 0 for m in pesos["modelos"])
    metricas = pd.read_csv(ronda / "stacking_metricas_externas.csv")
    assert len(metricas) == HORIZONTES
    assert (metricas["modelo"] == sa.NOMBRE).all()
    # Al leer un CSV el último decimal puede variar según la máquina: se compara con tolerancia
    assert np.allclose(metricas["error_interno"], pesos["error_interno"], rtol=1e-12, atol=0)
    proyeccion = pd.read_parquet(ronda / "stacking_proyecciones_externas.parquet")
    guardadas = pd.read_parquet(ronda / "proyecciones_externas.parquet")
    esperado = None
    for modelo in pesos["modelos"]:
        filas = guardadas[
            (guardadas["modelo"] == modelo["modelo"]) & (guardadas["tecnica"] == modelo["tecnica"])
        ].set_index(LLAVE)["proyectado"]
        parte = filas * modelo["peso"]
        esperado = parte if esperado is None else esperado + parte
    assert esperado is not None
    obtenido = proyeccion.set_index(LLAVE)["proyectado"]
    assert np.allclose(obtenido.loc[esperado.index], esperado)
    for horizonte, grupo in proyeccion.groupby("horizonte"):
        fila = metricas[metricas["horizonte"] == horizonte].iloc[0]
        assert fila["error_total_pct"] == pytest.approx(
            error_total_pct(grupo["flujo_caja"], grupo["proyectado"])
        )


def test_proyecciones_internas_sin_fuga_e_iguales_al_registro(raiz: Path) -> None:
    """Las internas solo validan meses hasta el origen externo y dan el error que vio la búsqueda."""
    carpeta = raiz / ba.CARPETA_SALIDA
    sa.main(["--rondas", "1", "--raiz", str(raiz)])
    ronda = carpeta / "ronda_01"
    for base in escoger_tecnicas(json.loads((ronda / "resumen.json").read_text(encoding="utf-8"))):
        internas = pd.read_parquet(
            ronda / f"stacking_internas_{base.modelo}_{base.tecnica}.parquet"
        )
        assert internas["periodo"].max() <= MESES[14]
        errores = [
            error_total_pct(g["flujo_caja"], g["proyectado"])
            for _, g in internas.groupby(["vuelta", "horizonte"])
        ]
        assert np.mean(errores) == pytest.approx(base.error_interno)


def test_retoma_sin_recalcular(raiz: Path, monkeypatch: Any) -> None:
    """Si las proyecciones internas ya están guardadas, no se vuelven a calcular."""
    sa.main(["--rondas", "1", "--raiz", str(raiz)])

    def no_llamar(*_: Any, **__: Any) -> None:
        raise AssertionError("No debía recalcular")

    monkeypatch.setattr(sa, "proyectar_base", no_llamar)
    sa.main(["--rondas", "1", "--raiz", str(raiz)])


def test_ronda_final_solo_pesos(raiz: Path) -> None:
    """La ronda final calcula los pesos con todas las vueltas y no tiene evaluación externa."""
    carpeta = raiz / ba.CARPETA_SALIDA
    sa.main(["--rondas", "final", "--carpeta", str(carpeta), "--raiz", str(raiz)])
    ronda = carpeta / "ronda_final"
    pesos = json.loads((ronda / "stacking_pesos.json").read_text(encoding="utf-8"))
    assert pesos["filas_internas"] == 2 * HORIZONTES * 4
    assert not (ronda / "stacking_metricas_externas.csv").exists()


def test_se_detiene_sin_modelos_o_sin_proyecciones(raiz: Path) -> None:
    """Sin modelos no hay stacking; sin la proyección externa de un modelo, se detiene."""
    carpeta = raiz / ba.CARPETA_SALIDA / "ronda_01"
    entrada = ba.cargar_entrada(raiz)
    with pytest.raises(ValueError, match="al menos un modelo"):
        sa.proyecciones_internas([], entrada, "1", carpeta)
    with pytest.raises(ValueError, match="al menos un modelo"):
        sa.proyecciones_externas([], carpeta)
    base = escoger_tecnicas(json.loads((carpeta / "resumen.json").read_text(encoding="utf-8")))[0]
    otra = type(base)("svm", "pso", base.hiperparametros, base.error_interno)
    with pytest.raises(ValueError, match="No hay proyecciones externas"):
        sa.proyecciones_externas([otra], carpeta)
