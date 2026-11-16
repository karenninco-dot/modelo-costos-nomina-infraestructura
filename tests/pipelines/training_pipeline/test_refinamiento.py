"""Pruebas del programa de refinamiento del modelo seleccionado, con datos ficticios pequeños."""

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from joblib import parallel_config

from model import busqueda as bq
from model.espacios import ESPACIOS
from model.etapas import calculador
from pipelines.training_pipeline import busqueda_anidada as ba
from pipelines.training_pipeline import refinamiento as rf

MESES = pd.date_range("2023-01-01", periods=24, freq="MS")
CONJUNTO = "minimo"
SELECCIONADO = {
    "arboles": 456,
    "conjunto": CONJUNTO,
    "forma": "log_costo_persona",
    "fraccion_filas": 0.737522,
    "perdida": "huber",
    "profundidad": 4,
    "tasa": 0.007585,
}
COMBINACIONES_REJILLA = 300


@pytest.fixture(autouse=True)
def vueltas_en_hilos() -> Iterator[None]:
    """Las vueltas corren en hilos para que la cobertura mida el código que corre en paralelo."""
    with parallel_config(backend="threading"):
        yield


@pytest.fixture
def raiz(tmp_path: Path) -> Path:
    """Repositorio ficticio: entrada del modelo (4 centros, 24 meses, 2 vueltas) y ronda final."""
    rng = np.random.default_rng(3)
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
            for h in (1, 2, 3)
        ]
    )
    carpeta = tmp_path / "data" / "05_model_input"
    carpeta.mkdir(parents=True)
    entrenamiento.to_parquet(carpeta / "entrenamiento.parquet", index=False)
    origenes.to_parquet(carpeta / "origenes_validacion.parquet", index=False)
    conjuntos = {CONJUNTO: ["personal_activo", "es_mes_prima", "tipo_centro"]}
    (carpeta / "conjuntos_variables.json").write_text(json.dumps(conjuntos), encoding="utf-8")
    final = tmp_path / ba.CARPETA_SALIDA / "ronda_final"
    final.mkdir(parents=True)
    resumen = {
        "modelos": {
            "boosting": {
                "tecnicas": {
                    "genetico": {"hiperparametros": SELECCIONADO},
                    "rejilla": {"hiperparametros": {**SELECCIONADO, "arboles": 100}},
                }
            }
        }
    }
    (final / "resumen.json").write_text(json.dumps(resumen), encoding="utf-8")
    return tmp_path


def test_espacio_y_rejilla_dentro_del_espacio_aprobado() -> None:
    """El rango refinado está dentro del espacio del boosting y la rejilla dentro del refinado."""
    aprobado = {nombre: (mi, ma) for nombre, mi, ma, _ in ESPACIOS["boosting"].numeros}
    for nombre, minimo, maximo, escala in rf.ESPACIO_REFINADO:
        assert aprobado[nombre][0] - 1e-12 <= minimo < maximo <= aprobado[nombre][1] + 1e-12
        for valor in rf.REJILLA_FINA[nombre]:
            posicion = math.log10(valor) if escala == "log10" else valor
            assert minimo - 1e-12 <= posicion <= maximo + 1e-12
    assert len(bq.ParameterGrid(rf.REJILLA_FINA)) == COMBINACIONES_REJILLA
    assert rf.TamanosRefinamiento() == rf.TamanosRefinamiento(50, 50, None, 42)


def test_leer_seleccionado(raiz: Path) -> None:
    """Lee los hiperparámetros del boosting genético (no los de otra técnica)."""
    assert rf.leer_seleccionado(raiz) == SELECCIONADO


def test_separar_opciones_y_numeros() -> None:
    """Separa conjunto, forma y pérdida de los cuatro números que se refinan."""
    opciones, numeros = rf.separar(SELECCIONADO)
    assert opciones == {"conjunto": CONJUNTO, "forma": "log_costo_persona", "perdida": "huber"}
    assert numeros == {
        "arboles": 456,
        "fraccion_filas": 0.737522,
        "profundidad": 4,
        "tasa": 0.007585,
    }


@pytest.mark.parametrize(
    "cambio",
    [{"arboles": 2000}, {"tasa": 0.003}, {"profundidad": 6}, {"fraccion_filas": 0.95}],
)
def test_separar_se_detiene_fuera_del_rango(cambio: dict[str, Any]) -> None:
    """Si el seleccionado queda fuera del rango refinado, se detiene con mensaje."""
    with pytest.raises(ValueError, match="fuera del rango"):
        rf.separar({**SELECCIONADO, **cambio})


def test_separar_se_detiene_si_faltan_o_sobran_numeros() -> None:
    """Si los números no son los del espacio refinado, se detiene con mensaje."""
    sin_tasa = {k: v for k, v in SELECCIONADO.items() if k != "tasa"}
    with pytest.raises(ValueError, match="no coinciden"):
        rf.separar(sin_tasa)
    with pytest.raises(ValueError, match="no coinciden"):
        rf.separar({**SELECCIONADO, "otro": 1})


def _registros(tmp_path: Path, evaluaciones: dict[str, list[tuple[int, float]]]) -> Any:
    """Registros ficticios: por paso, una lista de (árboles, error)."""
    registros = {}
    for paso, lista in evaluaciones.items():
        registro = bq.RegistroBusqueda(tmp_path / f"{paso}.csv", "boosting", CONJUNTO, paso, "h")
        for arboles, error in lista:
            registro.guardar({"arboles": arboles, "tasa": 0.01}, np.array([error, error]), 1.0)
        registros[paso] = registro
    return registros


def test_escoger_menor_error(tmp_path: Path) -> None:
    """Gana el menor error entre todos los pasos, aunque tenga más árboles."""
    registros = _registros(
        tmp_path,
        {"original": [(456, 2.0)], "rejilla_fina": [(230, 2.1)], "pso": [(900, 1.9)]},
    )
    escogido = rf.escoger(registros)
    assert escogido["paso"] == "pso"
    assert escogido["error_total_pct"] == pytest.approx(1.9)
    assert escogido["hiperparametros"]["arboles"] == 900  # noqa: PLR2004


def test_escoger_empate_menos_arboles_y_luego_paso_anterior(tmp_path: Path) -> None:
    """Con empate (diferencia menor que la tolerancia) gana la de menos árboles; luego el paso."""
    casi = 2.0 + rf.TOLERANCIA_EMPATE / 2
    registros = _registros(
        tmp_path / "a",
        {"original": [(456, 2.0)], "genetico": [(300, casi)], "pso": [(300, 2.0)]},
    )
    escogido = rf.escoger(registros)
    assert (escogido["paso"], escogido["hiperparametros"]["arboles"]) == ("genetico", 300)
    registros = _registros(
        tmp_path / "b",
        {"rejilla_fina": [(456, 2.0)], "original": [(456, 2.0)], "pso": [(456, 2.0)]},
    )
    assert rf.escoger(registros)["paso"] == "original"
    fuera = 2.0 + 2 * rf.TOLERANCIA_EMPATE
    registros = _registros(tmp_path / "c", {"original": [(456, 2.0)], "pso": [(300, fuera)]})
    assert rf.escoger(registros)["paso"] == "original"


def test_escoger_sin_evaluaciones(tmp_path: Path) -> None:
    """Sin evaluaciones no se puede escoger."""
    with pytest.raises(ValueError, match="No hay evaluaciones"):
        rf.escoger(_registros(tmp_path, {"original": []}))


def test_refinamiento_pequeno_completo_y_retoma(raiz: Path) -> None:
    """Corre los cuatro pasos, aplica la regla, reproduce la original y retoma sin repetir."""
    rf.main(["--pequena", "--raiz", str(raiz)])
    carpeta = raiz / rf.CARPETA_SALIDA.with_name("refinamiento_pequeno")
    resumen = json.loads((carpeta / "resumen.json").read_text(encoding="utf-8"))
    assert list(resumen["pasos"]) == ["original", "rejilla_fina", "genetico", "pso"]
    assert all(paso["completa"] for paso in resumen["pasos"].values())
    for paso in rf.PASOS:
        assert (carpeta / f"boosting_{paso}.csv").exists()
    original = resumen["pasos"]["original"]
    assert original["hiperparametros"] == SELECCIONADO
    contexto, _ = ba.contexto_ronda("final", ba.cargar_entrada(raiz))
    directo = calculador("boosting", contexto)(SELECCIONADO).mean()
    assert original["error_total_pct"] == pytest.approx(directo, abs=1e-12)
    errores = [
        error
        for paso in rf.PASOS
        for error in pd.read_csv(carpeta / f"boosting_{paso}.csv")["error_promedio"]
    ]
    assert resumen["escogido"]["error_total_pct"] == pytest.approx(min(errores), abs=1e-12)
    assert resumen["escogido"]["mejora_puntos"] >= 0
    for paso in ("rejilla_fina", "genetico", "pso"):
        hiperparametros = resumen["pasos"][paso]["hiperparametros"]
        assert {k: hiperparametros[k] for k in rf.OPCIONES} == resumen["opciones"]
    rejilla = pd.read_csv(carpeta / "boosting_rejilla_fina.csv")
    assert len(rejilla) == 4  # noqa: PLR2004
    for paso in ("genetico", "pso"):
        for texto in pd.read_csv(carpeta / f"boosting_{paso}.csv")["hiperparametros"]:
            hiperparametros = json.loads(texto)
            for nombre, minimo, maximo, escala in rf.ESPACIO_REFINADO:
                valor = hiperparametros[nombre]
                posicion = math.log10(valor) if escala == "log10" else valor
                assert minimo - 1e-6 <= posicion <= maximo + 1e-6
    lineas = {p: len(pd.read_csv(carpeta / f"boosting_{p}.csv")) for p in rf.PASOS}
    segundo = rf.refinar(contexto, SELECCIONADO, carpeta, rf.TamanosRefinamiento(4, 2, 4))
    assert all(paso["evaluaciones_nuevas"] == 0 for paso in segundo["pasos"].values())
    assert {p: len(pd.read_csv(carpeta / f"boosting_{p}.csv")) for p in rf.PASOS} == lineas
    assert segundo["escogido"] == resumen["escogido"]


def test_si_nada_mejora_se_queda_la_original(raiz: Path, tmp_path: Path, monkeypatch: Any) -> None:
    """Si ninguna evaluación tiene menor error que la original, el escogido es la original."""

    def calculador_ficticio(_: str, __: Any) -> Any:
        def calcular(h: dict[str, Any]) -> np.ndarray:
            original = h["arboles"] == SELECCIONADO["arboles"] and h["tasa"] == SELECCIONADO["tasa"]
            return np.array([1.0, 1.0]) if original else np.array([2.0, 3.0])

        return calcular

    monkeypatch.setattr(rf, "calculador", calculador_ficticio)
    contexto, _ = ba.contexto_ronda("final", ba.cargar_entrada(raiz))
    resumen = rf.refinar(contexto, SELECCIONADO, tmp_path / "r", rf.TamanosRefinamiento(4, 2, 4))
    assert resumen["escogido"]["paso"] == "original"
    assert resumen["escogido"]["hiperparametros"] == SELECCIONADO
    assert resumen["escogido"]["mejora_puntos"] == 0


def test_rejilla_completa_sin_maximo(raiz: Path, tmp_path: Path, monkeypatch: Any) -> None:
    """Sin máximo de rejilla se evalúan todas sus combinaciones (aquí, una rejilla de 2)."""
    rejilla = {"arboles": [230, 340], "tasa": [0.005], "profundidad": [3], "fraccion_filas": [0.6]}
    monkeypatch.setattr(rf, "REJILLA_FINA", rejilla)
    contexto, _ = ba.contexto_ronda("final", ba.cargar_entrada(raiz))
    resumen = rf.refinar(contexto, SELECCIONADO, tmp_path / "r", rf.TamanosRefinamiento(2, 2))
    assert resumen["pasos"]["rejilla_fina"]["evaluaciones"] == len(bq.ParameterGrid(rejilla))


def test_main_completo_usa_tamano_y_carpeta_definitivos(raiz: Path, monkeypatch: Any) -> None:
    """Sin --pequena se usan 50 x 50, la rejilla completa y la carpeta del refinamiento."""
    llamadas: list[tuple[Path, rf.TamanosRefinamiento]] = []

    def refinar_ficticio(_: Any, seleccionado: Any, carpeta: Path, tamanos: Any) -> None:
        assert seleccionado == SELECCIONADO
        llamadas.append((carpeta, tamanos))

    monkeypatch.setattr(rf, "refinar", refinar_ficticio)
    rf.main(["--raiz", str(raiz)])
    assert llamadas == [(raiz / rf.CARPETA_SALIDA, rf.TamanosRefinamiento())]
