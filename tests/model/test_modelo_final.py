"""Pruebas del modelo final (crear, ajustar, guardar y cargar), con datos ficticios."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from model import modelo_final as mf
from model.busqueda import huella_datos
from model.formas_objetivo import ProyeccionObjetivo

CONJUNTOS = {"pequeno": ["personal_activo", "tipo_centro"], "otro": ["personal_activo"]}
CATEGORIAS = {"tipo_centro": ["A", "B", "C"]}
ENTRADA = {"conjuntos": CONJUNTOS, "categorias": CATEGORIAS, "indicadores": []}
HIPERPARAMETROS = {
    "conjunto": "pequeno",
    "forma": "log_costo_persona",
    "perdida": "squared_error",
    "arboles": 7,
    "tasa": 0.1,
    "profundidad": 2,
    "fraccion_filas": 0.8,
}


@pytest.fixture
def datos() -> pd.DataFrame:
    """Treinta centro-mes de seis meses con personal, tipo de centro y flujo positivo."""
    rng = np.random.default_rng(1)
    personal = rng.integers(1, 50, 30)
    return pd.DataFrame(
        {
            "periodo": np.repeat(pd.date_range("2025-02-01", periods=6, freq="MS"), 5),
            "personal_activo": personal,
            "tipo_centro": pd.Categorical(rng.choice(["A", "B"], 30), categories=["A", "B", "C"]),
            "flujo_caja": personal * rng.uniform(3e6, 6e6, 30),
        }
    )


def test_creador_usa_el_conjunto_y_los_hiperparametros() -> None:
    """Las variables salen del conjunto y el regresor recibe solo sus hiperparámetros."""
    variables, crear = mf.creador_modelo("boosting", HIPERPARAMETROS, ENTRADA)
    assert variables == CONJUNTOS["pequeno"]
    modelo = crear()
    assert isinstance(modelo, ProyeccionObjetivo)
    assert modelo.forma == "log_costo_persona"
    regresor = modelo.estimador.named_steps["modelo"].regressor
    assert regresor.n_estimators == HIPERPARAMETROS["arboles"]
    assert regresor.subsample == HIPERPARAMETROS["fraccion_filas"]
    assert regresor.loss == HIPERPARAMETROS["perdida"]
    assert crear() is not modelo  # cada llamada da un modelo nuevo


@pytest.mark.parametrize("falta", ["conjunto", "forma"])
def test_creador_sin_conjunto_o_forma_se_detiene(falta: str) -> None:
    """Sin el conjunto de variables o la forma de proyectar no se sabe qué modelo crear."""
    incompletos = {k: v for k, v in HIPERPARAMETROS.items() if k != falta}
    with pytest.raises(ValueError, match="Faltan"):
        mf.creador_modelo("boosting", incompletos, ENTRADA)


def test_creador_con_modelo_desconocido_se_detiene() -> None:
    """Un nombre que no está en los espacios de búsqueda se detiene con mensaje claro."""
    with pytest.raises(ValueError, match="Modelo desconocido"):
        mf.creador_modelo("xgboost", HIPERPARAMETROS, ENTRADA)


def test_ajuste_igual_al_del_creador_y_descripcion(datos: pd.DataFrame) -> None:
    """El modelo final es el del creador ajustado con todos los datos, y queda descrito."""
    ajustado, descripcion = mf.ajustar_modelo_final("boosting", HIPERPARAMETROS, datos, ENTRADA)
    variables, crear = mf.creador_modelo("boosting", HIPERPARAMETROS, ENTRADA)
    esperado = crear().fit(datos[variables], datos["flujo_caja"])
    assert np.array_equal(ajustado.predict(datos[variables]), esperado.predict(datos[variables]))
    assert descripcion["modelo"].startswith("GradientBoostingRegressor dentro de")
    assert descripcion["hiperparametros"] == HIPERPARAMETROS
    assert descripcion["variables"] == variables
    assert descripcion["categorias"] == CATEGORIAS
    assert descripcion["periodo_ajuste"] == ["2025-02", "2025-07"]
    assert descripcion["filas_ajuste"] == len(datos)
    assert descripcion["huella_datos"] == huella_datos(datos[variables], datos["flujo_caja"], [])
    assert set(descripcion["versiones"]) == {"pandas", "numpy", "scikit-learn", "joblib"}
    assert descripcion["carga"] == mf.CARGA


def test_huella_cambia_con_otros_datos(datos: pd.DataFrame) -> None:
    """Si cambia un solo flujo de caja, cambia la huella de los datos de ajuste."""
    _, antes = mf.ajustar_modelo_final("boosting", HIPERPARAMETROS, datos, ENTRADA)
    otros = datos.assign(flujo_caja=datos["flujo_caja"].where(datos.index != 0, 1e6))
    _, despues = mf.ajustar_modelo_final("boosting", HIPERPARAMETROS, otros, ENTRADA)
    assert antes["huella_datos"] != despues["huella_datos"]


def test_guardar_y_cargar(datos: pd.DataFrame, tmp_path: Path) -> None:
    """El modelo cargado proyecta igual y la descripción vuelve igual."""
    ajustado, descripcion = mf.ajustar_modelo_final("boosting", HIPERPARAMETROS, datos, ENTRADA)
    carpeta = tmp_path / "modelos"
    archivo_modelo, archivo_descripcion = mf.guardar_modelo(ajustado, descripcion, carpeta, "final")
    assert archivo_modelo == carpeta / "final.joblib"
    assert archivo_descripcion == carpeta / "final.json"
    cargado, descripcion_cargada = mf.cargar_modelo(carpeta, "final")
    x = datos[descripcion["variables"]]
    assert np.array_equal(cargado.predict(x), ajustado.predict(x))
    assert descripcion_cargada == descripcion


def test_cargar_otro_objeto_se_detiene(tmp_path: Path) -> None:
    """Un .joblib que no contiene un modelo del proyecto se detiene con mensaje claro."""
    joblib.dump({"no": "es un modelo"}, tmp_path / "otro.joblib")
    (tmp_path / "otro.json").write_text("{}", encoding="utf-8")
    with pytest.raises(TypeError, match="no contiene un modelo"):
        mf.cargar_modelo(tmp_path, "otro")
