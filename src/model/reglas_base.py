"""Reglas del modelo base para proyectar el flujo de caja de la nómina por centro y mes.

Las reglas tienen la estructura de los modelos de scikit-learn: `fit` calcula los parámetros
solo con los meses de aprendizaje y `predict` proyecta el flujo de caja de cada centro-mes.
Así se evalúan con el mismo procedimiento que los modelos de aprendizaje automático.

- R4 (`ReglaUltimoMes`): flujo del centro en el último mes conocido, con ajuste por mes de
  prima. Solo usa la nómina pasada. Un centro sin nómina en ese mes se proyecta en cero.
- R5 (`ReglaPersonal`): personal del mes por el flujo por persona de su tipo de centro en los
  meses sin prima de los doce meses hasta el último mes conocido, con ajuste por mes de prima.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

COLUMNAS_REGLAS = ["centro", "periodo", "tipo_centro", "personal_activo", "es_mes_prima"]
MESES_POR_ANIO = 12


def factor_prima(datos: pd.DataFrame) -> float:
    """Calcula cuánto sube el flujo por persona en los meses de prima.

    Args:
        datos: Centro-mes de aprendizaje con las columnas es_mes_prima, flujo_caja y
            personal_activo.

    Returns:
        Flujo por persona en los meses de prima dividido entre el de los demás meses.

    Raises:
        ValueError: Si los datos no tienen meses de prima o no tienen meses sin prima.
    """
    prima = datos["es_mes_prima"]
    if not prima.any() or prima.all():
        raise ValueError("El factor de prima necesita meses de prima y meses sin prima")
    por_persona_prima = (
        datos.loc[prima, "flujo_caja"].sum() / datos.loc[prima, "personal_activo"].sum()
    )
    por_persona_resto = (
        datos.loc[~prima, "flujo_caja"].sum() / datos.loc[~prima, "personal_activo"].sum()
    )
    return float(por_persona_prima / por_persona_resto)


class ReglaUltimoMes(BaseEstimator, RegressorMixin):
    """R4: flujo del centro en el último mes conocido, con ajuste por mes de prima."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReglaUltimoMes":
        """Guarda el flujo de cada centro en el último mes conocido y el factor de prima.

        Args:
            X: Centro-mes de aprendizaje con las columnas de COLUMNAS_REGLAS.
            y: Flujo de caja de cada centro-mes.

        Returns:
            La regla ajustada.
        """
        datos = X.assign(flujo_caja=y)
        self.origen_ = datos["periodo"].max()
        self.factor_prima_ = factor_prima(datos)
        en_origen = datos[datos["periodo"] == self.origen_]
        self.origen_es_prima_ = bool(en_origen["es_mes_prima"].iloc[0])
        self.flujo_origen_ = en_origen.set_index("centro")["flujo_caja"]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Proyecta el flujo de caja de cada centro-mes.

        Args:
            X: Centro-mes por proyectar con las columnas de COLUMNAS_REGLAS.

        Returns:
            Flujo de caja proyectado; cero para los centros sin nómina en el último mes conocido.
        """
        flujo_origen = X["centro"].map(self.flujo_origen_).fillna(0).to_numpy(dtype=float)
        ajuste_mes = np.where(X["es_mes_prima"], self.factor_prima_, 1.0)
        ajuste_origen = self.factor_prima_ if self.origen_es_prima_ else 1.0
        return flujo_origen * ajuste_mes / ajuste_origen


class ReglaPersonal(BaseEstimator, RegressorMixin):
    """R5: personal del mes por flujo por persona de su tipo de centro, con ajuste por prima."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReglaPersonal":
        """Calcula el flujo por persona de cada tipo de centro y el factor de prima.

        Args:
            X: Centro-mes de aprendizaje con las columnas de COLUMNAS_REGLAS.
            y: Flujo de caja de cada centro-mes.

        Returns:
            La regla ajustada.
        """
        datos = X.assign(flujo_caja=y)
        origen = datos["periodo"].max()
        self.factor_prima_ = factor_prima(datos)
        ultimos_12 = datos["periodo"] > origen - pd.DateOffset(months=MESES_POR_ANIO)
        sin_prima = datos[ultimos_12 & ~datos["es_mes_prima"]]
        por_tipo = sin_prima.groupby(sin_prima["tipo_centro"].astype(str))
        self.flujo_por_persona_tipo_ = (
            por_tipo["flujo_caja"].sum() / por_tipo["personal_activo"].sum()
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Proyecta el flujo de caja de cada centro-mes.

        Args:
            X: Centro-mes por proyectar con las columnas de COLUMNAS_REGLAS.

        Returns:
            Flujo de caja proyectado.

        Raises:
            ValueError: Si un tipo de centro no tiene flujo por persona aprendido.
        """
        tipos = X["tipo_centro"].astype(str)
        desconocidos = set(tipos) - set(self.flujo_por_persona_tipo_.index)
        if desconocidos:
            raise ValueError(f"Tipos de centro sin flujo por persona: {sorted(desconocidos)}")
        flujo_por_persona = tipos.map(self.flujo_por_persona_tipo_).to_numpy(dtype=float)
        ajuste_mes = np.where(X["es_mes_prima"], self.factor_prima_, 1.0)
        return X["personal_activo"].to_numpy(dtype=float) * flujo_por_persona * ajuste_mes
