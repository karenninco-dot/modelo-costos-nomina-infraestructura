"""Formas de proyectar el flujo de caja: qué aprende el modelo y cómo se devuelve a pesos.

El modelo puede aprender el flujo de caja directamente o una transformación de él; la
proyección siempre se devuelve en pesos, para medir el error igual en todas las formas.

- "flujo": aprende el flujo de caja en pesos.
- "log_flujo": aprende el logaritmo del flujo de caja; al devolverlo a pesos (exponencial), la
  proyección siempre es positiva.
- "log_costo_persona": aprende el logaritmo del flujo de caja por persona y la proyección es
  ese costo multiplicado por el personal del mes; la proyección es positiva y crece con el
  personal, aunque el modelo no haya visto centros de ese tamaño.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone

FORMAS = ["flujo", "log_flujo", "log_costo_persona"]
COLUMNA_PERSONAL = "personal_activo"


class ProyeccionObjetivo(RegressorMixin, BaseEstimator):
    """Ajusta un modelo con el flujo de caja transformado y devuelve la proyección en pesos."""

    def __init__(
        self, estimador: Any, forma: str = "flujo", columna_personal: str = COLUMNA_PERSONAL
    ) -> None:
        """Guarda el modelo y la forma de proyectar.

        Args:
            estimador: Modelo de scikit-learn sin ajustar (con su preprocesamiento).
            forma: Una de FORMAS.
            columna_personal: Columna con el personal del mes (para "log_costo_persona").
        """
        self.estimador = estimador
        self.forma = forma
        self.columna_personal = columna_personal

    def _personal(self, x: pd.DataFrame) -> np.ndarray:
        """Personal del mes de cada fila; debe ser mayor que cero."""
        if self.columna_personal not in x.columns:
            raise ValueError(f"Falta la columna {self.columna_personal} para la forma {self.forma}")
        personal: np.ndarray = np.asarray(x[self.columna_personal], dtype=float)
        if (personal <= 0).any():
            raise ValueError("El personal debe ser mayor que cero para el costo por persona")
        return personal

    def _transformar(self, x: pd.DataFrame, y: Any) -> np.ndarray:
        """Convierte el flujo de caja en lo que aprende el modelo."""
        flujo = np.asarray(y, dtype=float)
        if self.forma == "flujo":
            return flujo
        if (flujo <= 0).any():
            raise ValueError("El flujo de caja debe ser mayor que cero para usar logaritmos")
        if self.forma == "log_flujo":
            return np.asarray(np.log(flujo), dtype=float)
        return np.asarray(np.log(flujo / self._personal(x)), dtype=float)

    def fit(self, x: pd.DataFrame, y: Any) -> "ProyeccionObjetivo":
        """Ajusta el modelo con el flujo de caja transformado.

        Raises:
            ValueError: Si la forma no existe, o si el flujo o el personal no son positivos
                cuando la forma usa logaritmos o el costo por persona.
        """
        if self.forma not in FORMAS:
            raise ValueError(f"Forma desconocida: {self.forma}; opciones: {FORMAS}")
        self.estimador_ = clone(self.estimador).fit(x, self._transformar(x, y))
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Proyecta el flujo de caja en pesos."""
        proyeccion = np.asarray(self.estimador_.predict(x), dtype=float)
        if self.forma == "flujo":
            return proyeccion
        if self.forma == "log_flujo":
            return np.asarray(np.exp(proyeccion), dtype=float)
        return np.asarray(np.exp(proyeccion) * self._personal(x), dtype=float)
