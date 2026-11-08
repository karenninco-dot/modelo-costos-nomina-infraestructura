"""Preprocesamiento de las variables para los modelos de aprendizaje automático.

- Variables de categorías: una variable binaria por categoría, con todas las categorías de la
  ficha de los centros, para que cualquier centro tenga la columna de su categoría.
- Variables numéricas: escalado de rango (0 a 1) con el mínimo y el máximo de los datos con
  que se ajusta, que deben ser solo los meses de aprendizaje.
- Indicadores: pasan sin cambios como 0 y 1.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def crear_preprocesador(
    variables_conjunto: list[str], categorias: dict[str, list[str]], indicadores: list[str]
) -> ColumnTransformer:
    """Crea el preprocesador de un conjunto de variables, sin ajustarlo.

    Args:
        variables_conjunto: Variables del conjunto.
        categorias: Lista completa de categorías de cada variable de categorías.
        indicadores: Variables que valen verdadero o falso.

    Returns:
        Transformador con las categorías primero, después las numéricas y al final los
        indicadores.
    """
    categoricas = [variable for variable in variables_conjunto if variable in categorias]
    indicadores_conjunto = [variable for variable in variables_conjunto if variable in indicadores]
    numericas = [
        variable
        for variable in variables_conjunto
        if variable not in categoricas + indicadores_conjunto
    ]
    return ColumnTransformer(
        [
            (
                "categoricas",
                OneHotEncoder(
                    categories=[categorias[variable] for variable in categoricas],
                    sparse_output=False,
                ),
                categoricas,
            ),
            ("numericas", MinMaxScaler(), numericas),
            ("indicadores", "passthrough", indicadores_conjunto),
        ]
    )
