"""Pruebas de hipótesis para comparar modelos con el error de cada vuelta-horizonte como bloque.

Cada vuelta-horizonte es un bloque: todos los candidatos se evalúan en los mismos meses, así que
se comparan dentro de cada bloque. Pruebas incluidas:
- Friedman (con puestos dentro de cada bloque) y sus pruebas posteriores: Nemenyi (todos contra
  todos) y comparación contra un control con la corrección de Holm (Demšar, 2006; García y
  Herrera, 2008).
- Análisis de varianza con bloques (dos factores sin interacción: candidato y bloque) y Tukey
  con el error cuadrático medio de ese análisis.
- Prueba confirmatoria de un modelo frente a un control: Wilcoxon de rangos con signo pareada
  por bloque, de dos colas, con la corrección de Holm entre las métricas comparadas.

En todas, un puesto menor es un error menor.
"""

import math

import numpy as np
import pandas as pd
from scipy import stats

BLOQUE = ["vuelta", "horizonte"]
ALFA = 0.05
CEROS_WILCOXON = "wilcox"


def tabla_bloques(
    metricas: pd.DataFrame, candidato: str = "candidato", valor: str = "error_total_pct"
) -> pd.DataFrame:
    """Tabla con un bloque por fila (vuelta y horizonte) y un candidato por columna.

    Args:
        metricas: Una fila por candidato, vuelta y horizonte.
        candidato: Columna con el nombre del candidato.
        valor: Columna con el error que se compara.

    Returns:
        La tabla de errores, ordenada por vuelta y horizonte.

    Raises:
        ValueError: Si un candidato no tiene el error de todos los bloques o tiene repetidos.
    """
    if metricas.duplicated([*BLOQUE, candidato]).any():
        raise ValueError("Hay candidatos con más de un error en el mismo bloque")
    tabla = metricas.pivot(index=BLOQUE, columns=candidato, values=valor).sort_index()
    if tabla.isna().any().any():
        raise ValueError("Todos los candidatos deben tener el error de todos los bloques")
    tabla.columns.name = None
    return tabla


def rangos_promedio(tabla: pd.DataFrame) -> pd.Series:
    """Puesto promedio de cada candidato (1 = menor error del bloque; empates promediados)."""
    return tabla.rank(axis=1, method="average").mean().sort_values()


def friedman(tabla: pd.DataFrame) -> dict[str, float]:
    """Prueba de Friedman y su versión F de Iman y Davenport (Demšar, 2006).

    Si todos los candidatos tienen el mismo error en todos los bloques, no hay diferencias:
    estadístico 0 y valor p 1.

    Returns:
        Estadístico chi-cuadrado y su valor p; estadístico F de Iman y Davenport y su valor p;
        número de candidatos y de bloques.
    """
    bloques, candidatos = tabla.shape
    puestos = tabla.rank(axis=1, method="average").to_numpy()
    empates = sum(
        float(np.sum(conteo**3 - conteo))
        for fila in puestos
        for conteo in [np.unique(fila, return_counts=True)[1]]
    )
    correccion = 1 - empates / (bloques * candidatos * (candidatos**2 - 1))
    if correccion <= 0:
        chi2 = 0.0
    else:
        suma = puestos.sum(axis=0)
        chi2 = (
            12 / (bloques * candidatos * (candidatos + 1)) * float(np.sum(suma**2))
            - 3 * bloques * (candidatos + 1)
        ) / correccion
    gl1, gl2 = candidatos - 1, (candidatos - 1) * (bloques - 1)
    denominador = bloques * (candidatos - 1) - chi2
    f_id = (bloques - 1) * chi2 / denominador if denominador > 0 else math.inf
    return {
        "chi2": chi2,
        "p_chi2": float(stats.chi2.sf(chi2, gl1)),
        "f_iman_davenport": f_id,
        "p_iman_davenport": float(stats.f.sf(f_id, gl1, gl2)),
        "candidatos": candidatos,
        "bloques": bloques,
    }


def _error_estandar_rangos(candidatos: int, bloques: int) -> float:
    return math.sqrt(candidatos * (candidatos + 1) / (6 * bloques))


def nemenyi(tabla: pd.DataFrame, alfa: float = ALFA) -> tuple[float, pd.DataFrame]:
    """Prueba de Nemenyi: diferencia crítica de puestos y valor p de cada par.

    Returns:
        La diferencia crítica (dos candidatos difieren si sus puestos promedio se separan más
        que ella) y la matriz de valores p de todos los pares.
    """
    bloques, candidatos = tabla.shape
    error = _error_estandar_rangos(candidatos, bloques)
    q_critico = float(stats.studentized_range.ppf(1 - alfa, candidatos, np.inf))
    diferencia_critica = q_critico / math.sqrt(2) * error
    rangos = rangos_promedio(tabla)
    diferencias = np.abs(rangos.to_numpy()[:, None] - rangos.to_numpy()[None, :])
    valores_p = stats.studentized_range.sf(diferencias / error * math.sqrt(2), candidatos, np.inf)
    np.fill_diagonal(valores_p, 1.0)
    return diferencia_critica, pd.DataFrame(valores_p, index=rangos.index, columns=rangos.index)


def holm(valores_p: pd.Series) -> pd.Series:
    """Valores p ajustados con el procedimiento de Holm (escalonado hacia abajo)."""
    orden = valores_p.sort_values()
    total = len(orden)
    ajustados = np.minimum(
        1.0, np.maximum.accumulate(orden.to_numpy() * (total - np.arange(total)))
    )
    return pd.Series(ajustados, index=orden.index).reindex(valores_p.index)


def contra_control(tabla: pd.DataFrame, control: str, alfa: float = ALFA) -> pd.DataFrame:
    """Compara cada candidato contra un control con los puestos de Friedman y la corrección de Holm.

    Args:
        tabla: Tabla de bloques.
        control: Candidato de referencia.
        alfa: Nivel de significancia.

    Returns:
        Una fila por candidato (sin el control) con la diferencia de puesto promedio (negativa =
        mejor que el control), el estadístico z, el valor p de dos colas, el valor p ajustado con
        Holm, si la diferencia es significativa y si es significativamente mejor que el control.
    """
    bloques, candidatos = tabla.shape
    rangos = rangos_promedio(tabla)
    otros = rangos.drop(control)
    diferencia = otros - rangos[control]
    z = diferencia / _error_estandar_rangos(candidatos, bloques)
    valor_p = pd.Series(2 * stats.norm.sf(np.abs(z)), index=otros.index)
    ajustado = holm(valor_p)
    resultado = pd.DataFrame(
        {
            "diferencia_puesto": diferencia,
            "z": z,
            "p": valor_p,
            "p_holm": ajustado,
            "significativo": ajustado < alfa,
        }
    )
    resultado["mejor_que_control"] = resultado["significativo"] & (resultado["z"] < 0)
    return resultado


def anova_bloques(tabla: pd.DataFrame) -> dict[str, float]:
    """Análisis de varianza con bloques (candidato y bloque, sin interacción).

    Returns:
        Estadístico F de los candidatos y su valor p, F de los bloques y su valor p, grados de
        libertad y cuadrado medio del error.
    """
    valores = tabla.to_numpy(dtype=float)
    bloques, candidatos = valores.shape
    media = valores.mean()
    total = float(np.sum((valores - media) ** 2))
    entre_candidatos = bloques * float(np.sum((valores.mean(axis=0) - media) ** 2))
    entre_bloques = candidatos * float(np.sum((valores.mean(axis=1) - media) ** 2))
    error = total - entre_candidatos - entre_bloques
    gl_candidatos, gl_bloques = candidatos - 1, bloques - 1
    gl_error = gl_candidatos * gl_bloques
    cuadrado_medio_error = error / gl_error
    f_candidatos = (entre_candidatos / gl_candidatos) / cuadrado_medio_error
    f_bloques = (entre_bloques / gl_bloques) / cuadrado_medio_error
    return {
        "f_candidatos": f_candidatos,
        "p_candidatos": float(stats.f.sf(f_candidatos, gl_candidatos, gl_error)),
        "f_bloques": f_bloques,
        "p_bloques": float(stats.f.sf(f_bloques, gl_bloques, gl_error)),
        "gl_candidatos": gl_candidatos,
        "gl_bloques": gl_bloques,
        "gl_error": gl_error,
        "cuadrado_medio_error": cuadrado_medio_error,
    }


def residuos_anova_bloques(tabla: pd.DataFrame) -> np.ndarray:
    """Residuos del análisis con bloques (para revisar el supuesto de normalidad)."""
    valores = tabla.to_numpy(dtype=float)
    ajustado = valores.mean(axis=1, keepdims=True) + valores.mean(axis=0) - valores.mean()
    residuos: np.ndarray = (valores - ajustado).ravel()
    return residuos


def tukey_bloques(tabla: pd.DataFrame, alfa: float = ALFA) -> tuple[float, pd.DataFrame]:
    """Prueba de Tukey con el cuadrado medio del error del análisis con bloques.

    Returns:
        La diferencia honestamente significativa (en las unidades del error) y la matriz de
        valores p de todos los pares, ordenada por error promedio.
    """
    bloques, candidatos = tabla.shape
    anova = anova_bloques(tabla)
    error = math.sqrt(anova["cuadrado_medio_error"] / bloques)
    gl_error = anova["gl_error"]
    q_critico = float(stats.studentized_range.ppf(1 - alfa, candidatos, gl_error))
    medias = tabla.mean().sort_values()
    diferencias = np.abs(medias.to_numpy()[:, None] - medias.to_numpy()[None, :])
    valores_p = stats.studentized_range.sf(diferencias / error, candidatos, gl_error)
    np.fill_diagonal(valores_p, 1.0)
    return q_critico * error, pd.DataFrame(valores_p, index=medias.index, columns=medias.index)


def prueba_confirmatoria(
    metricas: pd.DataFrame,
    modelo: str,
    control: str,
    metricas_comparadas: list[str],
    alfa: float = ALFA,
) -> pd.DataFrame:
    """Compara un modelo con un control, bloque por bloque, con la prueba de Wilcoxon y Holm.

    En cada métrica se calcula la diferencia (modelo - control) de cada bloque y la prueba de
    rangos con signo de dos colas; las diferencias iguales a cero se descartan
    (zero_method="wilcox"). Los valores p se ajustan con Holm entre las métricas.

    Args:
        metricas: Una fila por candidato, vuelta y horizonte con las métricas comparadas.
        modelo: Candidato que se evalúa.
        control: Candidato de referencia.
        metricas_comparadas: Columnas de error que se comparan.
        alfa: Nivel de significancia.

    Returns:
        Una fila por métrica con los promedios, la mediana de la diferencia, los bloques en los
        que el modelo tiene menor error y los iguales, el estadístico W, el valor p, el método
        (exacto si no hay ceros ni empates; si no, aproximación normal), el valor p ajustado con
        Holm y si el modelo es mejor que el control (p ajustado < alfa y mediana < 0).
    """
    filas = []
    for metrica in metricas_comparadas:
        tabla = tabla_bloques(metricas, valor=metrica)
        diferencia = tabla[modelo] - tabla[control]
        resultado = stats.wilcoxon(diferencia, zero_method=CEROS_WILCOXON, alternative="two-sided")
        exacto = bool((diferencia != 0).all() and not diferencia.abs().duplicated().any())
        filas.append(
            {
                "metrica": metrica,
                "promedio_modelo": tabla[modelo].mean(),
                f"promedio_{control}": tabla[control].mean(),
                "mediana_diferencia": diferencia.median(),
                "bloques_modelo_menor": int((diferencia < 0).sum()),
                "bloques_iguales": int((diferencia == 0).sum()),
                "estadistico_W": float(resultado.statistic),
                "p": float(resultado.pvalue),
                "metodo": "exacto" if exacto else "aproximación normal",
            }
        )
    confirmatoria = pd.DataFrame(filas).set_index("metrica")
    confirmatoria["p_holm"] = holm(confirmatoria["p"])
    confirmatoria[f"mejor_que_{control}"] = (confirmatoria["p_holm"] < alfa) & (
        confirmatoria["mediana_diferencia"] < 0
    )
    return confirmatoria
