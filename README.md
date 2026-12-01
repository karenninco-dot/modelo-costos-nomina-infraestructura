# Modelo predictivo de costos de nómina para proyectos de infraestructura en Colombia

Repositorio del trabajo de grado de la Maestría en Ciencia de Datos de la Universidad Pontificia Bolivariana (Medellín), elaborado por Karen Giselle Ninco Losada y dirigido por John Fernando Vargas Buitrago.

## De qué trata

El proyecto proyecta el flujo de caja de la nómina de cada centro de costo de una empresa de ingeniería de infraestructura para los tres meses siguientes al último mes cerrado. Para hacerlo, usa los informes de nómina del ERP y la información de control de costos. El total de la empresa es la suma de los centros de costo. El trabajo siguió la metodología CRISP-DM.

- **Modelo seleccionado:** gradient boosting ajustado con un algoritmo genético y refinado después. Proyecta el costo por persona en logaritmo y lo multiplica por el personal del mes.
- **Evaluación:** validación cruzada anidada con orígenes de pronóstico que avanzan, un periodo de prueba de agosto de 2025 a julio de 2026 y los meses de agosto a octubre de 2026. En los tres periodos se comparó con dos reglas de referencia (modelo base).
- **Tablero SIAN:** construido en Power BI, muestra el costo histórico, la proyección de los tres meses siguientes y el seguimiento de lo proyectado frente a lo pagado.

El documento del trabajo de grado presenta el desarrollo completo, los resultados y sus limitaciones.

## Datos

Los datos de nómina y de control de costos **no se incluyen en el repositorio**, por la confidencialidad de la información de la organización y porque los extractos originales contienen datos personales. La carpeta `data/` está excluida del control de versiones. Los notebooks conservan sus salidas: tablas y gráficos calculados por centro de costo y mes, sin datos de personas.

## Estructura

```
conf/data_preparation/   Diccionario de conceptos de nómina y tabla de nombres equivalentes
notebooks/               Notebooks de cada etapa, numerados en el orden en que se desarrollaron
src/data/                Lectura y consolidación de la nómina, integración con control de costos,
                         construcción de variables y entrada del modelo
src/model/               Reglas del modelo base, métricas, preprocesamiento, formas de proyectar,
                         espacios de búsqueda, búsqueda de hiperparámetros, validación cruzada
                         anidada, stacking, pruebas de hipótesis y modelo final
src/pipelines/training_pipeline/   Programas de la búsqueda anidada, el stacking y el refinamiento
tests/                   Pruebas automáticas de los módulos, con datos ficticios
data/                    Capas de datos 01 a 08 (no incluidas)
```

## Notebooks por fase de CRISP-DM

| Fase | Notebooks |
|---|---|
| Comprensión de los datos | `01` Obtención de los datos · `02.1`, `02.2` Exploración inicial de la nómina y de control de costos · `03.1`, `03.2`, `03.3` Análisis univariable, bivariable y multivariable |
| Preparación de los datos | `04.1` Construcción e integración del consolidado · `04.2` Ingeniería de variables · `04.3` Selección de variables, partición y preprocesamiento |
| Modelado | `05.1` Modelo base · `05.2` Entrenamiento con configuración estándar · `05.3` Ajuste, selección y evaluación en la validación cruzada anidada · `05.4` Refinamiento y evaluación final |
| Evaluación | `05.3`, `05.4` Pruebas de hipótesis y evaluación en la prueba · `06.1` Interpretación de las variables · `06.2` Análisis de los errores · `06.3` Sensibilidad al personal planificado · `07.2` Proyección y comparación con los meses nuevos · `07.3` Error por centro y del total en tres periodos |
| Despliegue | `07.1` Preparación de la nómina de los meses nuevos · `07.4` Proyección para el tablero · `08.1` Base histórica del tablero |

## Cómo instalar y ejecutar las pruebas

Requisitos: Python 3.12 y [uv](https://github.com/astral-sh/uv).

```bash
make install_env   # crea el ambiente con uv e instala pre-commit
make test          # ejecuta las pruebas automáticas con cobertura
```

Las pruebas usan datos ficticios, así que se pueden ejecutar sin los datos de la organización. Para volver a ejecutar los notebooks se necesitan los archivos de `data/`, que no se publican.

## Origen

El repositorio se creó a partir de la plantilla de proyectos de ciencia de datos de Jose R. Zapata ([template-data-science-container](https://github.com/JoseRZapata/template-data-science-container)).
