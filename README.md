# Preprocesamiento con pipelines: pronóstico de denuncias por violencia contra la mujer e integrantes del grupo familiar (Perú y Puno)

**Trabajo individual** · Ingeniería Estadística e Informática, UNA Puno

**Tema asignado: Semana 3 — Preprocesamiento con pipelines.** Trabajo individual, Segunda unidad.

## Pregunta y objetivo

¿Cuántas denuncias policiales registradas por violencia contra la mujer e integrantes del grupo familiar se pronostican para el siguiente mes en cada distrito conocido? El proyecto demuestra especialmente la diferencia entre ajustar el preprocesamiento antes de dividir los datos (fuga metodológica) y ajustarlo exclusivamente dentro de un Pipeline de scikit-learn con validación temporal. No mide prevalencia ni predice víctimas individuales.

## Datos y trazabilidad

Fuente: [SIDPOL, Policía Nacional del Perú, publicado por MININTER en la Plataforma Nacional de Datos Abiertos](https://www.datosabiertos.gob.pe/dataset/violencia-contra-la-mujer-y-los-integrantes-del-grupo-familiar-registrada-por-la-pnp). Licencia: Open Data Commons Attribution License. La copia incluida contiene 9 CSV de 2018 a noviembre de 2026, diccionario y metadato. Véase [atribución, metadatos y sumas SHA-256](data/raw/README.md).

| Indicador | Valor comprobado |
|---|---:|
| Registros originales | 97,825 |
| Denuncias registradas | 2,227,100 |
| UBIGEO observados durante todo el período | 1,814 |
| Panel distrito-mes desde primera observación | 173,254 |
| Filas elegibles para pronóstico | 171,440 |
| Categorías territoriales de SIDPOL | 26 |
| UBIGEO de Puno observados | 110 |

**Decisión:** un UBIGEO entra en el panel en su primer registro, que se utiliza como historia. Recién el mes siguiente es elegible para pronóstico. Se evita construir ceros para distritos todavía desconocidos. Una ausencia posterior al primer registro se considera cero *registrado*, hipótesis que no distingue falta de reporte de ausencia real de denuncias. Se conserva el total de denuncias originales y se reporta la cobertura por año. En prueba se excluyen las primeras apariciones y los distritos no conocidos a la fecha de cada pronóstico.

26 significa categorías de la fuente (incluye Lima Metropolitana, Región Lima y Callao), no 26 departamentos oficiales. Los UBIGEO se conservan como texto de seis dígitos.

## Cómo reproducirlo en Positron (Windows)

1. Instalar Python 3.12 y Positron. Abrir la carpeta raíz.
2. En la terminal PowerShell de Positron ejecutar:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\run_all.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

Linux/macOS:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_all.py
python -m unittest discover -s tests -v
~~~

En Positron, seleccionar el intérprete de la carpeta .venv. Los bloques con # %% permiten ejecutar por etapas (desde arriba hacia abajo); el comando anterior ejecuta todo automáticamente. Las figuras se guardan en results/figures para poder abrirlas en Positron. Se fijaron versiones directas del entorno validado con Python 3.12 y scikit-learn 1.8.0. El tiempo depende del equipo; ejecución comprobada en aproximadamente 78 segundos con dos hilos numéricos.

## Estructura y proceso de ciencia de datos

| Etapa | Archivo | Resultado |
|---|---|---|
| 1 | src/01_carga.py | Carga y validación del esquema original |
| 2 | src/02_limpieza.py | Panel, controles de calidad y conflictos geográficos |
| 3 | src/03_eda.py | Tablas y visualizaciones comparables |
| 4 | src/04_variables.py | Rezagos causales; cobertura evaluable |
| 5 | src/pipeline.py y src/05_modelado.py | Preprocesamiento y comparación de enfoques |
| 6 | src/06_validacion.py | CV temporal, búsqueda y selección del modelo |
| 7 | src/07_interpretacion.py | Importancia predictiva y resultados de Puno |
| 8 | src/08_departamentos.py | Comparación de categorías territoriales |
| 9 | src/09_pronostico.py | Pronóstico del mes posterior al último dato disponible |

En results/tables y results/figures se encuentran todos los resultados. models/pipeline_final.joblib corresponde al modelo evaluado (entrenado hasta 2024); models/pipeline_operativo.joblib corresponde al modelo reentrenado con toda la historia para el pronóstico futuro. Los modelos serializados se cargan solo si se confía en su origen.

## Enfoque estadístico: preprocesamiento con pipelines

- Variable objetivo: cantidad de denuncias registradas por distrito y mes.
- Predictores: lag1, lag2, lag12, promedio de tres meses anteriores, año, mes, categoría territorial y UBIGEO.
- Rezagos: desplazamiento por UBIGEO, siempre hacia atrás; se comprueba continuidad mensual. No se utiliza la cantidad del mes a pronosticar.
- ColumnTransformer permite aplicar distintos procesos: log1p de rezagos, imputación mediana con indicador de ausencia, StandardScaler, transformación cíclica del mes, OneHotEncoder territorial y TargetEncoderTemporal supervisado para UBIGEO.
- TargetEncoderTemporal es un transformador propio compatible con scikit-learn: para codificar una fila de entrenamiento usa la media suavizada de las etiquetas de meses estrictamente anteriores. En fit conserva el mapa de entrenamiento; en transform aplica ese mapa sin recibir las etiquetas de prueba. UBIGEO desconocido usa la media global de train.
- Se comparan Ridge e HistGradientBoosting, ambos con el mismo preprocesamiento y el objetivo en log1p. Las predicciones se devuelven en la escala original sin conteos negativos.
- Entrenamiento: hasta diciembre de 2024 (129,961 filas elegibles). Prueba temporal: enero 2025–noviembre 2026 (41,479 filas, 2,530 en Puno). Se utiliza la información observada hasta el mes anterior para cada pronóstico a un paso; no es un pronóstico recursivo de 23 meses.
- CV expansiva: validación en 2022, 2023 y 2024 con los años anteriores como train. GridSearchCV de HistGradientBoosting dentro de la validación, selección del modelo por MAE medio CV (no por test). Se evita early stopping aleatorio.

### Demostración de fuga

El escenario 1 mezcla observaciones pasadas y futuras y ajusta el preprocesador sobre todo el conjunto. En el escenario 2 se mantiene la división temporal, pero se ajusta el preprocesador y el mapa supervisado usando incluso las etiquetas de prueba: es deliberadamente incorrecto. En el escenario 3 se ajusta el pipeline únicamente con train y el encoder interno excluye el mes codificado. Los escenarios 2 y 3 tienen las mismas filas de prueba y los mismos transformadores/modelos; el enfoque incorrecto también pierde el cross-fit temporal, por lo que no es una estimación aislada de una única fuente de fuga. No se exige que la fuga mejore todas las métricas de todas las zonas.

## Resultados reales de la ejecución

### Comparación en prueba temporal
MAE en denuncias por distrito-mes; menor es mejor.

| Escenario | Modelo | Perú | Puno |
|---|---|---:|---:|
| Ingenuo (fuga) | Ridge | 2.384 | 1.448 |
| Ingenuo (fuga) | HistGradientBoosting | 2.266 | 1.180 |
| Pipeline | Ridge | 2.396 | 1.140 |
| Pipeline | HistGradientBoosting | 2.307 | 1.148 |
| Referencia | Repetir mes anterior | 2.544 | 1.358 |
| Referencia | Mismo mes año previo (respaldo lag1) | 3.255 | 1.924 |

El MAE CV de Ridge fue 2.6284, frente a 2.7094 del mejor HistGradientBoosting de la búsqueda. Por eso el modelo final es **Ridge(alpha=1.0)**, incluso aunque HistGradientBoosting tenga menor MAE nacional retrospectivo: elegir por la prueba sería una fuga de selección.

![Comparación MAE](results/figures/comparacion_mae.png)

| Métrica de prueba | Perú: Ridge | Perú: lag1 | Puno: Ridge | Puno: lag1 |
|---|---:|---:|---:|---:|
| MAE | 2.396 | 2.544 | 1.140 | 1.358 |
| RMSE | 8.094 | 7.252 | 2.771 | 3.095 |
| R² | 0.9581 | 0.9664 | 0.9480 | 0.9351 |
| WAPE distrital (%) | 23.45 | 24.89 | 35.37 | 42.11 |

**Interpretación:** el MAE disminuye 5.81% en Perú y 16.01% en Puno frente a lag1. El RMSE nacional y R² nacional siguen favoreciendo a la referencia; el modelo no gana en todo. En Puno mejora las cuatro métricas.

### Puno y territorio

- WAPE total mensual de Puno: 6.93% (referencia: 7.54%); puesto 7 de 26 categorías territoriales por ese indicador. A nivel distrito, WAPE 35.37%. Los errores agregados pueden compensarse; no significan precisión distrital equivalente.
- Sesgo acumulado en Puno: -3.67% (subestimación).
- MAE mejora en 24 de 26 categorías; no mejora en Lima Metropolitana ni Callao.
- Importancia por permutación: lag1, lag2 y UBIGEO aportan más. No es causalidad; predictores correlacionados pueden interactuar y producir importancias negativas.

![Puno, observado frente a pronóstico](results/figures/puno_real_vs_pred.png)

### Pronóstico futuro, separado de la prueba

Reentrenamiento posterior con todos los datos elegibles hasta noviembre de 2026. La etapa 9 construye diciembre de 2026 sin usar un objetivo observado. Predicción puntual agregada: aproximadamente 19,226 denuncias registradas en los 1,814 distritos conocidos de Perú, de las cuales 326 corresponden a Puno. No son cifras observadas y no incluyen distritos desconocidos. Se aúnan los pronósticos puntuales calculados sin redondear.

Los CSV de pronósticos se ubican en results/tables. Los rangos p10–p90 son cuantiles empíricos de errores de la prueba histórica, por magnitud de predicción; no constituyen intervalos garantizados ni deben sumarse para formar intervalos departamentales.

## Limitaciones y uso responsable

- Son registros policiales agregados, no casos prevalentes, víctimas únicas ni todos los hechos de violencia; subregistro y cambios de denuncia pueden afectar resultados.
- El panel usa primera observación como criterio operativo de disponibilidad; no equivale a fecha de creación administrativa del distrito. No se dispone de padrón histórico independiente.
- Ceros posteriores a la primera aparición son una hipótesis, no ausencia de violencia.
- Las cifras brutas de 2026 están incompletas (11 meses): EDA compara períodos equivalentes.
- Comparar con la versión anterior del proyecto no es una comparación estricta de desempeño: cambió el universo evaluable y el método de codificación.
- No utilizar pronósticos para reducir atención o excluir territorios. Complementar con fuentes de atención, población y contexto local; no se atribuyen causas a las variables.
- El video y su enlace real deben ser aportados por el estudiante; véase docs/guion_video.md. Después de publicarlo, generar la entrega con python docs/generar_pdf.py --video "https://youtu.be/ID_REAL" e introducir los datos del estudiante de forma local cuando se soliciten. El PDF personal no se versiona.
