# Preprocesamiento con pipelines: pronóstico de denuncias por violencia contra la mujer (Perú y Puno)

**Autor:** Rodrigo Claudio Rosas Tuni (código 231207) · Ingeniería Estadística e Informática, UNA Puno
**Tema asignado:** Semana 3, Preprocesamiento con pipelines

## Problema
Pronosticar cuántas denuncias por violencia contra la mujer e integrantes del grupo familiar
habrá en un distrito el mes siguiente. Sirve para decidir dónde reforzar la atención. El
trabajo muestra cómo un **Pipeline** de scikit-learn evita la fuga de datos (*data leakage*)
al preprocesar, y se interpreta el resultado para **Puno**.

## Datos reales
- **Fuente:** Sistema de Denuncias Policiales (SIDPOL), Policía Nacional del Perú, publicado por el
  Ministerio del Interior como datos abiertos. Dataset "Violencia contra la mujer e integrantes del grupo familiar" (Ley N.° 30364).
- **Licencia:** Open Data Commons Attribution License. Versión 1.1, última actualización 2026-12-11.
- **Contenido:** 9 archivos anuales (2018 a 2026, este último hasta noviembre). Cada fila es año, mes,
  distrito (UBIGEO) y cantidad de denuncias. 97,825 filas, 1,814 distritos, 26 departamentos.
- Archivos originales y metadato en `data/raw/`.

## Estructura
```
data/raw/        datos originales (no se modifican)
data/processed/  panel distrito-mes limpio
src/             01_carga, 02_limpieza, 03_eda, 04_variables, pipeline, 05_modelado,
                 06_validacion, 07_interpretacion, 08_departamentos, run_all
results/         figures/ y tables/ generadas por los scripts
models/          pipeline_final.joblib
docs/            guion del video y generador del PDF de entrega
```

## Cómo reproducirlo (en Positron)
1. Instala Python 3.11 o superior y **Positron**. Clona o descarga este repositorio.
2. En Positron: **File > Open Folder** y abre la carpeta del proyecto.
3. Abre una terminal en Positron (**View > Terminal**) y crea el entorno:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows (PowerShell); en Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. Selecciona el intérprete `.venv` (arriba a la derecha, **Select Interpreter**).
5. Ejecuta todo, de la carga a la interpretación:
   ```
   python src/run_all.py
   ```
   Tarda menos de dos minutos. Los resultados quedan en `results/`. Semilla fija (42).
6. Para ir paso a paso, abre un script de `src/` (por ejemplo `05_modelado.py`) y usa **Run Cell** en cada bloque
   `# %%`. Las variables aparecen en el panel *Variables* de Positron.

## Método
1. **Limpieza:** el UBIGEO pierde el cero inicial (21806 en vez de 021806) y se corrige; no hay nulos ni duplicados.
   Se arma un **panel completo** distrito-mes (194,098 filas): si un distrito no aparece en un mes, se toma como 0 denuncias
   (49.6 % de ceros; 57.2 % en Puno).
2. **Variables:** rezagos que solo miran el pasado (`lag1`, `lag2`, `lag12`, `media3`), año, mes, departamento y distrito.
3. **Pipeline** (`src/pipeline.py`): `log1p` + imputación por mediana con indicador + estandarizado; mes cíclico
   (transformador propio); one-hot del departamento; `TargetEncoder` para los 1,814 distritos; modelo Ridge o
   HistGradientBoosting; el objetivo se modela en `log1p`. Todo ajustado solo con entrenamiento.
4. **Validación temporal:** se entrena con 2018-2024 y se prueba con 2025-2026. Dentro del entrenamiento, validación
   cruzada de ventana expansiva (valida 2022, 2023 y 2024) y búsqueda de hiperparámetros dentro del pipeline.

## Resultados (prueba 2025-2026, denuncias por distrito y mes)
| Escenario | Modelo | MAE Perú | RMSE Perú | MAE Puno |
|---|---|---|---|---|
| 2. Ingenuo (preprocesa todo antes de dividir), prueba temporal | HistGradientBoosting | 2.309 | 7.973 | 1.204 |
| 3. **Pipeline**, prueba temporal | HistGradientBoosting | 2.345 | 8.035 | 1.237 |
| 3. **Pipeline**, prueba temporal | Ridge | 2.602 | 8.678 | 1.608 |
| Pipeline + búsqueda de hiperparámetros | HistGradientBoosting | 2.323 | 7.876 | 1.237 |
| Referencia: repetir el mes anterior | sin modelo | 2.529 | 7.231 | 1.358 |

Tabla completa en `results/tables/comparacion_escenarios.csv`. El escenario 1 (ingenuo con división aleatoria) usa otra
prueba y no es comparable con los demás.

## Interpretación
- **La fuga de datos se midió, y fue pequeña.** El enfoque ingenuo sale apenas mejor en MAE (2.309 contra 2.345 en Perú),
  como era de esperar si ve la prueba al preprocesar. Aquí pesa poco porque el modelo ya tiene los rezagos; en otros datos puede pesar mucho más.
  Por eso el pipeline es el procedimiento correcto: su resultado es el que se obtendría al usar el modelo en la práctica.
- **El modelo mejora al pronóstico simple en MAE** (2.345 contra 2.529 en Perú; 1.237 contra 1.358 en Puno), pero **no en RMSE**:
  repetir el mes anterior tiene RMSE menor (7.231 contra 8.035), es decir, comete menos errores grandes en los distritos más grandes (Lima).
- **Variables más importantes** (`results/tables/importancia_permutacion.csv`): el distrito (UBIGEO) y el mes anterior (`lag1`).
  El año casi no aporta.
- **Puno (distritos):** los errores absolutos se concentran en Juliaca y Puno ciudad (MAE de 20.6 y 12.6 denuncias al mes), los dos
  distritos con más denuncias. En términos relativos (WAPE), Juliaca y Puno ciudad tienen 22.7 % y 15.0 %, y los distritos pequeños entre 27 % y 58 %
  (`results/tables/puno_top10_distritos.csv`).

## Resultados por departamento (los 26) y Puno
El mismo pipeline, entrenado con todo el país, se evalúa en cada departamento con la prueba 2025-2026
(`src/08_departamentos.py`, `results/tables/resultados_por_departamento.csv`).
- **Error del total mensual de cada departamento (WAPE):** va de 3.5 % en Lima Metropolitana a 19.4 % en Madre de Dios.
  **Puno queda en el puesto 15 de 26, con 7.6 %** (a nivel de distrito, 38.4 %, porque los conteos por distrito son pequeños).
- **Frente a repetir el mes anterior**, el MAE del modelo mejora en 24 de 26 departamentos. En **Puno mejora solo 8.9 %**, una de las mejoras más
  bajas del país. No mejora en Lima Metropolitana (-14.9 %) ni en Ucayali (-4.7 %).
- Figuras: `results/figures/wape_por_departamento.png` y `results/figures/mejora_vs_referencia_por_departamento.png`.

## Limitaciones
- Son **denuncias registradas por la policía**, no el total de hechos de violencia. Mide el registro, no la violencia real.
- Se asume que un distrito-mes ausente es 0 denuncias.
- 2026 llega hasta noviembre. 2020 (pandemia) está en el entrenamiento.
- Los rezagos usan el valor real del mes anterior (pronóstico a un mes), no pronósticos encadenados.
