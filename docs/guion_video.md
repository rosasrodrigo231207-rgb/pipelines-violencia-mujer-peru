# Guion de exposición individual — 18 a 19 minutos

Semana 3. Identifica tu nombre, código y número de lista durante la exposición.
**Cámara encendida de principio a fin; video público de YouTube.** Usa las diapositivas reales del curso como apoyo y explica los conceptos con tus propias palabras. Este guion es una orientación, no un texto para leer.

| Minuto | Mostrar en cámara/pantalla | Qué explicar y demostrar |
|---|---|---|
| 0:00–1:00 | Portada y objetivo | Tema asignado y pregunta: ¿cuántas denuncias registradas tendrá cada distrito el próximo mes? |
| 1:00–5:00 | Diapositivas del curso | Qué es preprocesamiento, fit, transform, fit_transform, Pipeline y ColumnTransformer. Fuga con un ejemplo breve propio. |
| 5:00–7:00 | Positron: data/raw, 01_carga.py, fuente oficial | Datos reales, unidad distrito-mes, variable objetivo, por qué denuncias no equivalen a prevalencia. |
| 7:00–9:00 | 02_limpieza.py, 03_eda.py y figuras | UBIGEO como identificador, ausencia asumida como cero solo desde el primer registro, diferencias de cobertura, comparación enero–noviembre. |
| 9:00–12:00 | 04_variables.py y pipeline.py | Rezagos 1, 2, 12 y media3; log1p, imputación, escalado, mes cíclico, one-hot y encoder temporal; enfatizar que cada mes excluye su etiqueta y las futuras. |
| 12:00–15:00 | 05_modelado.py, gráfico MAE y 06_validacion.py | Contrastar ingenuo con fuga frente a pipeline en idéntica prueba; explicar CV expansiva y MAE, RMSE y R². Mostrar el resultado real de la ejecución. |
| 15:00–17:00 | 07_interpretacion.py, 08_departamentos.py y figuras | Interpretar Puno y territorio; comparar referencia, errores absolutos y agregados. Importancia predictiva no significa causalidad. |
| 17:00–18:00 | 09_pronostico.py y CSV futuro | Mostrar que se predice el siguiente mes sin conocer su cantidad; rangos empíricos no son intervalos garantizados. |
| 18:00–19:00 | Historial Git, README, conclusiones | Mostrar commits por etapa, reproducibilidad en Positron y limitaciones; mantener cámara encendida. |

## Antes de grabar
1. Abrir la carpeta en Positron, seleccionar el intérprete y ejecutar python src/run_all.py.
2. Abrir las figuras y tablas; entender cada resultado y poder explicar una limitación sin leer.
3. Ejecutar python -m unittest discover -s tests -v y mostrar pruebas de ausencia de fuga.
4. Verificar pantalla + cámara + micrófono; grabar 15–20 minutos.
5. Subir a YouTube con visibilidad **Pública**, revisar que se vea la cámara y que se reproduzca sin iniciar sesión.
6. Generar el PDF con el enlace real e introducir los datos personales en las preguntas de la terminal local: python docs/generar_pdf.py --video "https://youtu.be/ID_REAL".
7. Comprobar los dos hipervínculos, cargar el PDF en el aula virtual y publicarlo en el foro.
