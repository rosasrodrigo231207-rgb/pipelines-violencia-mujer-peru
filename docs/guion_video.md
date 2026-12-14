# Guion del video (15 a 20 minutos, camara encendida todo el tiempo)

Regla: explica con tus palabras las diapositivas del curso; no las leas. Muestra tu cara
(camara) y la pantalla (diapositivas, Positron, GitHub) durante todo el video.

| Min | Que muestras | Que dices |
|---|---|---|
| 0:00-1:00 | Tu camara y la portada | Nombre, codigo, tema asignado: Preprocesamiento con pipelines |
| 1:00-6:00 | Diapositivas del curso | Que es un pipeline, para que sirve, `Pipeline`, `ColumnTransformer`, imputar, escalar, codificar. **Por que evita la fuga de datos (data leakage).** Explica con un ejemplo propio, no con el de clase |
| 6:00-8:00 | `README.md` en GitHub y carpeta `data/raw` | El problema: pronosticar denuncias por distrito y mes. La fuente: SIDPOL, Ministerio del Interior, datos reales 2018-2026. Por que importa en Puno |
| 8:00-10:00 | `src/02_limpieza.py` y `results/figures/eda_*.png` | Limpieza: ceros a la izquierda del UBIGEO, panel completo distrito-mes (49.6 % de ceros), distribucion muy asimetrica |
| 10:00-13:00 | `src/pipeline.py` | Recorre el pipeline: log1p + imputacion + escalado, mes ciclico (transformador propio), one-hot de departamento, TargetEncoder para 1,814 distritos |
| 13:00-16:00 | `src/05_modelado.py` y `results/tables/comparacion_escenarios.csv` | Comparacion ingenuo frente a pipeline, con las mismas pruebas. Lee la tabla con tus palabras |
| 16:00-17:00 | `results/figures/puno_real_vs_pred.png` y `importancia_permutacion.png` | Interpretacion para Puno: que tan bien pronostica, que variable pesa mas, donde se equivoca |
| 17:00-18:00 | `results/figures/wape_por_departamento.png` | Los 26 departamentos: donde el pipeline pronostica mejor y peor, y el lugar de Puno (puesto 15) |
| 18:00-19:30 | GitHub: lista de commits | Reproducibilidad: como se ejecuta (`pip install -r requirements.txt`, `python src/run_all.py`) y los commits por etapa |
| 19:30-20:00 | Camara | Conclusiones y limitaciones |

## Como grabar (OBS Studio)
1. Escena con **Captura de pantalla** + **Captura de dispositivo de video** (tu camara en una esquina).
2. Audio: microfono activado. Prueba 30 segundos antes.
3. Graba en MP4, 1080p. Duracion final entre 15:00 y 20:00.
4. Sube a YouTube con visibilidad **Publico** y pon el enlace en el PDF.
