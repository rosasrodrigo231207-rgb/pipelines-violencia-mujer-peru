# Publicación de la revisión

El proyecto mantiene los 15 commits anteriores y añade commits reales, separados por etapas, en la rama local mejoras-pipeline. La revisión se basa en el HEAD del ZIP suministrado (ebd0cb7). No presupone que el remoto siga en ese commit.

Destino: https://github.com/rosasrodrigo231207-rgb/pipelines-violencia-mujer-peru

La revisión contiene los 15 commits históricos y 12 mejoras diferenciadas publicadas en la rama mejoras-pipeline. Los archivos de entrega personal se generan localmente; no se incluyen nuevos datos personales en los archivos públicos. Los commits de la revisión reconstruida mediante GitHub conservan el contenido técnico, aunque sus identificadores no son los de la copia privada y se modificó el orden de documentación/resultados.

Si se trabaja desde el repositorio contenido en el ZIP, abrir una terminal en la raíz:

~~~bash
git status
git branch --show-current
git log --oneline -15
git fetch origin
git log --left-right --oneline origin/main...HEAD
git push -u origin mejoras-pipeline
~~~

Autenticarse en GitHub mediante la interfaz oficial o Git Credential Manager, sin colocar contraseñas ni tokens en el código. **No usar force push.** Revisar el historial remoto y, en GitHub, abrir una pull request de mejoras-pipeline hacia main. Comparar los cambios y fusionar solo cuando se haya verificado que el trabajo anterior se conserva. Verificar luego que el repositorio esté público, que main contenga README con las instrucciones, las tablas/figuras actualizadas, los datos y el historial.

No presentar aún el PDF de borrador: falta el enlace real del video público. Confirmar que la institución, el correo y el código sean los correctos antes de entregarlo.
