# Registro de uso de LLMs

Herramienta: **Claude Code** (Anthropic, modelo Claude Sonnet 5.5) dentro de VS Code, en una sola sesión de trabajo del 1 al 4 dic 2026. **Una IA escribió el código de este repositorio** a partir de la guía del equipo; no se afirma autoría manual. El equipo debe revisarlo, poder explicarlo y completar las filas marcadas "a confirmar".

## Qué se delegó

| Tarea | Resultado | Cómo se verificó |
|---|---|---|
| Investigar el dataset y los repositorios de referencia | Se encontró que `AkshitGajera/PPE-Classification` no contiene el dataset (es un notebook con MobileNetV2, sin licencia) y que el dataset real es Ultralytics Construction-PPE, CC BY 4.0 | Consultas a la API de GitHub y a la documentación de Ultralytics; el zip se comprobó por tamaño exacto (647 666 037 bytes) y con `testzip`; las cifras de cajas (14 863) coinciden con la documentación |
| Elegir el detector | YOLOX de OpenCV Zoo (Apache-2.0) en lugar de la biblioteca de Ultralytics (AGPL-3.0) | Licencias leídas en GitHub; el modelo descargado se validó contra las cajas `Person` del dataset (recall 0,79, precisión 0,96 en 60 imágenes) |
| `dataset.py`, `features.py`, `train.py`, `evaluate.py`, `predict.py`, `detector.py`, `zones.py`, `compare.py`, `video.py` | Código del proyecto | 21 pruebas con `pytest`; cifras impresas por el propio código; el recuento de recortes (12 072) se contrastó con una cuenta independiente (14 863 − 2 443 − 348) |
| Documentación | README, metodología, experimentos | Cada cifra se copió de `results/` o de la salida de una ejecución |

## Errores de la IA y de la guía que se encontraron y corrigieron
1. **La guía del equipo tiene código que no corre:** `load_dataset` recibía una tabla donde esperaba una ruta, y `cv=3` aleatorio mezcla recortes de una misma foto entre entrenamiento y validación. Se reescribió con `GroupKFold`.
2. **Un monitor de espera terminó antes de tiempo** y la IA casi dio por completa una descarga de 264 MB sobre 647 MB; se detectó al comparar el tamaño con el esperado y se esperó la descarga real.
3. **El primer ajuste del SVM tardaba 7 minutos y el modelo pesaría ~480 MB**; la rejilla completa de la guía habría tomado más de 9 horas. Se cambió a HOG 16×16 + PCA tras medir las alternativas.
4. **Primera corrida de validación cruzada con óptimos en el borde de la rejilla y tiempos inflados por exceso de hilos.** Se repitió con rejillas más amplias; el resultado no cambió.
5. Un análisis de errores redactado a primera vista decía "etiquetado `helmet`"; al mirar la imagen era `no_helmet`. Corregido.

## Limitaciones del trabajo hecho con IA
- Los videos de prueba propios y su anotación manual **no los hizo la IA ni están hechos**; la comparación del Examen 3 usa imágenes `val` con cajas anotadas por Ultralytics (ver README).
- El análisis de errores se basó en una muestra de 24 errores, no en los 492.
- No se verificó independientemente la calidad de las anotaciones del dataset.

## Registro por integrante (a confirmar por cada uno)
| Integrante | ¿Revisó y ejecutó el código de su módulo? | ¿Qué cambió o preguntó? |
|---|---|---|
| 1 - Juan Sebastián Atis (@juanatis) | Revisión asistida del módulo de dataset y partición. Ejecución local de las cinco pruebas con pytest: 5 passed en 0.70 s. Posteriormente, se verificó la corrección solicitada por el coordinador: 5 pruebas aprobadas con imágenes y 4 aprobadas, 1 omitida sin imágenes. Las 17 pruebas disponibles del proyecto también pasaron en 9.60 s. | Se utilizó ChatGPT como apoyo para configurar el entorno, comprender el código, verificar la separación de los datos y comprobar la existencia de los recortes. Se solucionó el bloqueo de PowerShell y se verificó el funcionamiento con OpenCV 5.1.0. No se modificó el código fuente original ni se regeneraron los recortes. A solicitud del coordinador, se modificó la función `test_crop_files_exist` para omitir la prueba cuando no existen imágenes procesadas. Se verificaron ambos escenarios y se restauraron los datos locales. |
| 2 · Emmanuel Parra Ocampo (@ZXemmp), características | Leí el código del módulo y lo entendí con ayuda de la IA. Las 10 pruebas del módulo pasaron en el computador de Harrison; yo no las corrí en el mío. | No cambié el código. Le pedí a la IA que me explicara qué hace cada parte del módulo y cómo subirlo. |
| 3 · Harrison Quitumbo Sánchez (@harrysanchez2204-netizen), entrenamiento | Sí. Revisé el código de mi módulo con ayuda de la IA y comprobé que los resultados coinciden con lo que dice `docs/experiments.md`. Volví a correr los 5 experimentos en mi computador y dieron casi lo mismo, con el mismo ganador. Con las imágenes descargadas pasan las 15 pruebas; sin ellas falla una, la del módulo 1, que revisa que las imágenes existan. Mi computador tiene versiones más nuevas de las herramientas, así que el modelo funciona igual pero muestra un aviso. | Con ayuda de la IA corregí los errores que encontró Juan José en la revisión: el entrenamiento final fallaba con el Random Forest, había puesto mal el número de pruebas (24) y faltaba aclarar qué partes del documento eran de otros módulos. Solo cambió una línea del código, y el modelo final no se volvió a entrenar. |
| 4 (@juanjose-gh) | Copió los 9 archivos del módulo (evaluate, predict, test_model y resultados) con ayuda de Claude Code (Claude Opus 5.5) y revisó las figuras de `results/figures/`. El asistente ejecutó `pytest tests/test_model.py -q` (5 dic 2026): en el repo del equipo da **ERROR de importación** (`No module named 'src.dataset'`, faltan los PR 1 y 2); en la copia local del coordinador, con datos y modelo, **2 passed** | Sin cambios al código. Pidió al asistente que explicara el código, por qué el test se evalúa una sola vez y cómo analizar los errores de `examples_errors.png` |
| 5 - @Yohan205 | Yohan confirmó que revisó el módulo y puede explicarlo. Pruebas específicas: `tests/test_zones.py tests/test_zones_pose.py -q`, 7 passed en 0.74 s con `.venv`. La suite completa: 21 passed, 1 failed; `tests/test_dataset.py::test_crop_files_exist` no encuentra recortes locales en `data/processed`. | Se copiaron los 13 archivos indicados por PROMPT_5 sin modificar su contenido. Se pidió a Codex ejecutar PROMPT_5 y explicar detector, pose, zonas y video. |
| 6 | a confirmar | a confirmar |

## Añadido en la v2 del Examen 3 (4 dic 2026)
- Se pidió a la IA resolver tres fallos de la v1 (pies, personas sin detectar, zonas fijas). Buscó soluciones existentes: `rtmlib` (RTMPose, Apache-2.0) para las poses; clonó `AkshitGajera/PPE-Classification` y comprobó que solo trae un notebook con una CNN, sin código reutilizable. El código nuevo (`src/pose.py`, `zones_pose.py`, `eval_auto.py`, `app.py`, scripts) lo escribió la IA.
- Verificación: 24 pruebas; la v1 se reprodujo exacta (0,634) con el evaluador nuevo antes de comparar; decisiones en DEV, no en val.
- Un resultado negativo se conservó: la detección por teselas empeoró el macro-F1 y se descartó.
- Pendiente del equipo: revisar y poder explicar `src/zones_pose.py` y `scripts/final_v2.py`.
