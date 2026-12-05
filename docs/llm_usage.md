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
 modulo/evaluate
| 1 - Juan Sebastián Atis (@juanatis) | Revisión asistida del módulo de dataset y partición. Ejecución local de las cinco pruebas con pytest: 5 passed en 0.70 s. | Se utilizó ChatGPT como apoyo para configurar el entorno, comprender el código, verificar la separación de los datos y comprobar la existencia de los recortes. Se solucionó el bloqueo de PowerShell y se verificó el funcionamiento con OpenCV 5.1.0. No se modificó el código fuente original ni se regeneraron los recortes. |
| 2 · Emmanuel Parra Ocampo (@ZXemmp), características | Leí el código del módulo y lo entendí con ayuda de la IA. Las 10 pruebas del módulo pasaron en el computador de Harrison; yo no las corrí en el mío. | No cambié el código. Le pedí a la IA que me explicara qué hace cada parte del módulo y cómo subirlo. |
| 3 · Harrison Quitumbo Sánchez (@harrysanchez2204-netizen), entrenamiento | Sí, con ayuda de Claude Code (Claude Opus 5.5) el 5 dic 2026. Se leyó el código del módulo y se comprobó que los resultados guardados coinciden con lo que dice `docs/experiments.md`. Se volvieron a correr los 5 experimentos en otro computador y dieron casi lo mismo, con el mismo ganador (detalle en `docs/experiments.md`). En esta rama hay 15 pruebas. Con las imágenes descargadas pasan todas; sin ellas falla una, la del módulo 1 que revisa que las imágenes existan. Antes puse que eran 24, pero ese era el número del proyecto completo, y me equivoqué. Juan José encontró que el entrenamiento final fallaba con el Random Forest y ya lo arreglé. El modelo final no se volvió a entrenar. Este computador tiene una versión más nueva de la herramienta con la que se guardó el modelo: el modelo funciona para clasificar imágenes, pero muestra un aviso por la diferencia de versión | No se cambió el código. Se le pidió a la IA que revisara el módulo, que explicara en palabras sencillas cómo se separan las fotos para validar sin hacer trampa y por qué los ajustes se eligen solo con los datos de entrenamiento, que repitiera los experimentos y que preparara la rama `modulo/train` |
| 4 (@juanjose-gh) | Copió los 9 archivos del módulo (evaluate, predict, test_model y resultados) con ayuda de Claude Code (Claude Opus 5.5) y revisó las figuras de `results/figures/`. El asistente ejecutó `pytest tests/test_model.py -q` (5 dic 2026): en el repo del equipo da **ERROR de importación** (`No module named 'src.dataset'`, faltan los PR 1 y 2); en la copia local del coordinador, con datos y modelo, **2 passed** | Sin cambios al código. Pidió al asistente que explicara el código, por qué el test se evalúa una sola vez y cómo analizar los errores de `examples_errors.png` |
 main
| 5 | a confirmar | a confirmar |
| 6 | a confirmar | a confirmar |

## Añadido en la v2 del Examen 3 (4 dic 2026)
- Se pidió a la IA resolver tres fallos de la v1 (pies, personas sin detectar, zonas fijas). Buscó soluciones existentes: `rtmlib` (RTMPose, Apache-2.0) para las poses; clonó `AkshitGajera/PPE-Classification` y comprobó que solo trae un notebook con una CNN, sin código reutilizable. El código nuevo (`src/pose.py`, `zones_pose.py`, `eval_auto.py`, `app.py`, scripts) lo escribió la IA.
- Verificación: 24 pruebas; la v1 se reprodujo exacta (0,634) con el evaluador nuevo antes de comparar; decisiones en DEV, no en val.
- Un resultado negativo se conservó: la detección por teselas empeoró el macro-F1 y se descartó.
- Pendiente del equipo: revisar y poder explicar `src/zones_pose.py` y `scripts/final_v2.py`.
