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
| 1 | a confirmar | a confirmar |
| 2 | a confirmar | a confirmar |
| 3 · Harrison Quitumbo Sánchez (@harrysanchez2204-netizen), entrenamiento | Revisado con ayuda de Claude Code (Claude Opus 5.5) el 5 dic 2026. Se leyeron `src/train.py`, `docs/experiments.md` y los dos `scripts/exp_*.py`. Se ejecutó solo `import src.train` (sin error). **No se reentrenó** (exige los datos y ~40 min). Se comprobó que `cv_experiments.json` coincide con la tabla de `docs/experiments.md` (macro-F1, desviación y parámetros de los 5 experimentos) y que `models/svm_ppe.joblib` guarda el experimento `4_HOG+HSV_RBF` con las 10 clases (10,2 MB). Cargar el modelo completo requiere scikit-learn 1.5.2: con 1.9.1 (Python 3.14) aparece `InconsistentVersionWarning` y falla al mostrarlo | No se cambió código. Se le pidió a la IA revisar el módulo, explicar GroupKFold y la selección de parámetros solo con train, y preparar la rama `modulo/train` |
| 4 | a confirmar | a confirmar |
| 5 | a confirmar | a confirmar |
| 6 | a confirmar | a confirmar |

## Añadido en la v2 del Examen 3 (4 dic 2026)
- Se pidió a la IA resolver tres fallos de la v1 (pies, personas sin detectar, zonas fijas). Buscó soluciones existentes: `rtmlib` (RTMPose, Apache-2.0) para las poses; clonó `AkshitGajera/PPE-Classification` y comprobó que solo trae un notebook con una CNN, sin código reutilizable. El código nuevo (`src/pose.py`, `zones_pose.py`, `eval_auto.py`, `app.py`, scripts) lo escribió la IA.
- Verificación: 24 pruebas; la v1 se reprodujo exacta (0,634) con el evaluador nuevo antes de comparar; decisiones en DEV, no en val.
- Un resultado negativo se conservó: la detección por teselas empeoró el macro-F1 y se descartó.
- Pendiente del equipo: revisar y poder explicar `src/zones_pose.py` y `scripts/final_v2.py`.
