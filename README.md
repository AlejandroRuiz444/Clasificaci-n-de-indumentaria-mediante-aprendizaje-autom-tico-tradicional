# Inspección de indumentaria de seguridad: SVM tradicional + detector de personas

Proyecto de Visión por Computador (Ingeniería Electrónica, 2026-2). Prototipo **académico**: reconoce la *apariencia* de casco, chaleco y botas (y su ausencia) y **no certifica** protección ni cumplimiento de normas de seguridad.

- **Examen 2** (etiqueta `examen-2`): clasificador tradicional HOG + HSV + SVM sobre recortes ya delimitados.
- **Examen 3** (etiqueta `examen-3`): YOLOX localiza personas, RTMPose da sus puntos del cuerpo y de ellos salen zonas que siguen la postura (cabeza, torso y una por bota); las clasifica un SVM tradicional (el del Examen 2, reentrenado en la v2 con recortes de zonas automáticas). Se compara con regiones delimitadas manualmente. La versión anterior (zonas fijas, SVM sin reentrenar) queda en la etiqueta `examen-3-v1`.
- **Plataforma web** (`streamlit run app.py`): sube una foto o video y muestra la persona, sus zonas y la clase de cada una; también clasifica un recorte y muestra los resultados.

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux: source .venv/bin/activate
pip install -r requirements.txt  # versiones exactas con las que se obtuvieron los resultados
```
Python 3.13.12, Windows 11, CPU (sin GPU). Los resultados de abajo se obtuvieron con estas versiones.

## Datos, modelos y procedencia

| Recurso | Origen | Licencia |
|---|---|---|
| Ultralytics Construction-PPE (1 000 imágenes, 12 clases, formato YOLO) | https://docs.ultralytics.com/datasets/detect/construction-ppe · zip: https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip (647 666 037 bytes) | CC BY 4.0 — *Ultralytics Construction-PPE Dataset, Ultralytics team, noviembre 2026* |
| RTMPose-m (body7, 17 puntos COCO) vía `rtmlib` 0.0.16; los pesos se descargan solos a `~/.cache/rtmlib` en el primer uso | https://github.com/Tau-J/rtmlib · modelo: https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip | Apache-2.0 (rtmlib y MMPose) |
| YOLOX (COCO), `object_detection_yolox_2022nov.onnx` (35 858 002 bytes, SHA-256 `c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063`) | https://github.com/opencv/opencv_zoo/raw/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx · YOLOX: https://github.com/Megvii-BaseDetection/YOLOX | Apache-2.0 (OpenCV Zoo y YOLOX) |

`src/detector.py` adapta el posprocesado de `opencv_zoo/models/object_detection_yolox/yolox.py` (Apache-2.0). No se usó código de otros repositorios. Referencias que se consultaron sin copiar código: `AkshitGajera/PPE-Classification` (sin licencia; usa una CNN, no aplica aquí), `zalandoresearch/fashion-mnist` (MIT).

## Reproducir todo

```bash
# 1. Datos (el zip no se sube al repo)
mkdir -p data/raw && curl -L -o data/raw/construction-ppe.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip
python -c "import zipfile; zipfile.ZipFile('data/raw/construction-ppe.zip').extractall('data/raw')"

# 2. Examen 2
python -m src.inspect_dataset              # conteos (docs/dataset_counts.md)
python -m src.dataset                      # recortes + data/splits/manifest.csv
python -m src.features cache 16            # HOG 16x16 + HSV -> data/cache/features_ppc16.npy
python -m src.train cv                     # experimentos 1-5, validación cruzada agrupada (solo train; ~40 min)
python -m src.train final "4_HOG+HSV_RBF"  # models/svm_ppe.joblib (10,7 MB)
python -m src.evaluate                     # evaluación ÚNICA en test -> results/
python -m src.predict ruta/recorte.jpg     # clasificar un recorte

# 3. Examen 3
mkdir -p models/detector && curl -L -o models/detector/yolox.onnx <URL del .onnx de la tabla>
python -m src.zones                        # proporciones de zona fijas (solo train)
python -m src.compare                      # v1: manual vs automático con zonas fijas -> results/
python -m src.pose train; python -m src.pose val   # caché de detecciones y poses (~10 min)
python scripts/dev_zonas.py; python scripts/dev_reentrenar.py   # decisiones en DEV (150 imágenes de train)
python scripts/final_v2.py                 # v2: ajuste con todo train y evaluación ÚNICA en val -> results/metrics/compare_v2.json
python -m src.video entrada.mp4 results/video/salida.mp4   # video anotado (v2)
python scripts/anotar_video.py data/videos/Clip3.mp4 data/splits/anotaciones_video.csv   # anotación manual en video (docs/videos.md)
python -m src.compare_video data/videos data/splits/anotaciones_video.csv                # manual vs automático en video
streamlit run app.py                       # plataforma web

pytest tests -q                            # 24 pruebas
```

## Cómo se evitó la fuga de datos
- `group_id` = imagen original: todos los recortes de una imagen están en una sola partición (prueba `tests/test_dataset.py`, con una mutación que comprueba que la verificación detecta una fuga).
- Partición oficial del dataset: test = las 200 imágenes `val`; los experimentos usan `GroupKFold(5)` sobre las 800 de `train`. El test se evaluó **una sola vez**, después de elegir el modelo.
- No hay imágenes idénticas entre `train` y `val` (SHA-256 del `manifest.jsonl` del dataset). **No se buscaron casi-duplicados** (el dataset mezcla imágenes capturadas y generadas); es una limitación.

## Resultados (todos de `results/`, generados por este código)

### Examen 2 — 10 clases, test = 2 407 recortes de 200 imágenes
Validación cruzada del train (macro-F1, 5 pliegues agrupados):

| # | Características | Clasificador | macro-F1 CV |
|---|---|---|---|
| 1 | HOG | SVM lineal | 0,622 ± 0,013 |
| 2 | HOG | SVM RBF | 0,703 ± 0,017 |
| 3 | HSV | SVM RBF | 0,599 ± 0,018 |
| **4** | **HOG + HSV** | **SVM RBF** | **0,781 ± 0,009** |
| 5 | HOG + HSV | Random Forest | 0,693 ± 0,020 |
| — | línea base (clase más frecuente), un pliegue | — | 0,034 |

**Test (modelo 4): accuracy 0,796, macro-F1 0,774.**

| clase | precisión | recall | F1 | ejemplos |
|---|---|---|---|---|
| helmet | 0,872 | 0,884 | 0,878 | 294 |
| no_helmet | 0,737 | 0,687 | 0,711 | 179 |
| vest | 0,907 | 0,941 | 0,924 | 340 |
| no_vest | 0,911 | 0,554 | 0,689 | 130 |
| boots | 0,791 | 0,865 | 0,826 | 481 |
| no_boots | 0,779 | 0,573 | 0,660 | 178 |
| gloves | 0,688 | 0,811 | 0,745 | 381 |
| no_gloves | 0,639 | 0,611 | 0,625 | 203 |
| goggles | 0,925 | 0,971 | 0,947 | 139 |
| no_goggle | 0,844 | 0,659 | 0,740 | 82 |

Matriz de confusión: `results/figures/confusion_matrix.png`. Ejemplos: `examples_hits.png`, `examples_errors.png`.

### Examen 3 — ROI manuales vs automáticas (6 clases, 1 589 casos en 200 imágenes `val`)

| Regiones | accuracy | macro-F1 |
|---|---|---|
| Manuales (cajas anotadas) | 0,897 | **0,875** |
| **v1**: YOLOX + zonas fijas, SVM del Examen 2 | 0,594 | 0,634 |
| YOLOX + zonas fijas, SVM reentrenado | 0,629 | 0,659 |
| YOLOX + zonas por pose, SVM del Examen 2 | 0,783 | 0,765 |
| **v2**: YOLOX + zonas por pose + SVM reentrenado | 0,811 | **0,802** |

F1 por clase v1 → v2: helmet 0,70 → 0,89 · no_helmet 0,55 → 0,77 · vest 0,92 → 0,92 · no_vest 0,81 → 0,78 · boots 0,45 → 0,88 · no_boots 0,37 → 0,59.
Origen del error en v2: 1 026 correctos con la zona cubierta, 335 con la zona sin cubrir la caja anotada (cobertura < 0,5; sobre todo pies, cobertura mediana 0,58), 118 errores del clasificador, 110 personas sin detectar (igual que en v1). Matrices: `results/figures/confusion_auto_v2.png`.

Cómo se decidió (sin mirar val): las decisiones se tomaron en **DEV** (150 imágenes de `train` apartadas, con un SVM que no las ve): zonas fijas 0,613 → pose 0,746 → pose + SVM reentrenado 0,803. En DEV también se descartaron (a) bajar el umbral del detector (0,2 a 0,5: casi sin efecto) y (b) detección por teselas 2×2, que recupera 15 personas pequeñas pero baja el macro-F1 a 0,794 y es 5 veces más lenta. Después se ajustó todo con las 800 imágenes de `train` y se evaluó **una vez** en `val`; las cuatro filas de la tabla son un diseño factorial fijado antes de ejecutar. Aviso: la v1 ya se había evaluado en `val` antes de crear la v2 (0,634, reproducido exacto), así que `val` no es "virgen" para el proyecto, aunque ninguna decisión de v2 se tomó con él.
Efecto sobre el Examen 2: el SVM reentrenado tiene macro-F1 0,767 sobre los recortes de `val` frente a 0,773 del original (recálculo directo con `model.predict`; la cifra oficial del Examen 2, 0,774, es la de `evaluate.py` con el modelo original, que sigue siendo el de la etiqueta `examen-2`).

Tiempos (CPU AMD Ryzen 9 270, mediana): detector 200 ms por imagen, **pose 21 ms por persona**, características 1,6 ms y SVM 2,5 ms por zona.

## Limitaciones (importantes)
- **La comparación del Examen 3 se hizo sobre imágenes `val` del dataset, no sobre videos.** Las "ROI manuales" son las cajas anotadas por Ultralytics, no anotadas por el equipo. El programa procesa video (`src/video.py`) y se probó con un clip sintético, pero **los videos de prueba propios y su anotación manual están pendientes**.
- La hipótesis de que el SVM sufría por entrenarse con cajas ajustadas y recibir franjas se probó: reentrenar con recortes de zonas automáticas sube el macro-F1 (0,765 → 0,802 con zonas por pose). Los recortes extra se etiquetan con las anotaciones del dataset (cobertura ≥ 0,5).
- `no_boots` sigue siendo la clase más débil (F1 0,59) y la cobertura de la zona de pies es baja (mediana 0,58). Las 110 personas sin detectar son pequeñas y lejanas (mediana ≈ 76 px de alto); la detección por teselas no lo resolvió.
- Las zonas por pose dependen de que RTMPose vea los puntos (si no, cae a proporciones fijas: 1 de 1 479 casos).
- Muchos recortes son muy pequeños y pixelados (el 38 % de `no_helmet` mide menos de 24 px de lado menor); las clases "sin equipo" se confunden con la prenda correspondiente.
- El dataset mezcla imágenes capturadas y generadas; no se estudió la diferencia entre ambas.
- Las puntuaciones del SVM son `decision_function`, no probabilidades calibradas.

## Documentación
`docs/methodology.md` (decisiones), `docs/experiments.md` (mediciones y experimentos), `docs/llm_usage.md` (uso de IA y verificación), `docs/contributions.md` (contribuciones), `docs/dataset_counts.md`.
