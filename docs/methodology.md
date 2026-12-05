# Metodología y decisiones

## Problema y alcance
Clasificar casco, chaleco y botas (y su ausencia) más guantes y gafas, a partir de recortes de imagen, con aprendizaje automático tradicional (Examen 2), y llevarlo a video con un detector de personas preentrenado (Examen 3). Es un prototipo académico; reconocer una prenda por su apariencia no certifica su capacidad de protección.

## Examen 2
| Decisión | Detalle | Motivo |
|---|---|---|
| Dataset | Ultralytics Construction-PPE, CC BY 4.0, formato YOLO | Trae clases "sin equipo" (`no_*`), que el Examen 3 necesita |
| Clases | 10: `helmet, no_helmet, vest, no_vest, boots, no_boots, gloves, no_gloves, goggles, no_goggle`. Se excluyen `Person` y `forklift` | No son prendas. Conteos por clase en `dataset_counts.md` |
| Recortes | Una caja → un recorte, sin relleno, JPEG calidad 95. 12 072 recortes de 990 imágenes. No se filtra por tamaño; `ancho` y `alto` quedan en el manifiesto | Filtrar a 24 px quitaba el 38 % de `no_helmet` |
| `group_id` | Imagen original | Los recortes de una imagen son casi idénticos entre sí |
| Partición | Oficial: test = 200 imágenes `val`; train = 800. Regla aplicada: la clase con menos ejemplos en test (`no_goggle`: 82 cajas, 56 imágenes) supera el mínimo de 15 cajas y 5 imágenes definido de antemano | Conserva la partición del dataset |
| Preprocesado | Lado largo a 128 px y relleno gris hasta cuadrar (no se estira) | No deformar chalecos y botas |
| Características | HOG (9 orientaciones, bloques 2×2) + histograma HSV 8×8×8 normalizado L1 | Bordes/forma + color |
| Tamaño de celda HOG | **16×16** (1 764 valores) en lugar de 8×8 (8 100) | Ver `experiments.md`: mejor macro-F1, ajuste ~4× más rápido y modelo que cabe en GitHub |
| Clasificador | `StandardScaler` → `PCA(256)` → `SVC(rbf, class_weight="balanced")` | PCA reduce 2 276 a 256 valores; ajuste de 7 s y modelo de 10,7 MB |
| Selección | `GridSearchCV` con `GroupKFold(5)` sobre train, `scoring="f1_macro"`; rejilla de `C` (1–1000) y `gamma` (centrada en el `scale` de sklearn) | Sin tocar el test |
| Evaluación | Una sola vez sobre test | Evita ajustar al test |

Cambios respecto a la guía del equipo: relleno en vez de estirar, HSV con L1, HOG 16×16, PCA, `GroupKFold` en lugar de `cv=3`, y `load_dataset` reescrito (el original pasaba una tabla donde esperaba una ruta).

## Examen 3
| Decisión | Detalle |
|---|---|
| Detector | YOLOX (COCO) de OpenCV Zoo con `cv2.dnn`; **solo clase `person`**. No clasifica prendas |
| Zonas | Cabeza (≈ 29–72 % del ancho, 1–16 % de la altura), torso (11–94 % / 16–55 %), pies (todo el ancho, 87–99 %), proporciones relativas a la caja de persona, medianas de 1 890 / 1 912 / 2 566 cajas de **train** (`results/metrics/zone_proportions.json`) |
| Clasificación por zona | Se reutiliza el SVM del Examen 2 sin reentrenar; el máximo de `decision_function` se toma solo entre las clases de la zona (cabeza: helmet/no_helmet, torso: vest/no_vest, pies: boots/no_boots) |
| Guantes y gafas | Fuera del Examen 3: demasiado pequeños para sacarlos de la caja de una persona |
| Comparación | Casos = cajas anotadas de esas 6 clases cuyo centro cae en una persona anotada, en las 200 imágenes `val`. Manual: recorte de la caja anotada. Automático: persona detectada (IoU ≥ 0,5 con la anotada) → zona |
| Origen del error | Persona no detectada · zona que cubre menos del 50 % de la caja anotada (error de localización) · zona bien cubierta pero clase incorrecta (error del clasificador). Se usa cobertura y no IoU porque la franja de pies abarca ambas botas y su IoU es bajo por construcción |
| Separación de datos | Las proporciones de zona se ajustaron solo con `train`; la comparación usa solo `val` |

**Desviación del enunciado:** el enunciado habla de videos de prueba. La comparación cuantitativa se hizo sobre imágenes `val` del dataset (con cajas anotadas por Ultralytics) porque los videos propios y su anotación manual no estaban disponibles. `src/video.py` procesa video y se verificó con un clip sintético. Pendiente: grabar o conseguir videos con licencia, separarlos en ajuste y prueba, anotarlos a mano y repetir `compare` sobre ellos.

## Reproducibilidad
Semillas fijas (`random_state=0`), versiones en `requirements.txt`, pasos en `README.md`. Las corridas largas (`src.train cv`) toman unos 40 minutos en el equipo descrito.

## Examen 3 v2 (zonas por pose y reentrenamiento)
| Decisión | Detalle |
|---|---|
| Pose | RTMPose-m (rtmlib 0.0.16, Apache-2.0) sobre las cajas de YOLOX; 17 puntos COCO. Solo localiza articulaciones |
| Zonas | Ancladas a puntos: cabeza = caja de la cara; torso = hombros y caderas; pies = cuadrado por tobillo (lado = espinilla). Posición relativa = mediana en train (`src/zones_pose.py`). Si faltan puntos, proporciones fijas |
| Reentrenamiento | SVM del Examen 2 + 4 688 recortes de zonas automáticas de train, etiquetados con la caja anotada que cubren (cobertura ≥ 0,5). El modelo del Examen 2 (`svm_ppe.joblib`) no se toca; el nuevo es `svm_ppe_auto.joblib` |
| Protocolo | DEV = 150 imágenes de train (semilla 0) fuera del SVM de desarrollo; las decisiones se tomaron ahí. Ajuste final con todo train y una evaluación en val con cuatro configuraciones fijadas de antemano |
| Descartado | Umbral del detector 0,2–0,5 (efecto mínimo); detección por teselas 2×2 (DEV: 0,794 frente a 0,803, 5× más lenta) |
| Salvedad | La v1 ya se había evaluado en val; val no es virgen para el proyecto, aunque no se usó para decidir nada de la v2 |
