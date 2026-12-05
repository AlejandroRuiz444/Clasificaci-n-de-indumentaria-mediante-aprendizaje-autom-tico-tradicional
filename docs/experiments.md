# Experimentos y mediciones

Los números de esta página salen de correr el código del proyecto entre el 3 y el 5 de diciembre de 2026.

Lo que corresponde a este módulo va desde "Datos" hasta "Repetición de los experimentos en otro computador". Para todo eso usamos solo las imágenes de entrenamiento. Las imágenes de prueba no se tocaron.

Lo que sigue después (la prueba final, el análisis de errores y lo del Examen 3) es de otros compañeros. Lo dejamos aquí para no perderlo, pero algunos archivos que se nombran ahí todavía no están en el repositorio. Van a llegar cuando cada uno suba su parte.

## Datos (E2-3, E2-4)
- Dataset: Ultralytics Construction-PPE, CC BY 4.0. 800 imágenes `train`, 200 `val`; 14 863 cajas (conteos por clase en `dataset_counts.md`).
- `sha256` de las 1 000 imágenes (del `manifest.jsonl` del dataset): **0 repetidas**, 0 entre train y val. Esto solo detecta copias idénticas byte a byte; **falta** revisar casi-duplicados (hash perceptual, E2-5).
- Se usan 10 clases: `helmet, no_helmet, vest, no_vest, boots, no_boots, gloves, no_gloves, goggles, no_goggle`. Se excluyen `Person` y `forklift`.
- Recortes: **12 072** (train 9 665, val 2 407) de 990 imágenes originales (`group_id`); 10 imágenes solo tenían `Person`/`forklift`. Omitidos: 0.
- La clase con menos ejemplos en test es `no_goggle`: 82 cajas en 56 imágenes. Se cumple la regla del plan (≥ 15 y ≥ 5), así que **se conserva la partición oficial**.
- Cajas pequeñas (lado menor < 24 px): `no_helmet` 38 %, `no_goggle` 30 %, `no_gloves` 27 %, `helmet` 22 %, `boots` 19 %. Filtrar a 24 px quitaría más de un tercio de `no_helmet`, así que **no se filtra al recortar**: `ancho` y `alto` están en el manifiesto y el umbral se decide al entrenar.

## Características (E2-8)
- HOG (8 100) + HSV (512) = 8 612 valores por recorte, `float32`, sin NaN ni infinitos en los 12 072 recortes. Caché: `data/cache/features.npy` (≈ 416 MB), 56 s.
- Cambios respecto a la guía del equipo: recorte con relleno gris hasta cuadrar (no se estira) y histograma HSV con normalización L1.

## Línea base y primer ajuste del SVM (E2-9)
Un pliegue de `GroupKFold(5)` sobre el train (7 731 recortes para ajustar, 1 934 para validar; sin grupos compartidos). **No es el test.**

| Medida | Valor |
|---|---|
| Línea base (clase más frecuente), macro-F1 | 0,0341 |
| SVC RBF, C = 10, gamma = "scale", `class_weight="balanced"`, **sin ajustar**, macro-F1 (un pliegue) | 0,7561 |
| Tiempo de `fit` | 339 s |
| Tiempo de `predict` sobre 1 934 recortes | 88 s |
| Vectores de soporte | 6 966 de 7 731 (90 %) |

Equipo: Windows 11, CPU (sin GPU), scikit-learn 1.5.2, scikit-image 0.26.0, OpenCV 4.13.0, NumPy 2.4.4.

## Consecuencias
1. **La rejilla de la guía no es viable.** 4 × 4 combinaciones × 5 pliegues = 80 ajustes ≈ 7 min cada uno → más de 9 horas.
2. **El modelo pesaría ≈ 480 MB** (6 966 vectores × 8 612 valores × 8 bytes), muy por encima de los 100 MB que admite GitHub por archivo.
3. Que el 90 % de las muestras sean vectores de soporte indica que el espacio de 8 612 dimensiones es demasiado grande para 7 700 muestras.

**Siguiente paso previsto:** comparar, con los mismos pliegues del train, (a) HOG con celdas de 16×16 (≈ 2 276 valores en total) y (b) PCA a unos cientos de componentes antes del SVM. Se elegirá por macro-F1 de validación cruzada, tiempo y tamaño del modelo, y la decisión se documentará aquí.

---
## Actualización del 4 dic 2026

### Comparación de dimensionalidad (un pliegue del train, SVC RBF C=10 sin ajustar; `scripts/exp_dimensionalidad.py`)
| Variante | macro-F1 | ajuste | modelo guardado |
|---|---|---|---|
| HOG 8×8, sin PCA (referencia) | 0,7561 | 339 s | ~480 MB (estimado) |
| HOG 16×16, sin PCA | 0,7907 | 80 s | 54,5 MB |
| HOG 8×8 + PCA 128 / 256 / 512 | 0,7488 / 0,7651 / 0,7684 | 7 / 11 / 21 s | 8,1 / 16,0 / 32,1 MB |
| **HOG 16×16 + PCA 256** | **0,7920** | **7 s** | **9,3 MB** |
Un solo pliegue: las diferencias de ~0,001 son ruido; lo claro es el tiempo y el tamaño.

### Experimentos 1–5 (`GroupKFold(5)` sobre train, `python -m src.train cv`)
| # | Experimento | macro-F1 CV | mejores parámetros |
|---|---|---|---|
| 1 | HOG + SVM lineal | 0,6217 ± 0,0129 | C = 0,001 |
| 2 | HOG + SVM RBF (PCA 256) | 0,7028 ± 0,0174 | C = 100, γ = 6,4e-4 |
| 3 | HSV + SVM RBF | 0,5986 ± 0,0183 | C = 10, γ = 2,0e-3 |
| 4 | HOG + HSV + SVM RBF (PCA 256) | **0,7812 ± 0,0092** | C = 100, γ = 5,6e-4 |
| 5 | HOG + HSV + Random Forest | 0,6927 ± 0,0204 | min_samples_leaf = 3 |

Se hicieron dos corridas. La primera (`cv_experiments_run1_rejilla_estrecha.json`) dejó el mejor `C` en el borde de la rejilla en varios experimentos; se repitió con rejillas más amplias (`C` hasta 1000, RF hasta 10 hojas mínimas) y un hilo de BLAS por proceso. **Los resultados y los parámetros óptimos fueron idénticos** y en la segunda ya ningún óptimo queda en el borde (`params_en_borde` vacío en `cv_experiments.json`). Los tiempos de ajuste de la primera corrida (~110–325 s) no son representativos: 15 procesos con varios hilos cada uno se estorbaban.

**Algo que nos hizo notar Juan José en la revisión:** los valores de γ que probamos se sacaron mirando todas las imágenes de entrenamiento al tiempo, y no cada grupo por separado. Como ese cálculo no sabe qué prenda es cada imagen, creemos que casi no cambia los resultados, pero no lo medimos. Las imágenes de prueba no se usaron para esto.

### Repetición de los experimentos en otro computador (5 dic 2026, Harrison Quitumbo)
Para comprobar que estos resultados no dependen del computador donde se hicieron, se volvieron a correr los 5 experimentos (`python -m src.train cv`) en un computador distinto, con los mismos datos ya preparados del equipo. Tardó 24 minutos.

| # | Experimento | Resultado original | Resultado repetido | ¿Eligió los mismos ajustes? |
|---|---|---|---|---|
| 1 | Forma (HOG) + SVM lineal | 0,622 | 0,622 | Sí |
| 2 | Forma (HOG) + SVM RBF | 0,703 | 0,707 | Casi: aquí eligió C = 10 en vez de C = 100 |
| 3 | Color (HSV) + SVM RBF | 0,599 | 0,599 | Sí |
| 4 | **Forma + color + SVM RBF** | **0,781** | **0,783** | **Sí** |
| 5 | Forma + color + Random Forest | 0,693 | 0,695 | Sí |

**Qué significa:** las cifras cambian menos de 0,005 y el orden de los experimentos es el mismo. El ganador vuelve a ser el experimento 4, con los mismos ajustes, así que la elección del modelo final se sostiene.

**Diferencias que hay que tener en cuenta:** este computador usa versiones más nuevas de las herramientas (Python 3.14 y scikit-learn 1.9.1, en lugar de Python 3.13 y scikit-learn 1.5.2). Lo más probable es que las pequeñas diferencias vengan de ahí, pero no se comprobó. Solo se repitió el paso de los experimentos: el modelo final, `svm_ppe.joblib`, no se volvió a entrenar, y se usó el archivo de características que preparó el equipo, sin calcularlo de nuevo.

### Evaluación en test (una sola vez, modelo del experimento 4)
> Esta parte y la siguiente son del módulo de Juan José (evaluación, PR #4). Los resultados por prenda y las imágenes de aciertos y errores llegan con su PR.

accuracy 0,796 · macro-F1 0,774 (validación cruzada: 0,781; sin señales de sobreajuste).

Confusiones más frecuentes en test: `no_boots`→`boots` (55), `no_gloves`→`gloves` (40), `no_vest`→`gloves` (27), `gloves`→`no_gloves` (26), `no_helmet`→`gloves` (20), `boots`→`no_boots` (19).

### Análisis de errores (a partir de `results/figures/examples_errors.png`, una muestra de 24 errores)
- **Resolución:** muchos recortes erróneos son diminutos y pixelados (cuadros visibles), sin detalle para HOG.
- **Ambigüedad prenda / "sin prenda":** un calzado casual etiquetado `no_boots` es visualmente "una bota"; una mano de piel y guantes claros se confunden. El recall de las clases `no_*` es el más bajo (0,55–0,69).
- **Iluminación y color:** recortes oscuros (calzado negro, ropa negra) quedan sin textura útil.
- **Etiquetas dudosas:** hay recortes cuya etiqueta es discutible (p. ej. un rostro con gafas de protección etiquetado `no_helmet` y clasificado como `gloves`; no se verificó si la anotación es incorrecta, y el recorte no contiene casco ni guantes).
- **Desbalance:** `no_goggle` (82 ejemplos) tiene recall 0,66 pese a su precisión de 0,84.
Es una muestra de 24 errores, no un análisis exhaustivo de los 492.

### Examen 3: validación del detector y comparación
> Esta parte y la siguiente son del Examen 3 (módulos 5 y 6). Los archivos que se nombran aquí todavía no están en el repositorio; llegan cuando se suban esos módulos.

- YOLOX contra las cajas `Person` anotadas en 60 imágenes `val` (IoU ≥ 0,5; `scripts/val_detector_personas.py`): 203 de 258 personas encontradas (recall 0,79), 9 falsos positivos (precisión 0,96).
- Comparación completa (`python -m src.compare`): ver `results/metrics/compare.json`. ROI manuales macro-F1 0,875; automáticas 0,634 (0,671 solo con persona detectada).
- Por zona (cobertura mediana de la zona sobre la caja anotada / IoU mediano): cabeza 0,58 / 0,39, torso 0,83 / 0,68, pies 0,77 / 0,20. F1 por clase con ROI automáticas: vest 0,92, no_vest 0,81, helmet 0,70, no_helmet 0,55, boots 0,45, no_boots 0,37; con ROI manuales: 0,96, 0,88, 0,93, 0,88, 0,91, 0,70.

## Examen 3 v2: experimentos en DEV (150 imágenes de train, n = 1 186 casos)
| Configuración | macro-F1 |
|---|---|
| zonas fijas, SVM sin las imágenes DEV | 0,613 (umbral del detector 0,2 / 0,35 / 0,5: 0,615 / 0,613 / 0,607) |
| zonas por pose | 0,746 |
| zonas por pose + SVM reentrenado con recortes automáticos | **0,803** |
| anterior con detección por teselas 2×2 | 0,794 (recupera 15 personas pequeñas, pero las zonas cubren peor; 1,6 s por imagen frente a 0,33 s) |

Personas anotadas no emparejadas por el detector (IoU < 0,5): 23 de 346; 20 no solapan con ninguna detección y son pequeñas (altura mediana 76 px en imágenes de ~1 000 px). Resultado final en val: `results/metrics/compare_v2.json`.
