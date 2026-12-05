# Cómo trabajamos (6 personas, un repo)

## Roles

Reparto **propuesto**; quien no esté de acuerdo lo cambia aquí mismo antes de empezar. Los dos primeros ya aceptaron la invitación y pueden subir primero. El resto entra cuando acepte.

| # | Responsable (GitHub) | Módulo | Archivos | Examen |
|---|---|---|---|---|
| 1 | @juanatis | Dataset y partición | `src/inspect_dataset.py`, `src/dataset.py`, `tests/test_dataset.py`, `data/splits/` | 2 |
| 2 | @ZXemmp | Características | `src/features.py`, `tests/test_features.py` | 2 |
| 3 | @harrysanchez2204-netizen | Entrenamiento y experimentos | `src/train.py`, `docs/experiments.md`, `scripts/exp_*.py` | 2 |
| 4 | @juanjose-gh | Evaluación y análisis de errores | `src/evaluate.py`, `src/predict.py`, `tests/test_model.py` | 2 |
| 5 | @Yohan205 | Detector, pose, zonas y video | `src/detector.py`, `src/pose.py`, `src/zones*.py`, `src/video.py`, `tests/test_zones*.py` | 3 |
| 6 | @AlejandroRuiz444 — **coordinador** | Comparación, app, docs, informes, integración | `src/compare.py`, `src/eval_auto.py`, `app.py`, `docs/`, `informes/`, `scripts/` | 3 y ambos |

El coordinador además: administra el repo, revisa que cada PR cumpla esta guía y cierra las etiquetas `examen-2` / `examen-3`.

## Reglas

1. **Cada quien sube su módulo con su cuenta.** Nadie sube el código de otro.
2. **`main` no se toca directo.** Una rama por módulo (`modulo/dataset`, `modulo/features`, …) y un Pull Request.
3. **Revisión cruzada:** cada PR lo revisa otra persona, que lee el código de verdad. Sugerida en cadena: 1→2→3→4→5→6→1.
4. **Merge commit** (no *squash*), para que el historial muestre quién hizo qué.
5. **Antes de abrir el PR:** `pytest tests -q` en verde en tu equipo.
6. **No se suben** datos, `.venv`, zips ni modelos de más de 100 MB (ver `.gitignore`). Nada de secretos.
7. **Quien sube un módulo debe poder explicarlo** en la sustentación. Si usó un asistente de IA, lo anota en `docs/llm_usage.md`.
8. Nadie aprueba ni fusiona un PR por otra persona.

## Dos exámenes, un repo

- **Etiquetas:** `examen-2` y `examen-3` marcan el commit que se entrega de cada uno.
- **Hitos de GitHub:** "Examen 2" y "Examen 3"; todo PR e issue va en uno.
- **Título del PR:** `[E2] ...` o `[E3] ...`.
- **Congelado:** tras etiquetar `examen-2`, los archivos del Examen 2 (`dataset`, `features`, `train`, `evaluate`, `predict`) solo se cambian si el Examen 3 lo necesita, y el PR lo dice (puede alterar resultados).

## Orden de subida (paulatina)

El código ya existe en local, pero subirlo todo de una vez dejaría un solo autor en el historial. Por eso:

0. Coordinador: sube la base (`README.md`, `requirements.txt`, `.gitignore`, `CONTRIBUTING.md`, `docs/`) y protege `main` (PR + 1 revisión obligatoria).
1. PR 1 dataset → PR 2 features → PR 3 train → PR 4 evaluate (Examen 2, en ese orden: cada uno depende del anterior).
2. Etiqueta `examen-2` cuando el 4 esté fusionado.
3. PR 5 detector/zonas/video → PR 6 compare/app/informes. Etiqueta `examen-3`.

## Cronograma (propuesta; horas a ajustar con el equipo)

Cada PR necesita una revisión antes de fusionarse, así que cada fila deja tiempo para eso. Quien revisa es el responsable del módulo siguiente (cadena de la regla 3).

| Cuándo | Qué | Quién |
|---|---|---|
| **Vie 4, noche** | Crear el repo en GitHub, subir la base, proteger `main`, aceptar invitaciones pendientes, todos clonan y corren `pytest` | Coordinador; todos |
| **Sáb 5, mañana** | PR 1 dataset y PR 2 features (en paralelo; features no necesita el PR 1 fusionado para abrirse, solo para fusionarse) | @juanatis, @ZXemmp |
| **Sáb 5, mediodía** | Revisión y merge de 1 y 2 | @ZXemmp revisa 1, @harrysanchez2204-netizen revisa 2 |
| **Sáb 5, tarde** | PR 3 train y PR 4 evaluate. Con el 4 fusionado, etiqueta `examen-2` | @harrysanchez2204-netizen, @juanjose-gh |
| **Sáb 5, tarde** | PR 5 detector/zonas/video (puede abrirse ya, pero `video.py` importa `predict.py` del PR 4: se fusiona después del 4) | @Yohan205 |
| **Sáb 5, noche** | Videos de prueba y anotación manual listos | Todos aportan clips; coordinador anota |
| **Dom 6, mañana** | PR 6 compare/app/informes. Todos revisan que lo suyo en `docs/` y en los informes sea cierto | Coordinador; todos |
| **Dom 6, 6 p. m.** | Corte: nada nuevo. Etiqueta `examen-3`, PDF de los informes | Coordinador |
| **Dom 6, antes de las 11:59 p. m.** | Subir a Classroom | Coordinador |

**Plan B:** si a las 6 p. m. del sábado el PR 4 no está fusionado, se cierra `examen-2` con lo que haya y el Examen 3 pasa a la versión mínima de `PLAN_CONSTRUCCION.md` (sección 6).

## Entorno local (cada persona)

```bash
git clone https://github.com/AlejandroRuiz444/Clasificaci-n-de-indumentaria-mediante-aprendizaje-autom-tico-tradicional.git ppe-classifier && cd ppe-classifier
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
pytest tests -q                   # irán apareciendo con cada módulo fusionado; con todos deben pasar 24
```
Los datos (1,3 GB) se descargan siguiendo "Reproducir todo" del `README.md`; no están en el repo.

## Entrega

Fecha límite de ambos exámenes: **dom 6 dic 2026, 11:59 p. m.** (Classroom). No dejar nada nuevo para ese día.
