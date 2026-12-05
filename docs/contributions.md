# Contribuciones del equipo

**Estado: pendiente de completar por el equipo.** Los nombres, cuentas de GitHub y commits de cada integrante no los conoce quien preparó este repositorio (Claude Code) y no se inventan. El historial de Git actual contiene solo los commits de la sesión de trabajo asistida por IA; cada integrante debe subir **sus** cambios con **su** cuenta (revisiones, correcciones, pruebas, mediciones, anotación y video) para que el historial refleje su aporte real.

## Reparto propuesto (a acordar; flujo y reglas en `CONTRIBUTING.md`)
| # | Integrante (GitHub) | Módulo | Evidencia a registrar (con enlace) |
|---|---|---|---|
| 1 | @juanatis | Dataset y partición (`dataset.py`, `inspect_dataset.py`) | commits, PR, revisión |
| 2 | @ZXemmp | Características (`features.py`) | commits, pruebas |
| 3 | @harrysanchez2204-netizen | Entrenamiento y experimentos (`train.py`) | commits, resultados reproducidos |
| 4 | @juanjose-gh | Evaluación y análisis de errores (`evaluate.py`) | commits, revisión de las imágenes de error |
| 5 | @Yohan205 | Detector, zonas y video (`detector.py`, `zones.py`, `video.py`) | commits, **videos de prueba** |
| 6 | @AlejandroRuiz444 | Comparación, documentación, informe y video (`compare.py`, `docs/`) | commits, **anotación manual**, informe |

## Trabajo que solo los integrantes pueden aportar
- Conseguir o grabar los videos de prueba (con licencia/permiso), separarlos en ajuste y prueba, y anotar a mano las zonas.
- Reproducir los resultados en su propio equipo siguiendo `README.md`.
- Revisar y cuestionar el código; registrar lo que cambiaron en `llm_usage.md`.
- Grabación de sesiones y video final.

## Problema de integración real encontrado (para la sustentación)
La primera validación cruzada dejó el mejor parámetro en el borde de la rejilla y los tiempos eran irreales por exceso de hilos; al ampliar la rejilla y fijar un hilo por proceso, los resultados no cambiaron (ver `experiments.md`).
