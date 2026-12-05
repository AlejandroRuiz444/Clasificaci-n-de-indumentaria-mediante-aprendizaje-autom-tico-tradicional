# Inspección de indumentaria de seguridad: SVM tradicional + detector de personas

Proyecto de Visión por Computador (Ingeniería Electrónica, UTP, 2026-2). Prototipo **académico**: reconoce la *apariencia* de casco, chaleco y botas (y su ausencia); **no certifica** protección ni cumplimiento de normas.

- **Examen 2:** clasificador tradicional HOG + HSV + SVM sobre recortes.
- **Examen 3:** detector de personas (YOLOX) + pose (RTMPose) → zonas del cuerpo → mismo SVM; comparación contra regiones manuales.

**Estado:** el repo se está llenando módulo por módulo, un Pull Request por integrante. Este README se completa (instalación, datos, resultados, cómo reproducir) con el último PR. Las reglas, roles y cronograma están en [CONTRIBUTING.md](CONTRIBUTING.md).

Dataset: Ultralytics Construction-PPE (CC BY 4.0).
