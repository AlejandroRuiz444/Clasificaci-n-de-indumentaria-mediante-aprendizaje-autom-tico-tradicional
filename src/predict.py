"""Predicción sobre una imagen en memoria (un recorte BGR), opcionalmente restringida a las clases de una zona.

Las puntuaciones son decision_function del SVM: NO son probabilidades calibradas.
Uso:  python -m src.predict ruta_imagen
"""
import sys

import cv2
import joblib
import numpy as np

from src.features import extract_features


def load(path="models/svm_ppe.joblib"):
    return joblib.load(path)


def predict(saved, img, allowed=None):
    """img BGR uint8. allowed: clases permitidas (p. ej. las de una zona). Devuelve (clase, {clase: puntuación})."""
    lo, hi = saved["cols"]
    f = extract_features(img, ppc=saved["ppc"])[None, lo:hi]
    s = saved["model"].decision_function(f)[0]
    cl = list(saved["classes"])
    idx = [cl.index(c) for c in (allowed or cl)]
    return cl[idx[int(np.argmax(s[idx]))]], dict(zip(cl, map(float, s)))


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else None
    if img is None:
        sys.exit("Uso: python -m src.predict ruta_imagen")
    label, scores = predict(load(), img)
    print("Categoría:", label)
    print("Puntuaciones de decisión (no son probabilidades):", {k: round(v, 2) for k, v in scores.items()})
    print("Aviso: orientativo; no certifica cumplimiento de normas de seguridad.")
