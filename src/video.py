"""Procesa un video: YOLOX (personas) -> zonas -> SVM por zona -> video con cajas y etiquetas, y tiempos por etapa.

Uso: python -m src.video entrada.mp4 [salida.mp4] [paso]
     paso = procesar 1 de cada N fotogramas (por defecto 1; los demás se escriben sin anotar la predicción nueva)
Las etiquetas son orientativas: la apariencia de una prenda no certifica protección ni cumplimiento de normas.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src import predict as P
from src.detector import PersonDetector
from src import zones_pose as ZP
from src.pose import PoseEstimator
from src.zones import ZONES, load_props, zone_rois

SVM_V2 = "models/svm_ppe_auto.joblib"  # SVM del Examen 2 reentrenado con recortes de zonas automáticas (v2)

RED, GREEN = (40, 40, 220), (60, 180, 60)


def annotate(frame, det, saved, props, T, pose=None, par=None):
    """pose (PoseEstimator) y par (parámetros de zone_pose_params.json): zonas adaptativas por postura; sin ellos, proporciones fijas."""
    kp, sc = pose(frame, det) if pose is not None and len(det) else (None, None)
    for i, d in enumerate(det):
        x1, y1, x2, y2 = (int(v) for v in d[:4])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 1)
        rois = [(z, r) for z, r, _ in ZP.zone_rois(d[:4], kp[i], sc[i], par, props)] if pose is not None else list(zone_rois(d[:4], props).items())
        for zone, roi in rois:
            rx1, ry1, rx2, ry2 = (int(v) for v in roi)
            c = frame[max(0, ry1):ry2, max(0, rx1):rx2]
            if c.shape[0] < 2 or c.shape[1] < 2:
                continue
            t = time.perf_counter()
            label, _ = P.predict(saved, c, ZONES[zone])
            T["clasificador"].append((time.perf_counter() - t) * 1000)
            col = RED if label.startswith("no_") else GREEN
            cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), col, 2)
            cv2.putText(frame, label, (rx1, max(12, ry1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
    return frame


def process(src, dst="results/video/salida.mp4", step=1):
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir {src}")
    fps, W, H = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(3)), int(cap.get(4))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    det_model, saved, props = PersonDetector(), P.load(SVM_V2), load_props()
    pose, par = PoseEstimator(), ZP.load()
    T = {"detector": [], "clasificador": []}
    n = 0
    last = np.zeros((0, 5))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n % step == 0:
            t = time.perf_counter()
            last = det_model.detect(frame)
            T["detector"].append((time.perf_counter() - t) * 1000)
        out.write(annotate(frame, last, saved, props, T, pose, par))
        n += 1
    cap.release()
    out.release()
    print(f"{n} fotogramas -> {dst} | detector mediana {np.median(T['detector']):.0f} ms/fotograma procesado"
          + (f" | clasificador mediana {np.median(T['clasificador']):.1f} ms/zona" if T["clasificador"] else ""))
    return n


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    process(sys.argv[1], *(sys.argv[2:3] or ["results/video/salida.mp4"]), step=int(sys.argv[3]) if len(sys.argv) > 3 else 1)
