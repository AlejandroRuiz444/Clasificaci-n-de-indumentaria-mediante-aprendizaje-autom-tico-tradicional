import time
from pathlib import Path

import cv2
import numpy as np

from src.detector import PersonDetector

R = Path("data/raw/construction-ppe")
det = PersonDetector()


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


tp = fp = fn = 0
times = []
files = sorted((R / "labels" / "val").glob("*.txt"))[:60]
for lab in files:
    img = cv2.imread(str(next((R / "images" / "val").glob(lab.stem + ".*"))))
    H, W = img.shape[:2]
    gt = []
    for ln in lab.read_text().splitlines():
        p = ln.split()
        if p and p[0] == "5":
            cx, cy, w, h = (float(v) for v in p[1:])
            gt.append([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H])
    t = time.perf_counter(); d = det.detect(img); times.append(time.perf_counter() - t)
    used = set()
    for b in d:
        best = max(((iou(b, g), j) for j, g in enumerate(gt) if j not in used), default=(0, -1))
        if best[0] >= 0.5:
            tp += 1; used.add(best[1])
        else:
            fp += 1
    fn += len(gt) - len(used)
print(f"{len(files)} imágenes val | GT personas {tp + fn} | TP {tp} FP {fp} FN {fn} | recall {tp / (tp + fn):.2f} precisión {tp / max(1, tp + fp):.2f}")
print(f"tiempo detector: mediana {np.median(times[3:]) * 1000:.0f} ms/imagen")
