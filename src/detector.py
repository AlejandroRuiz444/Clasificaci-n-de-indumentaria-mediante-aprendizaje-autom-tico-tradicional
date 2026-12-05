"""Detector de personas: YOLOX (COCO, preentrenado, Apache-2.0) vía cv2.dnn. Solo se usa la clase 0 = person.

Adaptado de opencv/opencv_zoo, models/object_detection_yolox/yolox.py (Apache-2.0):
decodificación de cuadrículas, strides y NMS. Pesos: object_detection_yolox_2022nov.onnx.
No clasifica prendas: solo localiza personas.
"""
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "detector" / "yolox.onnx"
SIZE, STRIDES, PAD = 640, (8, 16, 32), 114


class PersonDetector:
    def __init__(self, model=MODEL, conf=0.35, nms=0.5):
        self.net = cv2.dnn.readNet(str(model))
        self.conf, self.nms = conf, nms
        grids, strides = [], []
        for s in STRIDES:
            n = SIZE // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grids, self.strides = np.concatenate(grids), np.concatenate(strides)

    def detect_tiled(self, img, n=2, overlap=0.25):
        """Detección en la imagen completa + n x n teselas con solape (para personas pequeñas). Las cajas que tocan un borde
        interior de una tesela (recortadas por ella) se descartan; se fusionan con NMS. Cuesta (1 + n*n) pasadas del detector."""
        h, w = img.shape[:2]
        out = [self.detect(img)]
        tw, th = int(np.ceil(w / n * (1 + overlap))), int(np.ceil(h / n * (1 + overlap)))
        for i in range(n):
            for j in range(n):
                x0 = min(max(0, int(j * w / n - w / n * overlap / 2)), w - tw)
                y0 = min(max(0, int(i * h / n - h / n * overlap / 2)), h - th)
                d = self.detect(img[y0:y0 + th, x0:x0 + tw])
                if len(d) == 0:
                    continue
                cut = ((d[:, 0] < 3) & (x0 > 0)) | ((d[:, 2] > tw - 3) & (x0 + tw < w)) | ((d[:, 1] < 3) & (y0 > 0)) | ((d[:, 3] > th - 3) & (y0 + th < h))
                d = d[~cut]
                d[:, [0, 2]] += x0
                d[:, [1, 3]] += y0
                out.append(d)
        d = np.concatenate(out)
        if len(d) == 0:
            return d
        k = np.array(cv2.dnn.NMSBoxes([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in d.tolist()], d[:, 4].tolist(), self.conf, self.nms)).reshape(-1)
        return d[k]

    def detect(self, img):
        """img BGR uint8 -> array (N, 5): x1, y1, x2, y2, score, en coordenadas de la imagen original."""
        h, w = img.shape[:2]
        r = min(SIZE / h, SIZE / w)
        canvas = np.full((SIZE, SIZE, 3), PAD, np.float32)
        canvas[: int(h * r), : int(w * r)] = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(canvas.transpose(2, 0, 1)[None])
        d = self.net.forward(self.net.getUnconnectedOutLayersNames())[0][0].copy()
        d[:, :2] = (d[:, :2] + self.grids) * self.strides
        d[:, 2:4] = np.exp(d[:, 2:4]) * self.strides
        score = d[:, 4] * d[:, 5]  # objectness x probabilidad de la clase 0 (person)
        k = score > self.conf
        if not k.any():
            return np.zeros((0, 5))
        cx, cy, bw, bh, s = d[k, 0], d[k, 1], d[k, 2], d[k, 3], score[k]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
        keep = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), s.tolist(), self.conf, self.nms)).reshape(-1)
        b = boxes[keep] / r
        out = np.stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3], s[keep]], 1)
        out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
        out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
        return out
