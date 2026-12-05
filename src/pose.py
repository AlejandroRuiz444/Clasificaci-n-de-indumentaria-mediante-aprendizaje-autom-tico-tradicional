"""Estimación de pose por persona: RTMPose (OpenMMLab/rtmlib, Apache-2.0), 17 puntos COCO, sobre las cajas de YOLOX.

Con los puntos del cuerpo las zonas se adaptan a la postura (src/zones_pose.py). Es una segunda red preentrenada: solo
localiza articulaciones; NO clasifica prendas. Los pesos se descargan solos a ~/.cache/rtmlib en el primer uso.
Uso (caché de detecciones + poses):  python -m src.pose train   |   python -m src.pose val
"""
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

URL = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
       "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip")
# índices COCO-17
NOSE, L_EYE, R_EYE, L_EAR, R_EAR, L_SH, R_SH, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 0, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16
CONF_DET = 0.2  # umbral bajo al cachear; se filtra después sin recalcular


class PoseEstimator:
    def __init__(self):
        from rtmlib import RTMPose
        self.net = RTMPose(URL, model_input_size=(192, 256), backend="onnxruntime", device="cpu")

    def __call__(self, img, boxes):
        """boxes (N,4+) -> kp (N,17,2), sc (N,17)."""
        if len(boxes) == 0:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        kp, sc = self.net(img, bboxes=np.asarray(boxes)[:, :4].tolist())
        return np.asarray(kp), np.asarray(sc)


def build_cache(split, root=Path("data/raw/construction-ppe"), tiles=0, stems=None):
    from src.detector import PersonDetector
    det, pose = PersonDetector(conf=CONF_DET), PoseEstimator()
    out = {}
    files = [f for f in sorted((root / "images" / split).glob("*.*")) if stems is None or f.stem in stems]
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        d = det.detect_tiled(img, tiles) if tiles else det.detect(img)
        kp, sc = pose(img, d)
        out[f.stem] = dict(dets=d, kp=kp, sc=sc, shape=img.shape[:2])
        if i % 50 == 0:
            print(split, i, "/", len(files), flush=True)
    dst = Path("data/cache") / f"poses_{split}{f'_t{tiles}' if tiles else ''}.pkl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(pickle.dumps(out))
    print("guardado", dst)


def load_cache(split, tiles=0):
    return pickle.loads((Path("data/cache") / f"poses_{split}{f'_t{tiles}' if tiles else ''}.pkl").read_bytes())


if __name__ == "__main__":
    build_cache(sys.argv[1], tiles=int(sys.argv[2]) if len(sys.argv) > 2 else 0)
