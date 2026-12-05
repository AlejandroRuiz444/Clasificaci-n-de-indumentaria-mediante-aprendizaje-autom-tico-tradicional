"""Características HOG + histograma HSV de un recorte (imagen BGR en memoria)."""
import cv2
import numpy as np
from skimage.feature import hog

SIZE = 128
HOG_DIM = 8100  # (128/8 - 1)^2 bloques * 4 celdas * 9 orientaciones
HSV_DIM = 512  # 8 x 8 x 8
FEATURE_DIM = HOG_DIM + HSV_DIM


def to_square(img, size=SIZE):
    """Redimensiona sin deformar: lado largo = size, relleno gris (128) hasta cuadrar."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 128, np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y : y + nh, x : x + nw] = small
    return out


def feature_dim(ppc=8):
    return (SIZE // ppc - 1) ** 2 * 36 + HSV_DIM  # 36 = 2x2 celdas x 9 orientaciones


def extract_hog(img, ppc=8):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=9, pixels_per_cell=(ppc, ppc), cells_per_block=(2, 2),
               block_norm="L2-Hys", feature_vector=True)


def extract_hsv(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h, norm_type=cv2.NORM_L1).flatten()


def extract_features(img, ppc=8):
    """img: BGR uint8 de cualquier tamaño. Devuelve float32 de largo feature_dim(ppc)."""
    if img is None or img.ndim != 3 or img.size == 0:
        raise ValueError("imagen inválida")
    sq = to_square(img)
    return np.concatenate([extract_hog(sq, ppc), extract_hsv(sq)]).astype(np.float32)


def build_cache(manifest="data/splits/manifest.csv", out="data/cache/features.npy", ppc=8):
    """Una fila por fila del manifiesto, en el mismo orden. Falla si algún recorte no se lee."""
    import pandas as pd
    from pathlib import Path

    paths = pd.read_csv(manifest).image_path
    X = np.empty((len(paths), feature_dim(ppc)), np.float32)
    bad = []
    for i, p in enumerate(paths):
        try:
            X[i] = extract_features(cv2.imread(p), ppc)
        except ValueError:
            bad.append(p)
    if bad:
        raise RuntimeError(f"{len(bad)} recortes ilegibles, p. ej. {bad[:3]}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, X)
    return X


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "cache":
        import time

        t = time.time()
        ppc = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        X = build_cache(out="data/cache/features.npy" if ppc == 8 else f"data/cache/features_ppc{ppc}.npy", ppc=ppc)
        print(X.shape, X.dtype, "finito:", bool(np.isfinite(X).all()), f"{time.time() - t:.0f} s")
        sys.exit()
    rng = np.random.default_rng(0)
    for shape in [(40, 90, 3), (300, 120, 3), (128, 128, 3)]:
        f = extract_features(rng.integers(0, 256, shape, dtype=np.uint8))
        assert f.shape == (FEATURE_DIM,) and np.isfinite(f).all(), shape
    print("features ok", FEATURE_DIM)
