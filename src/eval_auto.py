"""Evaluación del sistema automático con zonas fijas o adaptativas (pose), sobre imágenes de una partición, desde la caché de
detecciones y poses (src/pose.py). Misma definición de casos y de origen del error que src/compare.py.

Desarrollo: las decisiones (umbral del detector, parámetros de zona, reentrenamiento) se toman en DEV = 150 imágenes
apartadas de train con semilla fija, y el SVM de desarrollo NO ve esas imágenes. La partición val (test) solo se usa al final.
"""
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import yaml

from src import pose as K
from src import predict as P
from src import zones_pose as ZP
from src.compare import COV_MIN, IOU_MIN, NONE, crop, metrics
from src.features import extract_features
from src.zones import ROOT, ZONE_OF, ZONES, coverage, iou, load_props, person_of, read_gt, zone_rois as fixed_rois

NAMES = yaml.safe_load((ROOT / "data.yaml").read_text())["names"]


def dev_split(seed=0, n=150):
    stems = sorted(p.stem for p in (ROOT / "labels" / "train").glob("*.txt"))
    rng = np.random.default_rng(seed)
    dev = set(rng.choice(stems, n, replace=False))
    return [s for s in stems if s not in dev], sorted(dev)


def items_of(split, stem, shape):
    """-> (personas_px, [(clase, caja_px, idx_persona)]) con idx_persona = persona anotada que contiene el centro."""
    H, W = shape
    sc = np.array([W, H, W, H])
    gt = read_gt(ROOT / "labels" / split / f"{stem}.txt", NAMES)
    persons = [g for g in gt if g[0] == "Person"]
    out = []
    for g in gt:
        if g[0] in ZONE_OF:
            i = person_of(g, persons)
            if i is not None:
                out.append((g[0], np.array(g[1:5]) * sc, i))
    return [np.array(p[1:5]) * sc for p in persons], out


def match(dets, pbox, conf):
    best = max(((iou(d[:4], pbox), j) for j, d in enumerate(dets) if d[4] >= conf), default=(0, -1))
    return best[1] if best[0] >= IOU_MIN else None


def pose_samples(split, stems, cache, conf=0.35):
    """Muestras para ajustar zonas por pose: (zona, caja_gt, kp, sc, caja_persona)."""
    out = []
    for s in stems:
        c = cache[s]
        persons, items = items_of(split, s, c["shape"])
        for cls, gbox, pi in items:
            j = match(c["dets"], persons[pi], conf)
            if j is not None:
                out.append((ZONE_OF[cls], gbox, c["kp"][j], c["sc"][j], c["dets"][j][:4]))
    return out


def rois_for(mode, d, kp, sc, par, props, zone):
    """Lista de (roi, origen) candidatas de una zona para la persona detectada."""
    if mode == "fijo":
        return [(fixed_rois(d[:4], props)[zone], "fijo")]
    return [(r, o) for z, r, o in ZP.zone_rois(d[:4], kp, sc, par, props) if z == zone]


def evaluate(split, stems, cache, saved, mode, par=None, conf=0.35, resolve_feet="best"):
    props = load_props()
    rows = []
    for s in stems:
        c = cache[s]
        img = None
        persons, items = items_of(split, s, c["shape"])
        for cls, gbox, pi in items:
            zone = ZONE_OF[cls]
            row = dict(image=s, zona=zone, real=cls)
            j = match(c["dets"], persons[pi], conf)
            if j is None:
                row.update(pred_auto=NONE, origen_auto="persona_no_detectada", cobertura=0.0, origen_zona="")
                rows.append(row)
                continue
            cand = rois_for(mode, c["dets"][j], c["kp"][j], c["sc"][j], par, props, zone)
            roi, org = max(cand, key=lambda t: coverage(t[0], gbox))  # el candidato que mejor cubre la caja anotada
            cov = coverage(roi, gbox)
            if img is None:
                img = cv2.imread(str(next((ROOT / "images" / split).glob(s + ".*"))))
            cr = crop(img, roi)
            pred = P.predict(saved, cr, ZONES[zone])[0] if cr is not None else NONE
            origen = "roi_no_cubre" if cov < COV_MIN else ("correcto" if pred == cls else "error_clasificador")
            row.update(pred_auto=pred, origen_auto=origen, cobertura=round(cov, 3), origen_zona=org)
            rows.append(row)
    return pd.DataFrame(rows)


def resumen(df, nombre):
    m, _ = metrics(df.real, df.pred_auto)
    por = {c: round(v["f1"], 3) for c, v in m["por_clase"].items()}
    o = df.origen_auto.value_counts().to_dict()
    print(f"{nombre}: n={m['n']} acc={m['accuracy']:.3f} macroF1={m['macro_f1']:.3f} | origen={o} | F1 por clase={por}")
    if "origen_zona" in df:
        print("   zonas por pose / fijas:", df.origen_zona.value_counts().to_dict(), "| cobertura mediana por zona:",
              df[df.origen_auto != "persona_no_detectada"].groupby("zona").cobertura.median().round(2).to_dict())
    return m


def fit_svm(exclude_stems=(), extra=None, params=None):
    """SVM igual al del Examen 2 (HOG16+HSV, PCA256, RBF) entrenado en train menos las imágenes excluidas, más recortes extra
    (X_extra, y_extra) si se dan. Devuelve el diccionario guardable."""
    from src.train import ALL_COLS, PPC, pipe

    df = pd.read_csv("data/splits/manifest.csv")
    m = (df.split == "train").to_numpy()
    X, y, g = np.load("data/cache/features_ppc16.npy")[m], df.label[m].to_numpy(), df.group_id[m].to_numpy()
    k = ~np.isin(g, list(exclude_stems))
    X, y = X[k], y[k]
    if extra is not None:
        X, y = np.vstack([X, extra[0]]), np.concatenate([y, extra[1]])
    params = params or json.loads(open("results/metrics/cv_experiments.json").read())["4_HOG+HSV_RBF"]["best_params"]
    mod = pipe("rbf_pca").set_params(**params).fit(X[:, ALL_COLS], y)
    return {"model": mod, "experiment": "4_HOG+HSV_RBF", "ppc": PPC, "cols": (ALL_COLS.start, ALL_COLS.stop), "classes": list(mod.classes_)}


def auto_crops(split, stems, cache, par, conf=0.35, mode="pose"):
    """Recortes de las zonas automáticas de las imágenes dadas, etiquetados con la clase anotada que la zona cubre
    (cobertura >= 0.5 de esa caja). Sirven para reentrenar con recortes parecidos a los del despliegue."""
    props, X, y = load_props(), [], []
    for s in stems:
        c = cache[s]
        persons, items = items_of(split, s, c["shape"])
        img = cv2.imread(str(next((ROOT / "images" / split).glob(s + ".*"))))
        for pi, pb in enumerate(persons):
            j = match(c["dets"], pb, conf)
            if j is None:
                continue
            mine = [(cls, gb) for cls, gb, i in items if i == pi]
            for zone in ZONES:
                for roi, _ in rois_for(mode, c["dets"][j], c["kp"][j], c["sc"][j], par, props, zone):
                    cand = [(coverage(roi, gb), cls) for cls, gb in mine if ZONE_OF[cls] == zone]
                    if not cand:
                        continue
                    cv_, cls = max(cand)
                    cr = crop(img, roi)
                    if cv_ >= COV_MIN and cr is not None:
                        X.append(extract_features(cr, ppc=16))
                        y.append(cls)
    return np.array(X), np.array(y)
