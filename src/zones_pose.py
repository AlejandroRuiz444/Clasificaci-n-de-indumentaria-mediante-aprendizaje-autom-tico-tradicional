"""Zonas adaptativas a la postura: se anclan a los puntos del cuerpo (RTMPose) en vez de a proporciones fijas de la caja.

Cada zona se expresa como la caja anotada en el sistema de coordenadas de un ANCLA:
  head : caja de los puntos de la cara (nariz, ojos, orejas)      -> casco
  torso: caja de hombros y caderas                                  -> chaleco
  feet : un cuadrado centrado en cada tobillo, de lado = longitud de la espinilla (rodilla-tobillo) -> una zona por bota
fit() calcula la mediana de esa posición relativa con imágenes de entrenamiento; zone_rois() la aplica. Si faltan puntos
visibles de una zona, esa zona cae a las proporciones fijas de src/zones.py (se informa cuántas veces ocurre).
"""
import json
from pathlib import Path

import numpy as np

from src import pose as K
from src.zones import ZONES, zone_rois as fixed_rois

FILE = Path("results/metrics/zone_pose_params.json")
THR = 0.3  # puntuación mínima de un punto para considerarlo visible
FACE, TORSO = [K.NOSE, K.L_EYE, K.R_EYE, K.L_EAR, K.R_EAR], [K.L_SH, K.R_SH, K.L_HIP, K.R_HIP]


def _vis(sc, idx):
    return [i for i in idx if sc[i] >= THR]


def anchors(kp, sc, box):
    """-> {'head': (x0,y0,w,h)|None, 'torso': ..., 'feet': [(x0,y0,s,s), ...]} en píxeles."""
    a = {"head": None, "torso": None, "feet": []}
    f = _vis(sc, FACE)
    if len(f) >= 2:
        p = kp[f]
        w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
        s = max(w, h)
        if s > 2:
            a["head"] = (p[:, 0].min(), p[:, 1].min(), max(w, 0.6 * s), max(h, 0.6 * s))
    t = _vis(sc, TORSO)
    if len(t) == 4:
        p = kp[t]
        a["torso"] = (p[:, 0].min(), p[:, 1].min(), max(np.ptp(p[:, 0]), 2), max(np.ptp(p[:, 1]), 2))
    bh = box[3] - box[1]
    for ank, knee in ((K.L_ANK, K.L_KNEE), (K.R_ANK, K.R_KNEE)):
        if sc[ank] >= THR:
            s = float(np.linalg.norm(kp[knee] - kp[ank])) if sc[knee] >= THR else 0.22 * bh
            s = max(s, 0.08 * bh)  # espinilla escorzada o muy corta
            a["feet"].append((kp[ank][0] - s / 2, kp[ank][1] - s / 2, s, s))
    return a


def rel(gt, anc):
    x0, y0, w, h = anc
    return [(gt[0] - x0) / w, (gt[1] - y0) / h, (gt[2] - x0) / w, (gt[3] - y0) / h]


def apply(r, anc):
    x0, y0, w, h = anc
    return (x0 + r[0] * w, y0 + r[1] * h, x0 + r[2] * w, y0 + r[3] * h)


def fit(samples, path=FILE):
    """samples: lista de (zona, caja_gt_px, kp, sc, caja_persona_px), solo de imágenes de entrenamiento."""
    acc = {z: [] for z in ZONES}
    for zone, gt, kp, sc, box in samples:
        a = anchors(kp, sc, box)
        if zone == "feet":
            if not a["feet"]:
                continue
            c = np.array([(gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2])
            j = int(np.argmin([np.hypot(*(c - np.array([f[0] + f[2] / 2, f[1] + f[3] / 2]))) for f in a["feet"]]))
            if np.hypot(*(c - np.array([a["feet"][j][0] + a["feet"][j][2] / 2, a["feet"][j][1] + a["feet"][j][3] / 2]))) < 2.0 * a["feet"][j][2]:
                acc[zone].append(rel(gt, a["feet"][j]))
        elif a[zone] is not None:
            acc[zone].append(rel(gt, a[zone]))
    par = {z: dict(box=[round(float(v), 3) for v in np.median(np.array(r), 0)], n=len(r)) for z, r in acc.items() if r}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(par, indent=2))
    return {z: v["box"] for z, v in par.items()}


def load(path=FILE):
    return {z: v["box"] for z, v in json.loads(Path(path).read_text()).items()}


def zone_rois(box, kp, sc, par, props):
    """-> lista de (zona, roi, origen) con origen 'pose' o 'fijo' (caída a proporciones fijas). Pies: una por tobillo visible."""
    a, fixed, out = anchors(kp, sc, box), fixed_rois(box, props), []
    for z in ("head", "torso"):
        out.append((z, apply(par[z], a[z]), "pose") if a[z] is not None and z in par else (z, fixed[z], "fijo"))
    out += [("feet", apply(par["feet"], f), "pose") for f in a["feet"]] if "feet" in par else []
    if not a["feet"]:
        out.append(("feet", fixed["feet"], "fijo"))
    return out
