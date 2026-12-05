"""Zonas de una persona (cabeza, torso, pies) a partir de su caja, con proporciones ajustadas SOLO con imágenes train.

fit() lee las anotaciones YOLO del dataset: para cada caja de equipo cuyo centro cae dentro de una caja Person,
calcula su caja relativa a la persona; la zona usa la mediana. Pies: ancho completo de la persona.
"""
import json
from pathlib import Path

import numpy as np
import yaml

ZONES = {"head": ("helmet", "no_helmet"), "torso": ("vest", "no_vest"), "feet": ("boots", "no_boots")}
ZONE_OF = {c: z for z, cs in ZONES.items() for c in cs}
ROOT = Path("data/raw/construction-ppe")
PROPS_FILE = Path("results/metrics/zone_proportions.json")


def read_gt(label_file, names):
    """-> lista de (clase, x1, y1, x2, y2) en coordenadas normalizadas."""
    out = []
    for ln in Path(label_file).read_text().splitlines():
        p = ln.split()
        if len(p) == 5:
            cx, cy, w, h = map(float, p[1:])
            out.append((names[int(p[0])], cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out


def person_of(item, persons):
    """Índice de la persona más pequeña cuya caja contiene el centro del ítem, o None."""
    cx, cy = (item[1] + item[3]) / 2, (item[2] + item[4]) / 2
    best = None
    for i, p in enumerate(persons):
        if p[1] <= cx <= p[3] and p[2] <= cy <= p[4]:
            if best is None or (p[3] - p[1]) * (p[4] - p[2]) < (persons[best][3] - persons[best][1]) * (persons[best][4] - persons[best][2]):
                best = i
    return best


def fit(root=ROOT, split="train"):
    root = Path(root)
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    rel = {z: [] for z in ZONES}
    for lab in sorted((root / "labels" / split).glob("*.txt")):
        gt = read_gt(lab, names)
        persons = [g for g in gt if g[0] == "Person"]
        for g in gt:
            if g[0] in ZONE_OF:
                i = person_of(g, persons)
                if i is not None:
                    p = persons[i]
                    pw, ph = p[3] - p[1], p[4] - p[2]
                    rel[ZONE_OF[g[0]]].append([(g[1] - p[1]) / pw, (g[2] - p[2]) / ph, (g[3] - p[1]) / pw, (g[4] - p[2]) / ph])
    props = {}
    for z, r in rel.items():
        m = np.clip(np.median(np.array(r), axis=0), 0, 1)
        if z == "feet":
            m[0], m[2] = 0.0, 1.0
        props[z] = dict(box=[round(float(v), 3) for v in m], n=len(r))
    PROPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROPS_FILE.write_text(json.dumps(dict(split_usado=split, zonas=props), indent=2))
    return props


def load_props():
    return {z: v["box"] for z, v in json.loads(PROPS_FILE.read_text())["zonas"].items()}


def zone_rois(person_box, props):
    """person_box (x1, y1, x2, y2) en píxeles -> {zona: (x1, y1, x2, y2)}."""
    x1, y1, x2, y2 = person_box
    w, h = x2 - x1, y2 - y1
    return {z: (x1 + b[0] * w, y1 + b[1] * h, x1 + b[2] * w, y1 + b[3] * h) for z, b in props.items()}


def coverage(roi, gt):
    """Fracción del área de la caja gt que queda dentro de roi."""
    iw = max(0.0, min(roi[2], gt[2]) - max(roi[0], gt[0]))
    ih = max(0.0, min(roi[3], gt[3]) - max(roi[1], gt[1]))
    return iw * ih / max(1e-9, (gt[2] - gt[0]) * (gt[3] - gt[1]))


def iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


if __name__ == "__main__":
    print(json.dumps(fit(), indent=1))
