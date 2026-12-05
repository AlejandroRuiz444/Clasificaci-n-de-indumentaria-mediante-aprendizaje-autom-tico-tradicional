"""Examen 3: ROI manuales (cajas anotadas en el dataset) vs ROI automáticas (YOLOX + zonas) con el MISMO SVM.

Casos = cajas anotadas de helmet/no_helmet (cabeza), vest/no_vest (torso), boots/no_boots (pies) cuyo centro cae dentro
de una caja Person anotada, en las imágenes val (nunca usadas para entrenar ni para ajustar zonas).
  manual : recorte de la caja anotada -> SVM restringido a las clases de su zona.
  auto   : YOLOX detecta personas; la detección con IoU >= 0.5 con la persona anotada define las zonas
           (proporciones de zones.py) -> recorte de la zona -> SVM restringido.
Origen del error (auto): persona sin detectar | ROI no cubre la caja anotada (cobertura < 0.5) | error del clasificador.
Uso: python -m src.compare   (opcional: python -m src.compare 40  -> solo 40 imágenes)
"""
import json
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src import predict as P
from src.detector import PersonDetector
from src.zones import ROOT, ZONE_OF, ZONES, coverage, iou, load_props, person_of, read_gt, zone_rois

CLASSES6 = [c for cs in ZONES.values() for c in cs]
NONE = "sin_deteccion"
COV_MIN, IOU_MIN = 0.5, 0.5


def crop(img, box):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2] if x2 - x1 >= 2 and y2 - y1 >= 2 else None


def cpu_name():
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return platform.processor()


def run(limit=None):
    names = yaml.safe_load((ROOT / "data.yaml").read_text())["names"]
    props, saved, det = load_props(), P.load(), PersonDetector()
    T = defaultdict(list)  # tiempos en ms
    rows = []
    labs = sorted((ROOT / "labels" / "val").glob("*.txt"))[: limit or None]
    for lab in labs:
        gt = read_gt(lab, names)
        persons = [g for g in gt if g[0] == "Person"]
        items = [(g, person_of(g, persons)) for g in gt if g[0] in ZONE_OF]
        items = [(g, i) for g, i in items if i is not None]
        if not items:
            continue
        img = cv2.imread(str(next((ROOT / "images" / "val").glob(lab.stem + ".*"))))
        H, W = img.shape[:2]
        sc = np.array([W, H, W, H])
        t = time.perf_counter()
        dets = det.detect(img)
        T["detector"].append((time.perf_counter() - t) * 1000)
        for g, pi in items:
            zone, gbox = ZONE_OF[g[0]], np.array(g[1:5]) * sc
            pbox = np.array(persons[pi][1:5]) * sc
            row = dict(image=lab.stem, zona=zone, real=g[0])
            # manual
            c = crop(img, gbox)
            row["pred_manual"] = P.predict(saved, c, ZONES[zone])[0] if c is not None else NONE
            # auto
            best = max(((iou(d[:4], pbox), j) for j, d in enumerate(dets)), default=(0, -1))
            if best[0] < IOU_MIN:
                row.update(pred_auto=NONE, origen_auto="persona_no_detectada", cobertura=0.0, iou_roi=0.0)
            else:
                t = time.perf_counter()
                roi = zone_rois(dets[best[1]][:4], props)[zone]
                T["zonas"].append((time.perf_counter() - t) * 1000)
                cov = coverage(roi, gbox)
                c = crop(img, roi)
                pred = P.predict(saved, c, ZONES[zone])[0] if c is not None else NONE
                origen = "roi_no_cubre" if cov < COV_MIN else ("correcto" if pred == g[0] else "error_clasificador")
                row.update(pred_auto=pred, origen_auto=origen, cobertura=round(cov, 3), iou_roi=round(iou(roi, gbox), 3))
            rows.append(row)
    return pd.DataFrame(rows), T, saved


def time_classifier(saved, n=200):
    """ms por recorte de extracción de características y de SVM (sobre recortes reales de test)."""
    from src.features import extract_features

    m = pd.read_csv("data/splits/manifest.csv")
    crops = [cv2.imread(p) for p in m[m.split == "val"].image_path.sample(n, random_state=0)]
    lo, hi = saved["cols"]
    tf, ts = [], []
    for c in crops:
        t = time.perf_counter(); f = extract_features(c, ppc=saved["ppc"])[None, lo:hi]; tf.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); saved["model"].decision_function(f); ts.append((time.perf_counter() - t) * 1000)
    return tf, ts


def metrics(y, p):
    labels = CLASSES6 + ([NONE] if NONE in set(p) else [])
    rep = classification_report(y, p, labels=CLASSES6, output_dict=True, zero_division=0)
    return dict(n=len(y), accuracy=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, labels=CLASSES6, average="macro", zero_division=0)),
                por_clase={c: dict(precision=rep[c]["precision"], recall=rep[c]["recall"], f1=rep[c]["f1-score"], n=int(rep[c]["support"])) for c in CLASSES6}), labels


def cm_png(y, p, labels, path, title):
    cm = confusion_matrix(y, p, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES6)), CLASSES6)
    ax.set_ylim(len(CLASSES6) - 0.5, -0.5)
    for i in range(len(CLASSES6)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase real")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(limit=None):
    df, T, saved = run(limit)
    tf, ts = time_classifier(saved)
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/predictions/compare_cases.csv", index=False)
    man, lab_m = metrics(df.real, df.pred_manual)
    aut, lab_a = metrics(df.real, df.pred_auto)
    det = df[df.origen_auto != "persona_no_detectada"]
    man_det, _ = metrics(det.real, det.pred_manual)
    aut_det, _ = metrics(det.real, det.pred_auto)
    cm_png(df.real, df.pred_manual, lab_m, "results/figures/confusion_manual.png", "ROI manuales (cajas anotadas)")
    cm_png(df.real, df.pred_auto, lab_a, "results/figures/confusion_auto.png", "ROI automáticas (YOLOX + zonas)")

    origen = df.origen_auto.value_counts().to_dict()
    man_wrong = df.real != df.pred_manual
    out = dict(
        casos=len(df), imagenes=int(df.image.nunique()), umbrales=dict(iou_persona=IOU_MIN, cobertura_roi=COV_MIN),
        manual_todos=man, auto_todos=aut, mismos_casos_con_persona_detectada=dict(n=len(det), manual=man_det, auto=aut_det),
        origen_error_auto=origen,
        auto_mal_pero_manual_bien=int(((df.real != df.pred_auto) & ~man_wrong).sum()),
        auto_mal_y_manual_mal=int(((df.real != df.pred_auto) & man_wrong).sum()),
        cobertura_mediana_por_zona=df[df.origen_auto != "persona_no_detectada"].groupby("zona").cobertura.median().round(3).to_dict(),
        iou_roi_mediano_por_zona=df[df.origen_auto != "persona_no_detectada"].groupby("zona").iou_roi.median().round(3).to_dict(),
        tiempos_ms=dict(detector_por_imagen_mediana=float(np.median(T["detector"])), zonas_por_persona_mediana=float(np.median(T["zonas"])),
                        caracteristicas_por_recorte_mediana=float(np.median(tf)), svm_por_recorte_mediana=float(np.median(ts)),
                        n_imagenes=len(T["detector"])),
        equipo=dict(cpu=cpu_name(), nucleos=os.cpu_count(), so=platform.platform(), python=platform.python_version(), opencv=cv2.__version__),
    )
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    Path("results/metrics/compare.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("manual_todos", "auto_todos", "mismos_casos_con_persona_detectada")}, indent=1, ensure_ascii=False))
    for k in ("manual_todos", "auto_todos"):
        print(k, "macro-F1", round(out[k]["macro_f1"], 4), "acc", round(out[k]["accuracy"], 4), "n", out[k]["n"])
    d = out["mismos_casos_con_persona_detectada"]
    print("solo con persona detectada: n", d["n"], "| manual macro-F1", round(d["manual"]["macro_f1"], 4), "| auto macro-F1", round(d["auto"]["macro_f1"], 4))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
