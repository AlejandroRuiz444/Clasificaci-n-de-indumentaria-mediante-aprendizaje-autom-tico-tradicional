"""Examen 3, videos propios: ROI manuales (anotadas a mano) vs ROI automáticas (YOLOX + RTMPose + zonas por pose).

Uso: python -m src.compare_video CARPETA_VIDEOS anotaciones.csv [salida=compare_video]
El CSV lo produce scripts/anotar_video.py. Para cada zona anotada:
  manual : recorte de la caja anotada -> SVM del Examen 2 (y el SVM v2) restringido a las clases de la zona.
  auto   : la detección con IoU >= 0.5 con la persona anotada define las zonas por pose -> recorte -> SVM v2.
Origen del error (auto): persona sin detectar | ROI no cubre la caja anotada (cobertura < 0.5) | error del clasificador.
Los videos NO se versionan (procedencia y licencia en docs/videos.md); solo se publican las métricas.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src import predict as P
from src import zones_pose as ZP
from src.compare import COV_MIN, IOU_MIN, NONE, cm_png, cpu_name, crop, metrics
from src.detector import PersonDetector
from src.pose import PoseEstimator
from src.video import SVM_V2
from src.zones import ZONES, coverage, iou, load_props

CONF = 0.35  # mismo umbral de detección que src/eval_auto.py


def origen(cov, pred, real):
    return "roi_no_cubre" if cov < COV_MIN else ("correcto" if pred == real else "error_clasificador")


def main(carpeta, csv_path, nombre="compare_video"):
    ann = pd.read_csv(csv_path)
    ex2, v2, props, par = P.load(), P.load(SVM_V2), load_props(), ZP.load()
    det_model, pose = PersonDetector(), PoseEstimator()
    T = {"detector": [], "pose": [], "clasificador": []}
    rows = []
    for (clip, fr), g in ann.groupby(["clip", "frame"]):
        cap = cv2.VideoCapture(str(Path(carpeta) / clip))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
        ok, img = cap.read()
        cap.release()
        if not ok:
            print("no se pudo leer", clip, fr)
            continue
        t = time.perf_counter(); dets = det_model.detect(img); T["detector"].append((time.perf_counter() - t) * 1000)
        dets = dets[dets[:, 4] >= CONF] if len(dets) else dets
        t = time.perf_counter(); kp, sc = pose(img, dets); T["pose"].append((time.perf_counter() - t) * 1000)
        for r in g.itertuples():
            gbox, pbox = (r.x1, r.y1, r.x2, r.y2), (r.px1, r.py1, r.px2, r.py2)
            row = dict(clip=clip, frame=int(fr), persona=r.persona, zona=r.zona, real=r.clase)
            c = crop(img, gbox)
            row["pred_manual"] = P.predict(ex2, c, ZONES[r.zona])[0] if c is not None else NONE
            row["pred_manual_v2"] = P.predict(v2, c, ZONES[r.zona])[0] if c is not None else NONE
            j = max(range(len(dets)), key=lambda k: iou(dets[k][:4], pbox), default=None)
            if j is None or iou(dets[j][:4], pbox) < IOU_MIN:
                row.update(pred_auto=NONE, origen_auto="persona_no_detectada", cobertura=0.0)
            else:
                cand = [(roi, o) for z, roi, o in ZP.zone_rois(dets[j][:4], kp[j], sc[j], par, props) if z == r.zona]
                roi, o = max(cand, key=lambda t: coverage(t[0], gbox))
                cov, c = coverage(roi, gbox), crop(img, roi)
                t = time.perf_counter()
                pred = P.predict(v2, c, ZONES[r.zona])[0] if c is not None else NONE
                T["clasificador"].append((time.perf_counter() - t) * 1000)
                row.update(pred_auto=pred, origen_auto=origen(cov, pred, r.clase), cobertura=round(cov, 3), origen_zona=o)
            rows.append(row)
    df = pd.DataFrame(rows)
    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    df.to_csv(f"results/predictions/{nombre}_cases.csv", index=False)
    out = dict(casos=len(df), fotogramas=int(df.groupby(["clip", "frame"]).ngroups), clips=sorted(df["clip"].unique().tolist()),
               por_clip=df.groupby("clip").size().to_dict(), origen_error_auto=df.origen_auto.value_counts().to_dict(),
               umbrales=dict(iou_persona=IOU_MIN, cobertura_roi=COV_MIN, confianza_detector=CONF))
    for col, tit in (("pred_manual", "manual (SVM Examen 2)"), ("pred_manual_v2", "manual (SVM v2)"), ("pred_auto", "automático (SVM v2)")):
        m, lab = metrics(df.real, df[col])
        out[col] = m
        cm_png(df.real, df[col], lab, f"results/figures/{nombre}_{col}.png", f"Video: ROI {tit}")
    w = slice(2, None)  # descarta calentamiento
    med = lambda v: float(np.median(v[w] if len(v) > 4 else v)) if len(v) else None
    out["tiempos_ms"] = dict(detector_por_fotograma=med(T["detector"]), pose_por_fotograma=med(T["pose"]), clasificador_por_zona=med(T["clasificador"]))
    out["equipo"] = dict(cpu=cpu_name(), nucleos=os.cpu_count(), so=platform.platform(), python=platform.python_version(), opencv=cv2.__version__)
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    Path(f"results/metrics/{nombre}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps({k: (v if not isinstance(v, dict) or "macro_f1" not in v else dict(n=v["n"], acc=round(v["accuracy"], 3), macro_f1=round(v["macro_f1"], 3)))
                      for k, v in out.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(*sys.argv[1:4])
