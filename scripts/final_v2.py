"""Examen 3 v2: zonas por pose + SVM reentrenado con recortes automáticos. Decisiones tomadas en DEV; aquí se ajusta con TODO train
y se evalúa UNA vez en val. Incluye ablaciones fijadas de antemano (zonas fijas/pose x SVM original/reentrenado)."""
import json, time, joblib, cv2, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from src import eval_auto as E, pose as K, zones_pose as ZP, predict as P
from src.compare import metrics, cm_png
from src.features import extract_features

ctr, cva = K.load_cache("train"), K.load_cache("val")
trs, vas = sorted(ctr), sorted(cva)
par = ZP.fit(E.pose_samples("train", trs, ctr))                       # solo train
X, y = E.auto_crops("train", trs, ctr, par)
print("recortes automáticos de train:", len(y))
svm2 = E.fit_svm(extra=(X, y)); joblib.dump(svm2, "models/svm_ppe_auto.joblib", compress=3)
svm1 = P.load()
res, out = {}, {}
for nombre, svm, modo in (("pose+SVM_reentrenado (v2)", svm2, "pose"), ("pose+SVM_original", svm1, "pose"),
                          ("fijo+SVM_reentrenado", svm2, "fijo"), ("fijo+SVM_original (v1)", svm1, "fijo")):
    df = E.evaluate("val", vas, cva, svm, modo, par=par)
    res[nombre] = E.resumen(df, nombre); out[nombre] = df
v2 = out["pose+SVM_reentrenado (v2)"]; v2.to_csv("results/predictions/compare_v2_cases.csv", index=False)
labs = metrics(v2.real, v2.pred_auto)[1]
cm_png(v2.real, v2.pred_auto, labs, "results/figures/confusion_auto_v2.png", "ROI automáticas v2 (YOLOX + pose + SVM reentrenado)")
# Examen 2: ¿cambió el desempeño sobre recortes anotados? (misma partición val de recortes)
m = pd.read_csv("data/splits/manifest.csv"); F = np.load("data/cache/features_ppc16.npy")
k = (m.split == "val").to_numpy(); Xv, yv = F[k], m.label[k].to_numpy()
e2 = {n: float(f1_score(yv, s["model"].predict(Xv[:, s["cols"][0]:s["cols"][1]]), average="macro")) for n, s in (("original", svm1), ("reentrenado", svm2))}
print("Examen 2 macro-F1 en recortes val:", e2)
# tiempos de la pose por persona (30 imágenes val)
pe, ts, n = K.PoseEstimator(), [], 0
for s in vas[:30]:
    c = cva[s]
    if len(c["dets"]) == 0: continue
    img = cv2.imread(str(next((E.ROOT / "images" / "val").glob(s + ".*"))))
    t = time.perf_counter(); pe(img, c["dets"]); ts.append((time.perf_counter() - t) * 1000 / len(c["dets"]))
print("pose ms/persona mediana:", round(float(np.median(ts)), 1))
json.dump(dict(n=len(v2), ablaciones={k: dict(accuracy=v["accuracy"], macro_f1=v["macro_f1"], por_clase=v["por_clase"]) for k, v in res.items()},
               origen_v2=v2.origen_auto.value_counts().to_dict(), zonas_v2=v2.origen_zona.value_counts().to_dict(),
               cobertura_mediana_v2=v2[v2.origen_auto != "persona_no_detectada"].groupby("zona").cobertura.median().round(3).to_dict(),
               examen2_macro_f1_recortes_val=e2, pose_ms_por_persona=float(np.median(ts))),
          open("results/metrics/compare_v2.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
