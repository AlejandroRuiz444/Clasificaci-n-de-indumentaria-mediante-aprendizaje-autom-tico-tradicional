"""Desarrollo en DEV (150 imágenes apartadas de train; el SVM de desarrollo no las ve): umbral del detector, zonas fijas vs por pose."""
import joblib, os, sys
from src import eval_auto as E, pose as K, zones_pose as ZP
tr, dev = E.dev_split()
cache = K.load_cache("train")
svm_path = "results/dev_svm_base.joblib"
if os.path.exists(svm_path): svm = joblib.load(svm_path)
else:
    svm = E.fit_svm(exclude_stems=dev); joblib.dump(svm, svm_path, compress=3)
par = ZP.fit(E.pose_samples("train", tr, cache), path=ZP.FILE.with_name("zone_pose_params_dev.json"))
print("params pose (train sin dev):", par)
for conf in (0.35,):
    E.resumen(E.evaluate("train", dev, cache, svm, "fijo", conf=conf), f"fijo  conf={conf}")
for conf in (0.25, 0.35):
    E.resumen(E.evaluate("train", dev, cache, svm, "pose", par=par, conf=conf), f"pose  conf={conf}")
