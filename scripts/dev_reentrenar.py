"""DEV: reentrena el SVM con recortes de las zonas automáticas (pose) de las imágenes de train (sin DEV) y evalúa en DEV."""
import joblib, numpy as np
from src import eval_auto as E, pose as K, zones_pose as ZP
tr, dev = E.dev_split()
cache = K.load_cache("train")
par = ZP.fit(E.pose_samples("train", tr, cache), path=ZP.FILE.with_name("zone_pose_params_dev.json"))
X, y = E.auto_crops("train", tr, cache, par)
print("recortes automáticos extra:", len(y), dict(zip(*np.unique(y, return_counts=True))))
np.save("data/cache/dev_auto_X.npy", X); np.save("data/cache/dev_auto_y.npy", y)
svm = E.fit_svm(exclude_stems=dev, extra=(X, y)); joblib.dump(svm, "results/dev_svm_auto.joblib", compress=3)
E.resumen(E.evaluate("train", dev, cache, svm, "pose", par=par), "pose + SVM reentrenado con recortes automáticos")
