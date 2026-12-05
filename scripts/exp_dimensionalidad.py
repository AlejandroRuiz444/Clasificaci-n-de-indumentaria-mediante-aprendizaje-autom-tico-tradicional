import os
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/splits/manifest.csv")
tr = (df.split == "train").to_numpy()
yt, gt = df.label[tr].to_numpy(), df.group_id[tr].to_numpy()
feats = {8: np.load("data/cache/features.npy")[tr], 16: np.load("data/cache/features_ppc16.npy")[tr]}

tr_i, va_i = next(GroupKFold(n_splits=5).split(feats[8], yt, gt))  # mismo pliegue 1 que el ajuste base
assert not set(gt[tr_i]) & set(gt[va_i])


def svc():
    return SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")


variants = [
    ("ppc16, sin PCA", 16, lambda: make_pipeline(StandardScaler(), svc())),
    ("ppc8 + PCA128", 8, lambda: make_pipeline(StandardScaler(), PCA(128, svd_solver="randomized", random_state=0), svc())),
    ("ppc8 + PCA256", 8, lambda: make_pipeline(StandardScaler(), PCA(256, svd_solver="randomized", random_state=0), svc())),
    ("ppc8 + PCA512", 8, lambda: make_pipeline(StandardScaler(), PCA(512, svd_solver="randomized", random_state=0), svc())),
    ("ppc16 + PCA256", 16, lambda: make_pipeline(StandardScaler(), PCA(256, svd_solver="randomized", random_state=0), svc())),
]
print("referencia ppc8 sin PCA: macro-F1 0.7561, fit 339 s, predict 88 s, ~480 MB estimados", flush=True)
for name, ppc, mk in variants:
    X = feats[ppc]
    m = mk()
    t = time.time(); m.fit(X[tr_i], yt[tr_i]); fit = time.time() - t
    t = time.time(); p = m.predict(X[va_i]); pred = time.time() - t
    f1 = f1_score(yt[va_i], p, average="macro")
    with tempfile.TemporaryDirectory() as d:
        fp = os.path.join(d, "m.joblib"); joblib.dump(m, fp, compress=3); mb = os.path.getsize(fp) / 1e6
    print(f"{name:16s} macroF1={f1:.4f} fit={fit:5.0f}s predict={pred:4.0f}s SV={int(m[-1].n_support_.sum())} modelo={mb:6.1f} MB", flush=True)
