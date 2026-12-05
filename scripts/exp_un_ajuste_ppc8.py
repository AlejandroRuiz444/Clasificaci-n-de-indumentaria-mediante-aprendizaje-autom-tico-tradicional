import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("data/splits/manifest.csv")
X = np.load("data/cache/features.npy")
tr = (df.split == "train").to_numpy()
Xt, yt, gt = X[tr], df.label[tr].to_numpy(), df.group_id[tr].to_numpy()
print("train:", Xt.shape, "grupos:", len(set(gt)))

tr_i, va_i = next(GroupKFold(n_splits=5).split(Xt, yt, gt))
assert not set(gt[tr_i]) & set(gt[va_i])
print("pliegue 1: fit", len(tr_i), "val", len(va_i))

d = DummyClassifier(strategy="most_frequent").fit(Xt[tr_i], yt[tr_i])
print("línea base (clase más frecuente) macro-F1:", round(f1_score(yt[va_i], d.predict(Xt[va_i]), average="macro", zero_division=0), 4))

m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"))
t = time.time()
m.fit(Xt[tr_i], yt[tr_i])
fit_s = time.time() - t
t = time.time()
p = m.predict(Xt[va_i])
print(f"1 ajuste SVC RBF (C=10, gamma=scale): fit {fit_s:.0f} s, predict {time.time() - t:.0f} s")
print("macro-F1 pliegue 1 (SOLO validación cruzada del train):", round(f1_score(yt[va_i], p, average="macro"), 4))
print("vectores de soporte:", int(m[-1].n_support_.sum()))
