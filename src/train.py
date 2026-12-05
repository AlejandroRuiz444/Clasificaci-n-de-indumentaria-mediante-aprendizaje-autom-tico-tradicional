"""E2-10 / E2-11: experimentos con GroupKFold(5) sobre train y entrenamiento final.

Uso:  python -m src.train cv            -> results/metrics/cv_experiments.json
      python -m src.train final <exp>   -> models/svm_ppe.joblib (con los mejores parámetros del cv)
El test (split == "val") NO se usa aquí: solo en evaluate.py.
Características: HOG con celdas de 16x16 (1764) + HSV (512), caché data/cache/features_ppc16.npy.
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

# un hilo de BLAS por proceso: GridSearchCV ya paraleliza entre ajustes (con hilos extra se estorban)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

MANIFEST, CACHE, PPC = "data/splits/manifest.csv", "data/cache/features_ppc16.npy", 16
HOG_COLS, HSV_COLS, ALL_COLS = slice(0, 1764), slice(1764, 2276), slice(0, 2276)
PCA_N = 256


def load_train():
    df = pd.read_csv(MANIFEST)
    m = (df.split == "train").to_numpy()
    return np.load(CACHE)[m], df.label[m].to_numpy(), df.group_id[m].to_numpy()


def pipe(kind):
    svc = lambda: SVC(kernel="rbf", class_weight="balanced")
    pca = lambda: PCA(PCA_N, svd_solver="randomized", random_state=0)
    return {
        "linear": Pipeline([("sc", StandardScaler()), ("clf", LinearSVC(class_weight="balanced", dual=False, max_iter=3000))]),
        "rbf": Pipeline([("sc", StandardScaler()), ("clf", svc())]),
        "rbf_pca": Pipeline([("sc", StandardScaler()), ("pca", pca()), ("clf", svc())]),
        "rf": Pipeline([("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=0, n_jobs=1))]),
    }[kind]


# nombre -> (columnas, tipo de pipeline)
EXPERIMENTS = {
    "1_HOG_lineal": (HOG_COLS, "linear"),
    "2_HOG_RBF": (HOG_COLS, "rbf_pca"),
    "3_HSV_RBF": (HSV_COLS, "rbf"),
    "4_HOG+HSV_RBF": (ALL_COLS, "rbf_pca"),
    "5_HOG+HSV_RF": (ALL_COLS, "rf"),
}


def grid(kind, X, y):
    if kind == "linear":
        return {"clf__C": [0.0001, 0.001, 0.01, 0.1]}
    if kind == "rf":
        return {"clf__min_samples_leaf": [1, 3, 5, 10]}
    # gamma de referencia = el "scale" de sklearn calculado sobre los datos ya transformados (solo train, sin etiquetas)
    prep = pipe(kind)[:-1].fit(X)
    Z = prep.transform(X)
    g0 = 1.0 / (Z.shape[1] * Z.var())
    return {"clf__C": [1, 10, 100, 1000], "clf__gamma": [g0 / 3, g0, g0 * 3]}


def run_cv():
    X, y, g = load_train()
    cv = GroupKFold(n_splits=5)
    out = {}
    for name, (cols, kind) in EXPERIMENTS.items():
        Xe = X[:, cols]
        gr = grid(kind, Xe, y)
        s = GridSearchCV(pipe(kind), gr, cv=cv, scoring="f1_macro", n_jobs=max(1, (os.cpu_count() or 2) - 1), refit=False)
        t = time.time()
        s.fit(Xe, y, groups=g)
        r, b = s.cv_results_, s.best_index_
        edge = [k for k, v in s.best_params_.items() if v in (min(gr[k]), max(gr[k]))]
        out[name] = dict(kind=kind, dim=int(Xe.shape[1]), best_params={k: float(v) for k, v in s.best_params_.items()}, params_en_borde=edge,
                         cv_macro_f1_mean=float(r["mean_test_score"][b]), cv_macro_f1_std=float(r["std_test_score"][b]),
                         mean_fit_s=float(r["mean_fit_time"][b]), mean_score_s=float(r["mean_score_time"][b]),
                         n_candidates=len(r["params"]), wall_s=round(time.time() - t))
        print(name, json.dumps(out[name]), flush=True)
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    Path("results/metrics/cv_experiments.json").write_text(json.dumps(out, indent=2))
    return out


def fit_final(name):
    X, y, _ = load_train()
    cols, kind = EXPERIMENTS[name]
    params = json.loads(Path("results/metrics/cv_experiments.json").read_text())[name]["best_params"]
    # El JSON guarda todo como decimal (3.0); el Random Forest exige un número entero de ejemplos por hoja
    if "clf__min_samples_leaf" in params:
        params["clf__min_samples_leaf"] = int(params["clf__min_samples_leaf"])
    m = pipe(kind).set_params(**params).fit(X[:, cols], y)
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": m, "experiment": name, "ppc": PPC, "cols": (cols.start, cols.stop), "classes": list(m.classes_)},
                "models/svm_ppe.joblib", compress=3)
    print("modelo guardado:", name, f"{os.path.getsize('models/svm_ppe.joblib') / 1e6:.1f} MB")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    run_cv() if sys.argv[1] == "cv" else fit_final(sys.argv[2])
