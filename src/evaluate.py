"""E2-11: evaluación ÚNICA en test (split == "val") del modelo guardado. No usar para elegir parámetros.

Salidas: results/metrics/{metrics,classification_report}.json, results/figures/confusion_matrix.png,
results/predictions/predictions.csv, results/figures/examples_{hits,errors}.png
"""
import json
from pathlib import Path

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.dataset import CLASSES


def grid_png(rows, path, title, n=24):
    rows = rows.sample(min(n, len(rows)), random_state=0)
    fig, ax = plt.subplots(4, 6, figsize=(14, 10))
    for a in ax.ravel():
        a.axis("off")
    for a, (_, r) in zip(ax.ravel(), rows.iterrows()):
        a.imshow(cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB))
        a.set_title(f"real: {r.label}\npred: {r.pred}", fontsize=8, color="green" if r.label == r.pred else "red")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    saved = joblib.load("models/svm_ppe.joblib")
    df = pd.read_csv("data/splits/manifest.csv")
    X = np.load("data/cache/features_ppc16.npy")
    m = (df.split == "val").to_numpy()
    lo, hi = saved["cols"]
    te = df[m].copy()
    scores = saved["model"].decision_function(X[m][:, lo:hi])
    te["pred"] = saved["model"].classes_[scores.argmax(1)] if scores.ndim == 2 else saved["model"].predict(X[m][:, lo:hi])
    y, p = te.label.to_numpy(), te.pred.to_numpy()

    rep = classification_report(y, p, labels=CLASSES, output_dict=True, zero_division=0)
    metrics = dict(experiment=saved["experiment"], n_test=int(m.sum()), accuracy=float(accuracy_score(y, p)),
                   macro_f1=float(f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)))
    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    Path("results/metrics/metrics.json").write_text(json.dumps(metrics, indent=2))
    Path("results/metrics/classification_report.json").write_text(json.dumps(rep, indent=2))

    cm = confusion_matrix(y, p, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clase real")
    ax.set_title("Matriz de confusión (test)")
    fig.tight_layout()
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    fig.savefig("results/figures/confusion_matrix.png", dpi=120)
    plt.close(fig)

    Path("results/predictions").mkdir(parents=True, exist_ok=True)
    te.drop(columns=[]).to_csv("results/predictions/predictions.csv", index=False)
    grid_png(te[te.label == te.pred], "results/figures/examples_hits.png", "Aciertos (muestra aleatoria)")
    grid_png(te[te.label != te.pred], "results/figures/examples_errors.png", "Errores (muestra aleatoria)")

    print(json.dumps(metrics, indent=2))
    print(pd.DataFrame(rep).T.round(3).loc[CLASSES + ["macro avg"], ["precision", "recall", "f1-score", "support"]])
    pairs = pd.crosstab(te.label, te.pred).stack().reset_index(name="n")
    print("\nconfusiones más frecuentes:\n", pairs[pairs.label != pairs.pred].sort_values("n", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
