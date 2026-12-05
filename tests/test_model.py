from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import pytest

from src.dataset import CLASSES
from src.features import extract_features

MODEL = Path("models/svm_ppe.joblib")
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="falta models/svm_ppe.joblib (python -m src.train final ...)")


def test_model_loads_and_predicts_a_new_image():
    saved = joblib.load(MODEL)
    assert set(saved["classes"]) == set(CLASSES)
    row = pd.read_csv("data/splits/manifest.csv").iloc[0]
    f = extract_features(cv2.imread(row.image_path), ppc=saved["ppc"])[None, saved["cols"][0]:saved["cols"][1]]
    pred = saved["model"].predict(f)[0]
    scores = saved["model"].decision_function(f)
    assert pred in CLASSES and scores.shape == (1, len(CLASSES))


def test_prediction_is_deterministic():
    saved = joblib.load(MODEL)
    f = extract_features(np.random.default_rng(0).integers(0, 256, (50, 40, 3), dtype=np.uint8), ppc=saved["ppc"])[None]
    f = f[:, saved["cols"][0]:saved["cols"][1]]
    assert (saved["model"].predict(f) == saved["model"].predict(f)).all()
