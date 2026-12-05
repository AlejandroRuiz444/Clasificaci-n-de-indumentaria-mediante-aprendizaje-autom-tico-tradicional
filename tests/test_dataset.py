from pathlib import Path

import pandas as pd
import pytest

from src.dataset import CLASSES, leaky_groups

MANIFEST = Path("data/splits/manifest.csv")


@pytest.fixture(scope="module")
def df():
    if not MANIFEST.exists():
        pytest.skip("falta data/splits/manifest.csv (correr python -m src.dataset)")
    return pd.read_csv(MANIFEST)


def test_no_group_in_two_splits(df):
    assert leaky_groups(df) == []


def test_leak_check_detects_a_leak(df):
    """Mutación: si un grupo se mueve a otra partición, la comprobación debe fallar."""
    bad = df.copy()
    g = bad[bad.split == "train"].group_id.iloc[0]
    bad.loc[bad.group_id == g, "split"] = "val"  # todo el grupo a val: sin fuga
    assert leaky_groups(bad) == []
    first = bad[bad.group_id == g].index[0]
    bad.loc[first, "split"] = "train"  # un recorte vuelve a train: fuga
    assert leaky_groups(bad) == [g]


def test_labels_are_known_classes(df):
    assert set(df.label) <= set(CLASSES)
    assert set(df.split) == {"train", "val"}


def test_every_class_in_both_splits(df):
    assert (df.groupby(["label", "split"]).size().unstack().notna().all().all())


def test_crop_files_exist(df):
    processed = Path("data/processed")

    if not processed.is_dir() or not any(processed.rglob("*.jpg")):
        pytest.skip("No hay imágenes procesadas disponibles")

    assert all(
        Path(p).exists()
        for p in df.image_path.sample(200, random_state=0)
    )
