import pytest

from src.zones import ZONES, coverage, iou, load_props, zone_rois

PROPS = {"head": [0.25, 0.0, 0.75, 0.2], "torso": [0.0, 0.2, 1.0, 0.6], "feet": [0.0, 0.8, 1.0, 1.0]}


def test_zone_rois_scale_and_offset():
    r = zone_rois((100, 200, 200, 400), PROPS)
    assert r["head"] == (125, 200, 175, 240)
    assert r["feet"] == (100, 360, 200, 400)


def test_coverage_and_iou():
    assert coverage((0, 0, 10, 10), (2, 2, 4, 4)) == 1.0
    assert coverage((0, 0, 10, 10), (8, 8, 12, 12)) == pytest.approx(0.25)
    assert coverage((0, 0, 1, 1), (5, 5, 6, 6)) == 0.0
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert iou((0, 0, 10, 10), (10, 0, 20, 10)) == 0.0


def test_each_zone_only_allows_its_own_classes():
    assert ZONES == {"head": ("helmet", "no_helmet"), "torso": ("vest", "no_vest"), "feet": ("boots", "no_boots")}


def test_fitted_proportions_are_valid_boxes():
    try:
        props = load_props()
    except FileNotFoundError:
        pytest.skip("falta results/metrics/zone_proportions.json (python -m src.zones)")
    for z, (l, t, r, b) in props.items():
        assert 0 <= l < r <= 1 and 0 <= t < b <= 1, z
    assert props["head"][3] <= props["torso"][3] <= props["feet"][3]  # cabeza arriba, pies abajo
