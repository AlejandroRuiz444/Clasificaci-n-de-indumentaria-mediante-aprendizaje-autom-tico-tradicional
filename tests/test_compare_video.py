from src.compare_video import origen


def test_origen_del_error():
    assert origen(0.3, "helmet", "helmet") == "roi_no_cubre"  # la ROI no cubre: no se culpa al clasificador aunque acierte
    assert origen(0.8, "helmet", "helmet") == "correcto"
    assert origen(0.8, "no_helmet", "helmet") == "error_clasificador"
