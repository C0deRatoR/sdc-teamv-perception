import pytest

from distance import calibrate_focal_px, estimate_distance, lateral_offset


def test_distance_from_full_body_height():
    # 1.7 m person, 340 px tall with focal 800 px -> 4 m.
    assert estimate_distance((100, 100, 160, 440), "person", 800) == pytest.approx(4.0)


def test_close_person_cut_off_by_frame_uses_width():
    # Too close: only 300 px of height visible, but 400 px wide -> width says 1 m, height says 4.5 m.
    assert estimate_distance((0, 0, 400, 300), "person", 800) == pytest.approx(1.0)


def test_calibration_round_trip():
    box = (100, 50, 180, 430)
    focal = calibrate_focal_px(box, "person", 2.0)
    assert estimate_distance(box, "person", focal) == pytest.approx(2.0)


def test_lateral_offset_sign():
    assert lateral_offset((700, 0, 780, 10), 2.0, 800, 1280) > 0
    assert lateral_offset((500, 0, 580, 10), 2.0, 800, 1280) < 0
    assert lateral_offset((600, 0, 680, 10), 2.0, 800, 1280) == 0
