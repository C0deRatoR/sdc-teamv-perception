import json

import pytest

from distance import (
    calibrate_focal_px,
    centre_x,
    default_focal_px,
    estimate_distance,
    is_plausible_focal,
    lateral_offset,
    load_focal_px,
)

FOCAL = 900.0


def person_keypoints(cx, shoulder_y, metres_per_px, turned=False, confidence=0.9):
    """17 COCO keypoints for an upright adult; only shoulders and hips are filled in."""
    kps = [(0.0, 0.0, 0.0)] * 17
    half_shoulders = 0.37 / 2 / metres_per_px * (0.3 if turned else 1.0)
    hip_y = shoulder_y + 0.50 / metres_per_px
    kps[5], kps[6] = (cx - half_shoulders, shoulder_y, confidence), (cx + half_shoulders, shoulder_y, confidence)
    kps[11], kps[12] = (cx - half_shoulders * 0.8, hip_y, confidence), (cx + half_shoulders * 0.8, hip_y, confidence)
    return kps


def test_box_only_distance_from_full_body_height():
    # 1.7 m person, 340 px tall with focal 800 px -> 4 m.
    assert estimate_distance("person", (100, 100, 160, 440), None, 800) == pytest.approx(4.0)


def test_legs_cut_off_uses_torso_not_box_height():
    # True distance 1.5 m: 900 px focal -> 600 px per metre. Box is cut at the frame bottom (only 500 px tall).
    mpp = 1.5 / FOCAL
    kps = person_keypoints(640, 150, mpp)
    assert estimate_distance("person", (400, 60, 880, 560), kps, FOCAL) == pytest.approx(1.5, rel=0.01)


def test_turned_sideways_still_uses_torso():
    mpp = 2.0 / FOCAL
    kps = person_keypoints(640, 200, mpp, turned=True)
    assert estimate_distance("person", (560, 100, 720, 100 + 1.7 / mpp), kps, FOCAL) == pytest.approx(2.0, rel=0.01)


def test_outstretched_arms_do_not_shrink_distance():
    # Arms out make the box 1.6 m wide; box width must not be used for people with keypoints.
    mpp = 2.0 / FOCAL
    kps = person_keypoints(640, 200, mpp)
    wide_box = (640 - 0.8 / mpp, 100, 640 + 0.8 / mpp, 100 + 1.7 / mpp)
    assert estimate_distance("person", wide_box, kps, FOCAL) == pytest.approx(2.0, rel=0.01)


def test_low_confidence_keypoints_are_ignored():
    mpp = 2.0 / FOCAL
    kps = person_keypoints(640, 200, mpp, confidence=0.1)
    box = (600, 100, 600 + 0.5 / mpp, 100 + 1.7 / mpp)
    assert estimate_distance("person", box, kps, FOCAL) == pytest.approx(2.0)


def test_calibration_round_trip_with_keypoints():
    kps = person_keypoints(640, 150, 1.0 / 450)
    box = (400, 60, 880, 719)
    focal = calibrate_focal_px("person", box, kps, 2.0)
    assert estimate_distance("person", box, kps, focal) == pytest.approx(2.0)


def test_implausible_calibration_is_rejected(tmp_path):
    assert is_plausible_focal(default_focal_px(1280), 1280)
    assert not is_plausible_focal(2293, 1280)  # the bad calibration seen in the first live test
    bad = tmp_path / "calibration.json"
    bad.write_text(json.dumps({"focal_px": 2293}))
    assert load_focal_px(bad, 1280) is None
    assert load_focal_px(tmp_path / "missing.json", 1280) is None


def test_centre_uses_shoulders_when_visible():
    kps = person_keypoints(700, 200, 0.003)
    assert centre_x((300, 0, 1000, 10), kps) == pytest.approx(700)
    assert centre_x((300, 0, 1000, 10), None) == 650


def test_lateral_offset_sign():
    assert lateral_offset(740, 2.0, 800, 1280) > 0
    assert lateral_offset(540, 2.0, 800, 1280) < 0
    assert lateral_offset(640, 2.0, 800, 1280) == 0
