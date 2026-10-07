import cv2
import numpy as np
import pytest

from policy import LightState
import light_cnn
from traffic_light import classify_by_hue, classify_light


def light_crop(lit_bgr):
    """Dark housing with three lamps; only the one matching lit_bgr glows."""
    crop = np.full((90, 36, 3), 30, np.uint8)
    lamps = {(0, 0, 255): 15, (0, 200, 255): 45, (0, 255, 0): 75}
    for colour, y in lamps.items():
        cv2.circle(crop, (18, y), 12, colour if colour == lit_bgr else (40, 40, 40), -1)
    return crop


@pytest.mark.parametrize(
    "lit, expected",
    [((0, 0, 255), LightState.RED), ((0, 200, 255), LightState.YELLOW), ((0, 255, 0), LightState.GREEN)],
)
def test_lit_lamp_colour(lit, expected):
    state, confidence = classify_by_hue(light_crop(lit))
    assert state is expected and confidence > 0.9


def test_dark_light_is_unknown():
    assert classify_by_hue(light_crop(None))[0] is LightState.UNKNOWN


def test_empty_crop_is_unknown():
    assert classify_by_hue(np.zeros((0, 0, 3), np.uint8))[0] is LightState.UNKNOWN


cnn_required = pytest.mark.skipif(not light_cnn.MODEL_PATH.exists(), reason="no trained model")


@cnn_required
@pytest.mark.parametrize(
    "lit, expected",
    [((0, 0, 255), LightState.RED), ((0, 200, 255), LightState.YELLOW), ((0, 255, 0), LightState.GREEN)],
)
def test_trained_cnn_reads_lit_lamp(lit, expected):
    state, confidence = classify_light(light_crop(lit))
    assert state is expected and confidence >= 0.8


@cnn_required
def test_unlit_light_is_unknown_with_cnn():
    assert classify_light(light_crop(None))[0] is LightState.UNKNOWN
