"""Traffic-light colour state from the detector's crop (P17).

Stage 1 (finding the light) is the YOLO `traffic light` box. Stage 2 classifies the crop with the
trained CNN (models/light_cnn.pt, see training/). Without that file it falls back to the
hand-tuned hue rule below, which counts lit-lamp pixels in each hue band.
"""

from functools import cache

import cv2
import numpy as np

import config
import light_cnn
from policy import LightState

# OpenCV hue runs 0-179. Red wraps around both ends.
_HUE_BANDS: dict[LightState, list[tuple[int, int]]] = {
    LightState.RED: [(0, 10), (165, 179)],
    LightState.YELLOW: [(14, 34)],
    LightState.GREEN: [(40, 95)],
}


def classify_by_hue(crop_bgr: np.ndarray) -> tuple[LightState, float]:
    """Returns the lit colour and its share of all lit pixels; UNKNOWN when no lamp is lit."""
    if crop_bgr.size == 0:
        return LightState.UNKNOWN, 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (sat >= config.LAMP_MIN_SATURATION) & (val >= config.LAMP_MIN_VALUE)

    counts = {
        state: int(np.count_nonzero(lit & np.logical_or.reduce([(hue >= lo) & (hue <= hi) for lo, hi in bands])))
        for state, bands in _HUE_BANDS.items()
    }
    best = max(counts, key=lambda s: counts[s])
    total = sum(counts.values())
    if counts[best] < config.LAMP_MIN_FRACTION * hue.size:
        return LightState.UNKNOWN, 0.0
    return best, counts[best] / total


@cache
def _cnn() -> light_cnn.LightCNN | None:
    return light_cnn.load()


def classify_light(crop_bgr: np.ndarray) -> tuple[LightState, float]:
    """CNN colour when the model is present; UNKNOWN below LIGHT_MIN_CONFIDENCE (treated as red)."""
    model = _cnn()
    if model is None:
        return classify_by_hue(crop_bgr)
    if crop_bgr.size == 0:
        return LightState.UNKNOWN, 0.0
    colour, confidence = light_cnn.predict(model, crop_bgr)
    if confidence < config.LIGHT_MIN_CONFIDENCE:
        return LightState.UNKNOWN, confidence
    return LightState(colour.upper()), confidence
