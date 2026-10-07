"""Monocular distance from known real sizes (P07), and the one-key focal-length calibration.

Pinhole camera: distance = focal_px * real_size_m / size_px.

For people we use body keypoints (torso length, shoulder width) as well as box height. Every
cue can only look *smaller* than it really is (legs cut off by the frame or a desk, body turned
sideways, bending), and a smaller pixel size reads as *farther*. So the cue giving the nearest
distance is the most trustworthy one, and we take the minimum.
"""

import json
import math
from collections.abc import Sequence
from pathlib import Path

import config

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
Keypoints = Sequence[tuple[float, float, float]]  # 17 COCO keypoints: x, y, confidence

LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP = 5, 6, 11, 12


def default_focal_px(frame_width: int) -> float:
    return (frame_width / 2) / math.tan(math.radians(config.ASSUMED_HFOV_DEG / 2))


def implied_hfov_deg(focal_px: float, frame_width: int) -> float:
    return math.degrees(2 * math.atan((frame_width / 2) / focal_px))


def _midpoint(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float]:
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def _visible(keypoints: Keypoints, *indices: int) -> bool:
    return all(keypoints[i][2] >= config.KEYPOINT_MIN_CONFIDENCE for i in indices)


def torso_points(keypoints: Keypoints) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Shoulder midpoint and hip midpoint, when all four keypoints are confidently visible."""
    if not _visible(keypoints, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP):
        return None
    return (
        _midpoint(keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER]),
        _midpoint(keypoints[LEFT_HIP], keypoints[RIGHT_HIP]),
    )


def _person_cues(keypoints: Keypoints) -> list[float]:
    """Metres per pixel from each visible body segment."""
    cues = []
    if _visible(keypoints, LEFT_SHOULDER, RIGHT_SHOULDER):
        shoulders_px = math.dist(keypoints[LEFT_SHOULDER][:2], keypoints[RIGHT_SHOULDER][:2])
        cues.append(config.SHOULDER_WIDTH_M / max(shoulders_px, 1.0))
    torso = torso_points(keypoints)
    if torso:
        cues.append(config.TORSO_LENGTH_M / max(math.dist(*torso), 1.0))
    return cues


def metres_per_pixel(label: str, box: Box, keypoints: Keypoints | None = None) -> float:
    real_h, real_w = config.OBSTACLE_SIZE_M[label]
    x1, y1, x2, y2 = box
    by_height = real_h / max(y2 - y1, 1.0)
    if keypoints is not None:
        cues = _person_cues(keypoints)
        if cues:
            # Box width is left out for people: outstretched arms make it too wide.
            return min(by_height, *cues)
    return min(by_height, real_w / max(x2 - x1, 1.0))


def estimate_distance(label: str, box: Box, keypoints: Keypoints | None, focal_px: float) -> float:
    return focal_px * metres_per_pixel(label, box, keypoints)


def centre_x(box: Box, keypoints: Keypoints | None) -> float:
    """Horizontal centre of the body: shoulder midpoint for people (arms don't shift it), else the box."""
    if keypoints is not None and _visible(keypoints, LEFT_SHOULDER, RIGHT_SHOULDER):
        return _midpoint(keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER])[0]
    return (box[0] + box[2]) / 2


def lateral_offset(centre_px: float, distance_m: float, focal_px: float, frame_width: int) -> float:
    """Metres to the right of the camera axis (negative = left)."""
    return (centre_px - frame_width / 2) * distance_m / focal_px


def calibrate_focal_px(label: str, box: Box, keypoints: Keypoints | None, true_distance_m: float) -> float:
    """Focal length that makes estimate_distance equal the measured distance."""
    return true_distance_m / metres_per_pixel(label, box, keypoints)


def is_plausible_focal(focal_px: float, frame_width: int) -> bool:
    low, high = config.PLAUSIBLE_HFOV_DEG
    return low <= implied_hfov_deg(focal_px, frame_width) <= high


def load_focal_px(path: Path, frame_width: int) -> float | None:
    """The saved calibration, or None when there is none or it is implausible."""
    if not path.exists():
        return None
    focal = float(json.loads(path.read_text())["focal_px"])
    if is_plausible_focal(focal, frame_width):
        return focal
    print(
        f"Ignoring {path}: focal {focal:.0f} px means a {implied_hfov_deg(focal, frame_width):.0f} deg "
        "field of view, which no webcam has. Recalibrate with `c`."
    )
    return None


def save_focal_px(path: Path, focal_px: float) -> None:
    path.write_text(json.dumps({"focal_px": focal_px}))
