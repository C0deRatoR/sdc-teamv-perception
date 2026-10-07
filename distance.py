"""Monocular distance from bounding-box size (P07), and the one-key focal-length calibration.

Pinhole camera: distance = focal_px * real_size_m / size_px. Height and width each give an estimate;
we take the closer (more cautious) one, which also covers a person too close to fit in the frame.
"""

import json
import math
from pathlib import Path

import config

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def default_focal_px(frame_width: int) -> float:
    return (frame_width / 2) / math.tan(math.radians(config.ASSUMED_HFOV_DEG / 2))


def estimate_distance(box: Box, label: str, focal_px: float) -> float:
    real_h, real_w = config.OBSTACLE_SIZE_M[label]
    x1, y1, x2, y2 = box
    return min(focal_px * real_h / max(y2 - y1, 1.0), focal_px * real_w / max(x2 - x1, 1.0))


def lateral_offset(box: Box, distance_m: float, focal_px: float, frame_width: int) -> float:
    """Metres to the right of the camera axis (negative = left)."""
    centre_x = (box[0] + box[2]) / 2
    return (centre_x - frame_width / 2) * distance_m / focal_px


def calibrate_focal_px(box: Box, label: str, true_distance_m: float) -> float:
    """Focal length that makes estimate_distance(box) equal the measured distance."""
    real_h, real_w = config.OBSTACLE_SIZE_M[label]
    x1, y1, x2, y2 = box
    return true_distance_m * max((y2 - y1) / real_h, (x2 - x1) / real_w)


def load_focal_px(path: Path, frame_width: int) -> float:
    if path.exists():
        return float(json.loads(path.read_text())["focal_px"])
    return default_focal_px(frame_width)


def save_focal_px(path: Path, focal_px: float) -> None:
    path.write_text(json.dumps({"focal_px": focal_px}))
