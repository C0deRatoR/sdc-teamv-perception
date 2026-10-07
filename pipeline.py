"""One frame in, one decision out: detector -> distance -> Kalman tracks -> P07/P03/P16/P17 -> arbiter."""

from dataclasses import dataclass

import numpy as np

import config
from detector import Detection, Detector
from distance import (
    calibrate_focal_px,
    centre_x,
    estimate_distance,
    implied_hfov_deg,
    is_plausible_focal,
    lateral_offset,
)
from policy import (
    CollisionAvoidance,
    Decision,
    EmergencyBraking,
    LightState,
    P03Status,
    P07Status,
    P16Status,
    PedestrianZones,
    TrafficLightRule,
    arbitrate,
)
from tracking import Obstacle, Tracker
from traffic_light import classify_light


@dataclass(frozen=True)
class FrameResult:
    detections: list[Detection]
    obstacles: list[Obstacle]
    p07: P07Status
    p03: P03Status
    p16: P16Status
    light: LightState | None
    light_box: tuple[float, float, float, float] | None
    stalled: bool
    decision: Decision


class Pipeline:
    def __init__(self, frame_width: int, focal_px: float) -> None:
        self.frame_width = frame_width
        self.focal_px = focal_px
        self.detector = Detector()
        self.tracker = Tracker()
        self.zones = PedestrianZones()
        self.aeb = EmergencyBraking()
        self.avoidance = CollisionAvoidance()
        self.lights = TrafficLightRule()
        self._last_detection_t: float | None = None

    def step(self, frame: np.ndarray, now: float, run_detector: bool = True) -> FrameResult:
        """run_detector=False simulates a stalled detector to demonstrate the failsafe."""
        detections = self.detector(frame) if run_detector else []
        if run_detector:
            self._last_detection_t = now
        stalled = self._last_detection_t is None or now - self._last_detection_t > config.FAILSAFE_TIMEOUT_S

        measurements: dict[int, tuple[str, float, float]] = {}
        for d in detections:
            if d.label in config.OBSTACLE_SIZE_M and d.track_id is not None:
                z = estimate_distance(d.label, d.box, d.keypoints, self.focal_px)
                x = lateral_offset(centre_x(d.box, d.keypoints), z, self.focal_px, self.frame_width)
                measurements[d.track_id] = (d.label, x, z)
        obstacles = self.tracker.update(measurements, now)

        light_box = self._nearest_light_box(detections)
        seen = classify_light(_crop(frame, light_box))[0] if light_box else None
        light = self.lights.update(seen)

        p07 = self.zones.update(obstacles, now)
        p03 = self.aeb.update(obstacles, now)
        p16 = self.avoidance.update(obstacles)
        decision = arbitrate(stalled, p07, p03, light, p16)
        return FrameResult(detections, obstacles, p07, p03, p16, light, light_box, stalled, decision)

    def calibrate(self, detections: list[Detection]) -> tuple[bool, str]:
        """Sets the focal length from the one person in view, standing at CALIBRATION_DISTANCE_M."""
        people = [d for d in detections if d.label == config.PEDESTRIAN_LABEL]
        if len(people) != 1:
            return False, f"Calibration needs exactly one person in view (saw {len(people)})"
        person = people[0]
        focal = calibrate_focal_px(person.label, person.box, person.keypoints, config.CALIBRATION_DISTANCE_M)
        hfov = implied_hfov_deg(focal, self.frame_width)
        if not is_plausible_focal(focal, self.frame_width):
            return False, (
                f"Calibration rejected: it implies a {hfov:.0f} deg field of view. "
                f"Is the person really {config.CALIBRATION_DISTANCE_M:g} m away, with shoulders and hips visible?"
            )
        self.focal_px = focal
        return True, f"Calibrated: focal length {focal:.0f} px ({hfov:.0f} deg field of view)"

    @staticmethod
    def _nearest_light_box(detections: list[Detection]) -> tuple[float, float, float, float] | None:
        lights = [d.box for d in detections if d.label == config.TRAFFIC_LIGHT_LABEL]
        return max(lights, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), default=None)


def _crop(frame: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = (max(int(v), 0) for v in box)
    return frame[y1:y2, x1:x2]
