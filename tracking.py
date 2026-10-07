"""Constant-velocity Kalman filter per tracked obstacle, on the floor plane (P16, P03).

Coordinates are top-down metres: x to the right of the camera, z straight ahead.
State is [x, z, vx, vz]; the measurement is [x, z] from the detector + distance estimate.
"""

import math
from dataclasses import dataclass

import numpy as np

import config

_H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])


@dataclass(frozen=True)
class Obstacle:
    track_id: int
    label: str
    x: float
    z: float
    vx: float
    vz: float

    def position_at(self, seconds_ahead: float) -> tuple[float, float]:
        return self.x + self.vx * seconds_ahead, self.z + self.vz * seconds_ahead

    def time_to_collision(self, own_speed_mps: float = config.OWN_SPEED_MPS) -> float:
        """Seconds until contact at the current closing speed; inf if not closing (P03)."""
        closing = own_speed_mps - self.vz
        if closing < config.MIN_CLOSING_SPEED_MPS:
            return math.inf
        return max(self.z, 0.0) / closing


class ConstantVelocityKF:
    def __init__(self, x: float, z: float, t: float) -> None:
        self.state = np.array([x, z, 0.0, 0.0])
        r = config.KF_MEASUREMENT_NOISE_M**2
        self.cov = np.diag([r, r, 1.0, 1.0])  # velocity unknown at birth
        self.t = t

    def predict(self, t: float) -> None:
        dt = t - self.t
        if dt <= 0:
            return
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        # White-noise acceleration model.
        q = config.KF_ACCEL_NOISE**2
        q_pos, q_cross, q_vel = dt**4 / 4 * q, dt**3 / 2 * q, dt**2 * q
        noise = np.array(
            [
                [q_pos, 0, q_cross, 0],
                [0, q_pos, 0, q_cross],
                [q_cross, 0, q_vel, 0],
                [0, q_cross, 0, q_vel],
            ]
        )
        self.state = f @ self.state
        self.cov = f @ self.cov @ f.T + noise
        self.t = t

    def update(self, x: float, z: float) -> None:
        r = np.eye(2) * config.KF_MEASUREMENT_NOISE_M**2
        innovation = np.array([x, z]) - _H @ self.state
        s = _H @ self.cov @ _H.T + r
        gain = self.cov @ _H.T @ np.linalg.inv(s)
        self.state = self.state + gain @ innovation
        self.cov = (np.eye(4) - gain @ _H) @ self.cov


class Tracker:
    """One Kalman filter per detector track ID; forgets tracks not seen recently."""

    def __init__(self) -> None:
        self._filters: dict[int, ConstantVelocityKF] = {}
        self._labels: dict[int, str] = {}
        self._last_seen: dict[int, float] = {}

    def update(self, measurements: dict[int, tuple[str, float, float]], t: float) -> list[Obstacle]:
        """measurements maps track_id -> (label, x, z) for this frame."""
        for track_id, (label, x, z) in measurements.items():
            kf = self._filters.get(track_id)
            if kf is None:
                self._filters[track_id] = ConstantVelocityKF(x, z, t)
            else:
                kf.predict(t)
                kf.update(x, z)
            self._labels[track_id] = label
            self._last_seen[track_id] = t

        for track_id in [i for i, seen in self._last_seen.items() if t - seen > config.TRACK_TIMEOUT_S]:
            del self._filters[track_id], self._labels[track_id], self._last_seen[track_id]

        # Only report obstacles seen this frame; coasting tracks are kept for re-association.
        return [self._obstacle(track_id) for track_id in measurements]

    def _obstacle(self, track_id: int) -> Obstacle:
        x, z, vx, vz = self._filters[track_id].state
        return Obstacle(track_id, self._labels[track_id], float(x), float(z), float(vx), float(vz))
