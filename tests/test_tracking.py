import math
import random

from tracking import ConstantVelocityKF, Obstacle, Tracker


def test_kf_learns_constant_velocity_from_noisy_measurements():
    rng = random.Random(0)
    kf = ConstantVelocityKF(0.0, 3.0, t=0.0)
    for i in range(1, 61):  # 2 s at 30 FPS, walking toward the camera at 1 m/s
        t = i / 30
        kf.predict(t)
        kf.update(0.5 * t + rng.gauss(0, 0.05), 3.0 - t + rng.gauss(0, 0.05))
    x, z, vx, vz = kf.state
    assert abs(vx - 0.5) < 0.15 and abs(vz + 1.0) < 0.15
    # 0.5 s prediction lands near the true future position (spec: <= 10 cm error).
    assert math.dist((x + 0.5 * vx, z + 0.5 * vz), (0.5 * 2.5, 3.0 - 2.5)) < 0.1


def test_time_to_collision():
    assert Obstacle(1, "person", 0, 2.0, 0, -1.0).time_to_collision() == 2.0
    assert math.isinf(Obstacle(1, "person", 0, 2.0, 0, 0.0).time_to_collision())
    assert math.isinf(Obstacle(1, "person", 0, 2.0, 0, 0.5).time_to_collision())  # moving away


def test_tracker_reports_current_tracks_and_forgets_old_ones():
    tracker = Tracker()
    assert [o.track_id for o in tracker.update({1: ("person", 0, 2), 2: ("car", 1, 3)}, 0.0)] == [1, 2]
    assert [o.track_id for o in tracker.update({1: ("person", 0, 1.9)}, 0.1)] == [1]
    tracker.update({1: ("person", 0, 1.8)}, 5.0)
    assert 2 not in tracker._filters
