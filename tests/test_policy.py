import math

import config
from policy import (
    AebState,
    Avoidance,
    CollisionAvoidance,
    Command,
    Debouncer,
    EmergencyBraking,
    LightState,
    P03Status,
    P07Status,
    P16Status,
    PedestrianZones,
    TrafficLightRule,
    Zone,
    arbitrate,
)
from tracking import Obstacle


def person(z, x=0.0, vx=0.0, vz=0.0, track_id=1):
    return Obstacle(track_id, "person", x, z, vx, vz)


def test_debouncer_needs_consecutive_frames():
    d = Debouncer(3, "a")
    assert [d.update(v) for v in ["b", "b", "a", "b", "b", "b"]] == ["a", "a", "a", "a", "a", "b"]


def test_p07_zones_follow_distance():
    zones = PedestrianZones()
    for _ in range(3):
        status = zones.update([person(1.5)], now=0.0)
    assert status.zone is Zone.CAUTION and not status.stopped


def test_p07_ignores_pedestrian_outside_path():
    zones = PedestrianZones()
    for _ in range(3):
        status = zones.update([person(0.5, x=1.5)], now=0.0)
    assert status.zone is Zone.CLEAR


def test_p07_danger_latches_until_clear_for_resume_time():
    zones = PedestrianZones()
    t = 0.0
    for _ in range(3):
        status = zones.update([person(0.6)], t)
    assert status.stopped
    # Pedestrian leaves: still stopped until the path has been clear for RESUME_CLEAR_S.
    for _ in range(3):
        t += 0.1
        status = zones.update([], t)
    assert status.stopped
    status = zones.update([], t + config.RESUME_CLEAR_S + 0.01)
    assert not status.stopped and status.zone is Zone.CLEAR


def test_p03_escalates_immediately_and_calms_after_hysteresis():
    aeb = EmergencyBraking()
    approaching = person(1.5, vz=-1.0)  # TTC 1.5 s
    assert aeb.update([approaching], 0.0).state is AebState.WARN
    assert aeb.update([], 0.1).state is AebState.WARN  # calmer reading not held long enough
    assert aeb.update([], 0.1 + config.AEB_HYSTERESIS_S).state is AebState.NORMAL


def test_p03_brake_holds_for_resume_time_and_reports_kind():
    aeb = EmergencyBraking()
    status = aeb.update([Obstacle(1, "car", 0.0, 0.5, 0.0, -1.0)], 0.0)  # TTC 0.5 s
    assert status.state is AebState.BRAKE and status.kind == "vehicle"
    assert aeb.update([], 0.1).state is AebState.BRAKE
    assert aeb.update([], 0.1 + config.AEB_HYSTERESIS_S).state is AebState.BRAKE
    assert aeb.update([], 0.1 + config.RESUME_CLEAR_S).state is AebState.NORMAL


def test_p03_static_obstacle_has_no_ttc():
    status = EmergencyBraking().update([person(0.5)], 0.0)
    assert status.state is AebState.NORMAL and math.isinf(status.ttc_s)


def test_p16_steers_away_from_obstacle_side():
    avoid = CollisionAvoidance()
    assert avoid.update([person(1.0, x=0.1)]).action is Avoidance.STEER_LEFT
    assert CollisionAvoidance().update([person(1.0, x=-0.1)]).action is Avoidance.STEER_RIGHT


def test_p16_brakes_when_both_lanes_blocked():
    obstacles = [person(1.0), person(1.0, x=-0.7, track_id=2), person(1.0, x=0.7, track_id=3)]
    assert CollisionAvoidance().update(obstacles).action is Avoidance.BRAKE


def test_p16_predicts_crossing_obstacle():
    # Starts outside the path on the right, walking left into it.
    crossing = person(1.0, x=1.2, vx=-1.0)
    status = CollisionAvoidance().update([crossing])
    assert status.action is Avoidance.STEER_LEFT and status.threat_id == 1


def test_p16_clear_when_obstacle_passes_by():
    assert CollisionAvoidance().update([person(1.0, x=1.2, vx=0.5)]).action is Avoidance.CLEAR


def test_p17_light_is_debounced():
    rule = TrafficLightRule()
    assert [rule.update(LightState.RED) for _ in range(3)] == [None, None, LightState.RED]


CLEAR = (
    P07Status(Zone.CLEAR, False, None),
    P03Status(AebState.NORMAL, math.inf, None),
    None,
    P16Status(Avoidance.CLEAR, None),
)


def decide(stalled=False, p07=CLEAR[0], p03=CLEAR[1], light=CLEAR[2], p16=CLEAR[3]):
    return arbitrate(stalled, p07, p03, light, p16).command


def test_arbiter_priority_order():
    assert decide() is Command.GO
    assert decide(p07=P07Status(Zone.CAUTION, False, 1.5)) is Command.SLOW
    assert decide(p16=P16Status(Avoidance.STEER_LEFT, 1), p07=P07Status(Zone.CAUTION, False, 1.5)) is Command.STEER_LEFT
    assert decide(light=LightState.RED, p16=P16Status(Avoidance.STEER_LEFT, 1)) is Command.STOP
    assert decide(light=LightState.UNKNOWN) is Command.STOP
    assert decide(light=LightState.GREEN) is Command.GO
    assert decide(stalled=True, light=LightState.GREEN) is Command.STOP


def test_arbiter_reason_names_the_project():
    decision = arbitrate(False, P07Status(Zone.DANGER, True, 0.6), *CLEAR[1:])
    assert decision.reason.startswith("P07")
