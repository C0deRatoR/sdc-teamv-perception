"""Decision logic for P07, P03, P16 and P17, plus the arbiter that merges them into one command.

Pure Python on top of tracked obstacles, so every rule is unit-testable without a camera.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import config
from tracking import Obstacle


class Debouncer[T]:
    """Accepts a new value only after it is seen on `frames` consecutive updates."""

    def __init__(self, frames: int, initial: T) -> None:
        self.frames = frames
        self.value = initial
        self._candidate = initial
        self._count = 0

    def update(self, raw: T) -> T:
        if raw == self.value:
            self._candidate, self._count = raw, 0
            return self.value
        if raw == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = raw, 1
        if self._count >= self.frames:
            self.value, self._count = raw, 0
        return self.value


def in_path(o: Obstacle) -> bool:
    return abs(o.x) < config.PATH_HALF_WIDTH_M and o.z > 0


# ---------------- P07: pedestrian zones ----------------


class Zone(StrEnum):
    CLEAR = "CLEAR"
    FAR = "FAR"
    CAUTION = "CAUTION"
    DANGER = "DANGER"


def zone_for(distance_m: float | None) -> Zone:
    if distance_m is None:
        return Zone.CLEAR
    if distance_m < config.DANGER_DISTANCE_M:
        return Zone.DANGER
    if distance_m < config.CAUTION_DISTANCE_M:
        return Zone.CAUTION
    return Zone.FAR


@dataclass(frozen=True)
class P07Status:
    zone: Zone
    stopped: bool  # latched emergency stop
    distance_m: float | None


class PedestrianZones:
    """Nearest pedestrian in the path sets the zone; DANGER latches a stop until clear for 2 s."""

    def __init__(self) -> None:
        self._debounce = Debouncer(config.ZONE_DEBOUNCE_FRAMES, Zone.CLEAR)
        self._stopped = False
        self._clear_since: float | None = None

    def update(self, obstacles: list[Obstacle], now: float) -> P07Status:
        nearest = min((o.z for o in obstacles if o.label == config.PEDESTRIAN_LABEL and in_path(o)), default=None)
        zone = self._debounce.update(zone_for(nearest))
        if zone is Zone.DANGER:
            self._stopped, self._clear_since = True, None
        elif self._stopped:
            if self._clear_since is None:
                self._clear_since = now
            elif now - self._clear_since >= config.RESUME_CLEAR_S:
                self._stopped, self._clear_since = False, None
        return P07Status(zone, self._stopped, nearest)


# ---------------- P03: automatic emergency braking ----------------


class AebState(StrEnum):
    NORMAL = "NORMAL"
    WARN = "WARN"
    BRAKE = "BRAKE"


_SEVERITY = {AebState.NORMAL: 0, AebState.WARN: 1, AebState.BRAKE: 2}


def obstacle_kind(label: str) -> str:
    if label == config.PEDESTRIAN_LABEL:
        return "pedestrian"
    if label in config.VEHICLE_LABELS:
        return "vehicle"
    return "static object"


@dataclass(frozen=True)
class P03Status:
    state: AebState
    ttc_s: float
    kind: str | None  # class of the most urgent obstacle in the path


class EmergencyBraking:
    """Graded NORMAL -> WARN -> BRAKE on time-to-collision.

    Escalates at once; calms down only after the calmer reading holds for the hysteresis time,
    or 2 s when leaving BRAKE (spec: resume only after the path is clear for 2 s).
    """

    def __init__(self) -> None:
        self.state = AebState.NORMAL
        self._calmer_since: float | None = None

    def update(self, obstacles: list[Obstacle], now: float) -> P03Status:
        target = min((o for o in obstacles if in_path(o)), key=lambda o: (o.time_to_collision(), o.z), default=None)
        ttc = target.time_to_collision() if target else math.inf
        if ttc < config.TTC_BRAKE_S:
            raw = AebState.BRAKE
        elif ttc < config.TTC_WARN_S:
            raw = AebState.WARN
        else:
            raw = AebState.NORMAL

        if _SEVERITY[raw] >= _SEVERITY[self.state]:
            self.state, self._calmer_since = raw, None
        else:
            if self._calmer_since is None:
                self._calmer_since = now
            hold = config.RESUME_CLEAR_S if self.state is AebState.BRAKE else config.AEB_HYSTERESIS_S
            if now - self._calmer_since >= hold:
                self.state, self._calmer_since = raw, None
        return P03Status(self.state, ttc, obstacle_kind(target.label) if target else None)


# ---------------- P16: collision avoidance (steer or brake) ----------------


class Avoidance(StrEnum):
    CLEAR = "CLEAR"
    STEER_LEFT = "STEER LEFT"
    STEER_RIGHT = "STEER RIGHT"
    BRAKE = "BRAKE"


@dataclass(frozen=True)
class P16Status:
    action: Avoidance
    threat_id: int | None


def conflict_time(o: Obstacle) -> float | None:
    """First time within the horizon at which the predicted position is in our path, or None."""
    steps = round(config.CONFLICT_HORIZON_S / config.CONFLICT_STEP_S)
    for i in range(steps + 1):
        t = i * config.CONFLICT_STEP_S
        x, z = o.position_at(t)
        if abs(x) < config.PATH_HALF_WIDTH_M and 0 < z < config.CONFLICT_RANGE_M:
            return t
    return None


def side_is_free(obstacles: list[Obstacle], side: int) -> bool:
    """side -1 = left lane, +1 = right lane. Checks positions now and at the end of the horizon."""
    inner, outer = config.PATH_HALF_WIDTH_M, config.PATH_HALF_WIDTH_M + config.SIDE_LANE_WIDTH_M
    for o in obstacles:
        for t in (0.0, config.CONFLICT_HORIZON_S):
            x, z = o.position_at(t)
            if 0 < z < config.CONFLICT_RANGE_M and inner <= side * x < outer:
                return False
    return True


class CollisionAvoidance:
    """Predict-then-act: on a predicted conflict, steer into a free side lane, else brake."""

    def __init__(self) -> None:
        self.action = Avoidance.CLEAR

    def update(self, obstacles: list[Obstacle]) -> P16Status:
        threats = [(t, o) for o in obstacles if (t := conflict_time(o)) is not None]
        if not threats:
            self.action = Avoidance.CLEAR
            return P16Status(self.action, None)

        _, threat = min(threats, key=lambda pair: pair[0])
        free = {Avoidance.STEER_LEFT: side_is_free(obstacles, -1), Avoidance.STEER_RIGHT: side_is_free(obstacles, +1)}
        # Keep an ongoing steer while its lane stays free, so the decision does not flip-flop.
        if self.action in free and free[self.action]:
            return P16Status(self.action, threat.track_id)
        # Otherwise steer away from the side the threat is on.
        preferred = (
            [Avoidance.STEER_LEFT, Avoidance.STEER_RIGHT]
            if threat.x >= 0
            else [Avoidance.STEER_RIGHT, Avoidance.STEER_LEFT]
        )
        self.action = next((a for a in preferred if free[a]), Avoidance.BRAKE)
        return P16Status(self.action, threat.track_id)


# ---------------- P17: traffic lights ----------------


class LightState(StrEnum):
    RED = "RED"
    YELLOW = "YELLOW"
    GREEN = "GREEN"
    UNKNOWN = "UNKNOWN"


class TrafficLightRule:
    """Debounces the classified light. None means no light in view."""

    def __init__(self) -> None:
        self._debounce: Debouncer[LightState | None] = Debouncer(config.LIGHT_DEBOUNCE_FRAMES, None)

    def update(self, seen: LightState | None) -> LightState | None:
        return self._debounce.update(seen)


# ---------------- Arbiter ----------------


class Command(StrEnum):
    GO = "GO"
    SLOW = "SLOW"
    STOP = "STOP"
    STEER_LEFT = "STEER LEFT"
    STEER_RIGHT = "STEER RIGHT"


@dataclass(frozen=True)
class Decision:
    command: Command
    reason: str


def arbitrate(
    stalled: bool, p07: P07Status, p03: P03Status, light: LightState | None, p16: P16Status
) -> Decision:
    """Highest priority wins: failsafe > emergency stop > red light > avoidance > slow > go."""
    if stalled:
        return Decision(Command.STOP, "Failsafe: no fresh detections")
    if p07.stopped:
        return Decision(Command.STOP, "P07: pedestrian in DANGER zone")
    if p03.state is AebState.BRAKE:
        return Decision(Command.STOP, f"P03: AEB brake, TTC {p03.ttc_s:.1f} s ({p03.kind})")
    if light in (LightState.RED, LightState.YELLOW, LightState.UNKNOWN):
        return Decision(Command.STOP, f"P17: {light} light")
    if p16.action is Avoidance.STEER_LEFT:
        return Decision(Command.STEER_LEFT, "P16: obstacle ahead, left lane free")
    if p16.action is Avoidance.STEER_RIGHT:
        return Decision(Command.STEER_RIGHT, "P16: obstacle ahead, right lane free")
    if p16.action is Avoidance.BRAKE:
        return Decision(Command.STOP, "P16: obstacle ahead, no free lane")
    slow = round(config.CAUTION_SPEED_FRACTION * 100)
    if p03.state is AebState.WARN:
        return Decision(Command.SLOW, f"P03: AEB warning, TTC {p03.ttc_s:.1f} s, {slow}% speed")
    if p07.zone is Zone.CAUTION:
        return Decision(Command.SLOW, f"P07: pedestrian within {config.CAUTION_DISTANCE_M:g} m, {slow}% speed")
    return Decision(Command.GO, "Path clear")
