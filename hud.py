"""On-screen display: command banner, per-project status, labelled boxes and a top-down map."""

import math

import cv2
import numpy as np

import config
from distance import LEFT_SHOULDER, RIGHT_SHOULDER, torso_points
from pipeline import FrameResult
from policy import AebState, Avoidance, Command, LightState, Zone, obstacle_kind

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, GREY, DARK = (255, 255, 255), (170, 170, 170), (20, 20, 20)
GREEN, AMBER, RED, BLUE = (80, 200, 80), (0, 190, 255), (60, 60, 230), (230, 160, 40)

COMMAND_COLOUR = {
    Command.GO: GREEN,
    Command.SLOW: AMBER,
    Command.STOP: RED,
    Command.STEER_LEFT: BLUE,
    Command.STEER_RIGHT: BLUE,
}
KIND_COLOUR = {"pedestrian": AMBER, "vehicle": BLUE, "static object": GREY}
LIGHT_COLOUR = {LightState.RED: RED, LightState.YELLOW: AMBER, LightState.GREEN: GREEN, LightState.UNKNOWN: GREY}

MAP_SIZE = 260  # px, square top-down map
MAP_RANGE_M = 4.0  # metres shown ahead of the camera
BANNER_H = 64


def draw(
    frame: np.ndarray, result: FrameResult, *, fps: float, calibrated: bool, recording: bool, note: str = ""
) -> np.ndarray:
    out = frame.copy()
    _draw_boxes(out, result)
    _draw_banner(out, result)
    _draw_status(out, result)
    _draw_map(out, result)
    _draw_footer(out, fps, calibrated, recording)
    if note:
        _panel(out, 0, out.shape[0] - 62, out.shape[1], out.shape[0] - 32)
        _text(out, note, (10, out.shape[0] - 41), 0.6, AMBER, 2)
    return out


def _panel(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, alpha: float = 0.6) -> None:
    roi = img[y1:y2, x1:x2]
    roi[:] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, DARK), alpha, 0)


def _text(img, text, org, scale=0.6, colour=WHITE, thickness=1) -> None:
    cv2.putText(img, text, org, FONT, scale, colour, thickness, cv2.LINE_AA)


def _draw_boxes(img: np.ndarray, result: FrameResult) -> None:
    by_id = {o.track_id: o for o in result.obstacles}
    for d in result.detections:
        x1, y1, x2, y2 = map(int, d.box)
        if d.label == config.TRAFFIC_LIGHT_LABEL:
            is_main = result.light_box == d.box
            colour = LIGHT_COLOUR.get(result.light, GREY) if is_main else GREY
            label = f"traffic light: {result.light or '...'}" if is_main else "traffic light"
        else:
            colour = KIND_COLOUR[obstacle_kind(d.label)]
            obstacle = by_id.get(d.track_id) if d.track_id is not None else None
            label = d.label
            if obstacle:
                label += f" #{obstacle.track_id}  {obstacle.z:.1f} m"
                ttc = obstacle.time_to_collision()
                if math.isfinite(ttc):
                    label += f"  TTC {ttc:.1f} s"
        if d.track_id is not None and d.track_id == result.p16.threat_id:
            colour = RED
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        if d.keypoints is not None:
            _draw_body_cues(img, d.keypoints, colour)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.55, 1)
        ty = max(y1, BANNER_H + th + 8)  # keep labels below the banner
        cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty), colour, -1)
        _text(img, label, (x1 + 4, ty - 5), 0.55, DARK)


def _draw_body_cues(img: np.ndarray, keypoints, colour) -> None:
    """Shoulder and torso segments: the body measurements the distance comes from."""
    ls, rs = keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER]
    if min(ls[2], rs[2]) >= config.KEYPOINT_MIN_CONFIDENCE:
        cv2.line(img, (int(ls[0]), int(ls[1])), (int(rs[0]), int(rs[1])), colour, 3)
    torso = torso_points(keypoints)
    if torso:
        (sx, sy), (hx, hy) = torso
        cv2.line(img, (int(sx), int(sy)), (int(hx), int(hy)), colour, 3)
        cv2.circle(img, (int(hx), int(hy)), 5, colour, -1)


def _draw_banner(img: np.ndarray, result: FrameResult) -> None:
    colour = COMMAND_COLOUR[result.decision.command]
    cv2.rectangle(img, (0, 0), (img.shape[1], BANNER_H), colour, -1)
    _text(img, result.decision.command.value, (18, 46), 1.4, DARK, 3)
    _text(img, result.decision.reason, (300, 41), 0.75, DARK, 2)


def _draw_status(img: np.ndarray, result: FrameResult) -> None:
    p07, p03, p16, light = result.p07, result.p03, result.p16, result.light
    zone_colour = {Zone.CLEAR: GREEN, Zone.FAR: GREEN, Zone.CAUTION: AMBER, Zone.DANGER: RED}[p07.zone]
    p07_text = p07.zone.value + (f"  {p07.distance_m:.1f} m" if p07.distance_m is not None else "")
    if p07.stopped:
        p07_text += "  (STOP latched)"
    aeb_colour = {AebState.NORMAL: GREEN, AebState.WARN: AMBER, AebState.BRAKE: RED}[p03.state]
    p03_text = p03.state.value + (f"  TTC {p03.ttc_s:.1f} s" if math.isfinite(p03.ttc_s) else "")
    if p03.kind:
        p03_text += f"  [{p03.kind}]"
    p16_colour = {Avoidance.CLEAR: GREEN, Avoidance.BRAKE: RED}.get(p16.action, BLUE)
    rows = [
        ("P07 Pedestrian", p07_text, RED if p07.stopped else zone_colour),
        ("P03 AEB", p03_text, aeb_colour),
        ("P16 Avoidance", p16.action.value, p16_colour),
        ("P17 Traffic light", light.value if light else "none in view", LIGHT_COLOUR.get(light, GREEN)),
    ]
    if result.stalled:
        rows.append(("Failsafe", "DETECTOR STALLED", RED))

    top, row_h = BANNER_H + 12, 30
    _panel(img, 10, top, 460, top + 12 + row_h * len(rows))
    for i, (name, value, colour) in enumerate(rows):
        y = top + 28 + i * row_h
        cv2.circle(img, (26, y - 6), 7, colour, -1)
        _text(img, name, (42, y), 0.6, GREY)
        _text(img, value, (215, y), 0.6, WHITE, 2)


def _draw_map(img: np.ndarray, result: FrameResult) -> None:
    """Top-down view: camera at the bottom centre, path and side lanes, zone lines, 0.5 s predictions."""
    h, w = img.shape[:2]
    x0, y0 = w - MAP_SIZE - 10, h - MAP_SIZE - 40
    _panel(img, x0, y0, x0 + MAP_SIZE, y0 + MAP_SIZE, 0.75)
    scale = MAP_SIZE / MAP_RANGE_M

    def to_px(x_m: float, z_m: float) -> tuple[int, int]:
        return int(x0 + MAP_SIZE / 2 + x_m * scale), int(y0 + MAP_SIZE - z_m * scale)

    hw, lane = config.PATH_HALF_WIDTH_M, config.SIDE_LANE_WIDTH_M
    for side in (-1, 1):
        a, b = to_px(side * hw, 0), to_px(side * (hw + lane), config.CONFLICT_RANGE_M)
        cv2.rectangle(img, a, b, (70, 70, 70), 1)
    cv2.rectangle(img, to_px(-hw, 0), to_px(hw, MAP_RANGE_M), (110, 110, 110), -1)
    for dist, colour in ((config.DANGER_DISTANCE_M, RED), (config.CAUTION_DISTANCE_M, AMBER)):
        cv2.line(img, to_px(-MAP_RANGE_M / 2, dist), to_px(MAP_RANGE_M / 2, dist), colour, 1)
        _text(img, f"{dist:g} m", (x0 + 4, to_px(0, dist)[1] - 4), 0.4, colour)

    for o in result.obstacles:
        colour = RED if o.track_id == result.p16.threat_id else KIND_COLOUR[obstacle_kind(o.label)]
        now_px = to_px(o.x, o.z)
        future_px = to_px(*o.position_at(config.PREDICTION_HORIZON_S))
        cv2.arrowedLine(img, now_px, future_px, colour, 2, tipLength=0.3)
        cv2.circle(img, now_px, 6, colour, -1)

    cam = to_px(0, 0)
    cv2.drawMarker(img, (cam[0], cam[1] - 6), WHITE, cv2.MARKER_TRIANGLE_UP, 14, 2)
    _text(img, "top-down, arrows = 0.5 s ahead", (x0 + 6, y0 + 16), 0.42, GREY)


def _draw_footer(img: np.ndarray, fps: float, calibrated: bool, recording: bool) -> None:
    h = img.shape[0]
    _panel(img, 0, h - 30, img.shape[1], h)
    calib = "calibrated" if calibrated else f"not calibrated: stand {config.CALIBRATION_DISTANCE_M:g} m away, press c"
    _text(img, f"{fps:4.1f} FPS  |  {calib}  |  c calibrate  r record  f stall  l capture lights  q quit", (10, h - 10), 0.5, GREY)
    if recording:
        cv2.circle(img, (img.shape[1] - 70, h - 15), 6, RED, -1)
        _text(img, "REC", (img.shape[1] - 58, h - 9), 0.5, RED, 2)
