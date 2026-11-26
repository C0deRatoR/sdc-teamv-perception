"""Live demo: webcam (or a video file) in, annotated decision window out.

    uv run python main.py                      # laptop webcam
    uv run python main.py --source clip.mp4    # recorded video (backup demo)
    uv run python main.py --record demo.mp4    # record from the start
    uv run python main.py --source http://PHONE_IP:8080/video --car /dev/rfcomm0   # drive the car

Keys: c calibrate, r record, f simulate stall, l capture light crops (cycles red/yellow/green/off), q quit.
"""

import argparse
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

import config
import hud
from car_link import CarLink
from distance import default_focal_px, load_focal_px, save_focal_px
from pipeline import Pipeline, crop

WINDOW = "Team V perception"
CAPTURE_CYCLE = (None, "red", "yellow", "green")


class LatestFrame:
    """Reads a network stream on its own thread and keeps only the newest frame.

    OpenCV queues stream frames, so when the detector is slower than the phone the car would react
    to video that falls further and further behind. Dropping old frames keeps it real-time.
    """

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._ok, self._frame = cap.read()
        self._running = True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while self._running:
            ok, frame = self._cap.read()
            with self._lock:
                self._ok, self._frame = ok, frame
            if not ok:
                return

    def read(self) -> tuple[bool, cv2.typing.MatLike]:
        with self._lock:
            return self._ok, self._frame

    def get(self, prop: int) -> float:
        return self._cap.get(prop)

    def release(self) -> None:
        self._running = False
        self._cap.release()


def open_source(source: str) -> tuple[cv2.VideoCapture | LatestFrame, bool]:
    """Returns the capture and whether it is live (timed by the wall clock, not the file's timestamps)."""
    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if is_camera:
        # MJPG lets most USB webcams deliver 720p at 30 FPS instead of ~10.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_SIZE[1])
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {source!r}")
    if "://" in source:  # phone / network stream
        return LatestFrame(cap), True
    return cap, is_camera


def new_writer(path: Path, frame_size: tuple[int, int], fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Recording to {path}")
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(config.CAMERA_SOURCE), help="camera index, video file or stream URL")
    parser.add_argument("--car", help="serial port of the car's HC-05 (e.g. /dev/rfcomm0, COM5) to drive it")
    parser.add_argument("--record", type=Path, help="write the annotated video to this file")
    args = parser.parse_args()

    cap, is_live = open_source(args.source)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"No frames from video source {args.source!r}")
    height, width = frame.shape[:2]
    calibration = Path(config.CALIBRATION_FILE)
    saved_focal = load_focal_px(calibration, width)
    calibrated = saved_focal is not None
    pipeline = Pipeline(width, saved_focal or default_focal_px(width))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = new_writer(args.record, (width, height), video_fps) if args.record else None
    car = CarLink(args.car) if args.car else None

    start = time.monotonic()
    last_tick, fps = start, 0.0
    simulate_stall = False
    last_decision = None
    capture_colour: str | None = None
    capture_session, captured, frame_index = "", 0, 0
    while ok:
        now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if not is_live else time.monotonic() - start
        result = pipeline.step(frame, now, run_detector=not simulate_stall)
        if car:
            car.send(result.decision.command)  # every frame: the car's 500 ms failsafe needs a steady stream

        # Log when the command or the deciding project changes, not every new TTC value.
        decision_key = (result.decision.command, result.decision.reason.split(":")[0])
        if decision_key != last_decision:
            print(f"[{now:7.2f} s] {result.decision.command.value:<11} {result.decision.reason}")
            last_decision = decision_key

        if capture_colour and result.light_box and frame_index % config.CAPTURE_EVERY_N_FRAMES == 0:
            path = Path(config.CAPTURE_DIR) / capture_colour / f"{capture_session}_{captured:05d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), crop(frame, result.light_box))
            captured += 1
        frame_index += 1

        tick = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(tick - last_tick, 1e-6) if fps else 1 / max(tick - last_tick, 1e-6)
        last_tick = tick

        note = f"CAPTURING {capture_colour.upper()} light crops: {captured} saved (l = next colour)" if capture_colour else ""
        annotated = hud.draw(
            frame, result, fps=fps, calibrated=calibrated, recording=writer is not None, note=note
        )
        if writer:
            writer.write(annotated)
        cv2.imshow(WINDOW, annotated)

        key = cv2.waitKey(1) & 0xFF
        try:
            closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:  # the Qt backend raises instead of returning 0 once the window is closed
            closed = True
        if key == ord("q") or closed:
            break
        if key == ord("c"):
            ok_calibration, message = pipeline.calibrate(result.detections)
            if ok_calibration:
                save_focal_px(calibration, pipeline.focal_px)
                calibrated = True
            print(message)
        elif key == ord("r"):
            if writer:
                writer.release()
                writer = None
                print("Recording stopped")
            else:
                stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                writer = new_writer(Path("recordings") / f"demo-{stamp}.mp4", (width, height), video_fps)
        elif key == ord("l"):
            capture_colour = CAPTURE_CYCLE[(CAPTURE_CYCLE.index(capture_colour) + 1) % len(CAPTURE_CYCLE)]
            capture_session, captured = datetime.now().strftime("%Y%m%d-%H%M%S"), 0
            print(f"Capturing {capture_colour} light crops" if capture_colour else "Capture off")
        elif key == ord("f"):
            simulate_stall = not simulate_stall
            print(f"Simulated detector stall {'ON' if simulate_stall else 'OFF'}")

        ok, frame = cap.read()

    if car:
        car.close()
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
