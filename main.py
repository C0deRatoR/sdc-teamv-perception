"""Live demo: webcam (or a video file) in, annotated decision window out.

    uv run python main.py                      # laptop webcam
    uv run python main.py --source clip.mp4    # recorded video (backup demo)
    uv run python main.py --record demo.mp4    # record from the start

Keys: c calibrate, r record, f simulate stall, l capture light crops (cycles red/yellow/green/off), q quit.
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

import config
import hud
from distance import default_focal_px, load_focal_px, save_focal_px
from pipeline import Pipeline, crop

WINDOW = "Team V perception"
CAPTURE_CYCLE = (None, "red", "yellow", "green")


def open_source(source: str) -> tuple[cv2.VideoCapture, bool]:
    is_camera = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_camera else source)
    if is_camera:
        # MJPG lets most USB webcams deliver 720p at 30 FPS instead of ~10.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_SIZE[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_SIZE[1])
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source {source!r}")
    return cap, is_camera


def new_writer(path: Path, frame_size: tuple[int, int], fps: float) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Recording to {path}")
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(config.CAMERA_SOURCE), help="camera index or video file")
    parser.add_argument("--record", type=Path, help="write the annotated video to this file")
    args = parser.parse_args()

    cap, is_camera = open_source(args.source)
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

    start = time.monotonic()
    last_tick, fps = start, 0.0
    simulate_stall = False
    last_decision = None
    capture_colour: str | None = None
    capture_session, captured, frame_index = "", 0, 0
    while ok:
        now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if not is_camera else time.monotonic() - start
        result = pipeline.step(frame, now, run_detector=not simulate_stall)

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
        if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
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

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
