# Team V perception (P07 + P03 + P16 + P17)

Perception and decision software for Team V's Self-Driving Cars project:

- **P07** Pedestrian Detection Vehicle (main project)
- **P03** Automatic Emergency Braking
- **P16** AI-based Collision Avoidance
- **P17** Traffic Light Detection

Right now it runs on a laptop webcam, so the AI side can be shown before the car is built. The same
pipeline later runs on the car's Raspberry Pi 4.

## Run it

```bash
uv sync                                   # first time only
uv run python main.py                     # laptop webcam
uv run python main.py --source clip.mp4   # a recorded video instead of the webcam
uv run python main.py --record demo.mp4   # record the annotated window from the start
uv run pytest                             # logic tests
```

The YOLOv8n weights (`yolov8n.pt`, 6 MB) download automatically on the first run.

| Key | Action |
|---|---|
| `c` | Calibrate distance: exactly one person in view, standing 2.0 m from the camera with shoulders and hips visible (saved to `calibration.json`) |
| `r` | Start / stop recording to `recordings/` |
| `f` | Simulate a stalled detector (shows the failsafe stop) |
| `q` | Quit |

Calibration is optional: without it the app assumes a typical 70° webcam. Calibrating tunes it to
your camera and to the person demoing. A calibration that implies an impossible field of view
(for example, the person wasn't really at 2 m) is rejected with a message instead of being saved.

## How it works

```
camera ─▶ YOLOv8n(-pose) + ByteTrack ─▶ distance from body/box size ─▶ Kalman filter per object ─▶ P07 / P03 / P16 / P17 ─▶ arbiter ─▶ GO / SLOW / STOP / STEER
                │                                                                          ▲
                └─ traffic light box ─▶ colour classifier ─────────────────────────────────┘
```

| File | Job | Project |
|---|---|---|
| `detector.py` | YOLOv8n-pose finds people plus 17 body keypoints. YOLOv8n (COCO) finds vehicles, a few obstacle classes and traffic lights. ByteTrack gives each object a stable ID | all |
| `distance.py` | `distance = focal_px × real size ÷ size in pixels`. People: torso length (0.50 m), shoulder width (0.37 m) and box height (1.7 m), keeping the nearest. Every cue only shrinks when the body is cut off, hidden or turned, so the nearest is the most trustworthy. Lateral offset from the shoulder midpoint | P07 |
| `tracking.py` | Constant-velocity Kalman filter per object on the floor plane (x right, z ahead): smooth position, velocity, 0.5 s prediction, time-to-collision | P16, P03 |
| `traffic_light.py` | Counts bright, saturated pixels per hue band inside the light's box → RED / YELLOW / GREEN / UNKNOWN | P17 |
| `policy.py` | Each project's rule as a small state machine, plus the arbiter (below) | all |
| `pipeline.py` | Wires one frame through all of the above | |
| `hud.py`, `main.py` | On-screen display and the demo loop | |
| `config.py` | Every threshold, marked where it comes from the course spec | |

### The rules (values from the course specs)

- **P07:** nearest pedestrian *in the path* sets the zone: FAR, CAUTION < 2 m (40 % speed),
  DANGER < 1 m (latched STOP). Zone changes need 3 agreeing frames. Moving again needs 2 s with the
  path clear.
- **P03:** TTC = distance ÷ closing speed. WARN < 2 s, BRAKE < 0.8 s. Escalates instantly, calms
  after 0.3 s (2 s to leave BRAKE). Also reports whether the obstacle is a pedestrian, vehicle or
  static object.
- **P16:** if any object's predicted path enters our lane within 1.5 m in the next 1.2 s, that is
  a conflict. Steer into the free side lane (away from the obstacle), or brake if both are taken.
  An ongoing steer is kept while its lane stays free, so it doesn't flip-flop.
- **P17:** 3-frame debounce. RED, YELLOW and UNKNOWN all mean stop (spec fail-safe), GREEN means go.
  The yellow committal-distance rule needs the stop line and wheel speed from the car.
- **Arbiter priority:** failsafe (no detections for 300 ms) > P07 DANGER / P03 BRAKE > red light >
  P16 steer or brake > slow > go. The banner always says which project made the decision.

## Demo script for the professor

Open the webcam shutter, light the room well, put the laptop at waist height facing a clear 4–5 m
strip. Calibrate (`c`) with one person at a measured 2 m. The top-down map (bottom right) shows the lane, the 1 m and 2 m lines,
and each object's 0.5 s predicted motion.

1. **P07, walk straight in slowly** from ~4 m: GO → SLOW at 2 m → P16 STEER (nothing beside you)
   → STOP at 1 m, "STOP latched". Step out of view: it waits 2 s before GO.
2. **P03, walk in quickly:** TTC appears on the box, P03 goes WARN → BRAKE before you reach 1 m.
3. **P16, two people:** one stands in the lane ~1.3 m away; it steers away from their side. A second
   person stands in that side lane: now BRAKE (no free lane). Then walk across the lane at ~1.2 m
   and watch the arrow: it reacts before you are in the lane.
4. **P17:** hold up a phone showing a full-screen photo of a traffic light. Red → STOP, yellow →
   STOP, green → GO. With a person in the lane plus a red light, the banner shows which rule won.
5. **Failsafe:** press `f`. STOP, "no fresh detections". Press `f` again to resume.

Record a backup the day before (`r`, or `--record`). If the live demo misbehaves, play it with
`--source recordings/<file>.mp4`.

## Known limits (worth saying out loud in the viva)

- Distance comes from one camera and average adult body sizes (torso 0.50 m, shoulders 0.37 m).
  People's real sizes vary by roughly 10 %, so expect errors of that order even after calibration.
  Children and toy cars read too far. On the car the ultrasonic sensor
  confirms anything inside 1 m.
- The laptop doesn't move, so TTC uses only the object's own motion. On the car, own speed from the
  wheel encoders is added (`OWN_SPEED_MPS`).
- The side lanes are checked by the camera only. On the car the side ultrasonics (and IR) confirm them.
- Nothing is trained yet. YOLOv8n is the stock COCO model, and the light colour uses fixed HSV
  bands. The spec's training work (P17 CNN vs SVM baseline, P07 fine-tuning on lab images) comes next.
- Ultralytics YOLO is AGPL-3.0, which is fine for coursework in a private repo.

## Moving to the Raspberry Pi

- Export the model for the Pi's CPU: `uv run yolo export model=yolov8n.pt format=ncnn imgsz=320`,
  and set `MODEL = "yolov8n_ncnn_model"` in `config.py`. The spec target is ≥ 5 FPS at 320×320.
- Swap the webcam for the Pi Camera (picamera2). Everything after the frame is unchanged.
- Control runs as a separate process on the same Pi (see `../PROJECT_SCOPE.md`).
