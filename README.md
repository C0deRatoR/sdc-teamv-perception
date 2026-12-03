# Team V perception (P07 + P03 + P16 + P17)

Perception and decision software for Team V's Self-Driving Cars project:

- **P07** Pedestrian Detection Vehicle (main project)
- **P03** Automatic Emergency Braking
- **P16** AI-based Collision Avoidance
- **P17** Traffic Light Detection

A phone on the car streams video to a laptop, which runs the models and sends one command letter per
frame over Bluetooth to the car's Arduino Uno. It also runs on a plain laptop webcam with no car.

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
| `l` | Capture traffic-light crops for training: cycles red → yellow → green → off. Hold up a light of that colour; crops save to `data/lights/captured/<colour>/` |
| `q` | Quit |

Calibration is optional: without it the app assumes a typical 70° webcam. Calibrating tunes it to
your camera and to the person demoing. A calibration that implies an impossible field of view
(for example, the person wasn't really at 2 m) is rejected with a message instead of being saved.

## Driving the car

The phone on the car is the camera, the laptop runs the model, and each frame's decision goes to the
car's Arduino over the HC-05 as one letter (`G` go, `S` slow, `X` stop, `L`/`R` turn). The Arduino
firmware is `firmware/car/car.ino`; the wiring is at the top of that file. The Arduino keeps its own
ultrasonic brake, IR swerve and a 500 ms link-loss stop, so the car is safe even if the laptop isn't.
If the Uno's USB upload is dead, flash it from a Raspberry Pi instead: [firmware/pi/README.md](firmware/pi/README.md).

1. **Phone:** install *IP Webcam* (Android), set the video resolution to 640×480, start the server,
   and put the phone and laptop on the same WiFi or hotspot. The app shows the address, e.g.
   `http://192.168.1.5:8080`. Mount the phone facing forward. If it stands upright (as in the
   printed chassis's phone mount), set the app's video orientation to portrait, or the picture
   arrives sideways. Calibrate (`c`) after any change to the phone or its orientation.
2. **Permissions (Linux, once):** `sudo usermod -aG uucp $USER`, then log out and back in. This is
   also needed to upload to the Arduino over USB.
3. **Pair the HC-05 (once):** run `bluetoothctl`, then `scan on`, wait for `HC-05`, then
   `pair <MAC>` (PIN `1234`) and `trust <MAC>`.
4. **Bind it to a serial port (after each reboot):** `sudo rfcomm bind 0 <MAC>` creates
   `/dev/rfcomm0`. On Arch, `rfcomm` comes from the `bluez-deprecated-tools` package. On Windows,
   pairing creates a COM port instead; use the "Outgoing" one.
5. **Drive:**

   ```bash
   uv run python main.py --source http://192.168.1.5:8080/video --car /dev/rfcomm0
   ```

   Calibrate (`c`) with one person standing 2 m in front of the phone. Quitting sends a stop.

Bench test without Bluetooth: plug the Arduino in over USB and use `--car /dev/ttyACM0`.

### Manual control and test panel

```bash
/usr/bin/python3 teleop.py        # then open http://127.0.0.1:8765
```

A browser panel for driving the car by hand (hold W/A/S/D or the arrow keys; Space or Esc stops) and
for running each hardware test: wheels, slow-down warning, emergency brake, IR swerve, lost-link
failsafe, floor drive, turns, cruise control, following and headlights. A USB gamepad (Xbox layout)
works too: left stick or D-pad drives, B stops, A is the horn, Y toggles cruise and X toggles following;
press any button once after opening the page so the browser exposes it. It talks to the HC-05 directly, so no `rfcomm bind` is needed, but
it must run on the system Python because uv's Python has no Bluetooth sockets. The HC-05 takes one
connection at a time: press **Disconnect** in the panel (or quit it) before running `main.py --car`.
The car doesn't report back over Bluetooth, so the panel tells you what to watch for in each test.
With the Uno's USB cable in the laptop, the panel also shows what the car senses (ultrasonic distance,
both IR sensors, braking), read from the Uno's status lines (`--uno` picks another port).
**Autopilot** buttons latch instead of needing a held key: **Auto** (`P`) drives forward and lets the
Arduino slow, brake and swerve on its own, **Cruise** (`C`) and **Follow** (`V`) run P04 and P13.
Space, Esc or switching away from the tab stops them.

### Self-drive modes (no phone needed)

These run on the Arduino's own sensors. The laptop only keeps the mode alive: hold **Cruise** (`C`)
or **Follow** (`V`) in the panel, and releasing it stops the car, like the drive keys. The safety
layers (link watchdog, emergency brake, IR) still override both.

| Mode | Spec | What it does | Left out vs the spec |
|---|---|---|---|
| `C` Cruise | P04 ACC | Full speed on a clear road. With something ahead, a PD controller on the ultrasonic gap slows the car and holds 30 cm behind it. | Encoders, BLDC, set-speed buttons, OLED, Kalman filter. Speed is set by PWM, not measured. |
| `V` Follow | P13 | Same 30 cm gap behind a lead. When only one IR sees the lead, pivots towards it. Nothing within 1 m: waits. | Camera and ArUco marker, gap predictor. Bearing is just "left IR / right IR". |
| Headlights on Auto | P10 | On after the LDR reads dark for 1 s, off after 3 s of light, so shadows don't flicker them. | BH1750 lux readings, camera high/low beam dip, PWM fades (A2 has no PWM). |

The gap is half the spec's 50 cm to suit this small car, and stays above the 15 cm emergency-brake
distance. Tune `GAP_KP` and `GAP_KD` in `car.ino` on the floor. In Follow, a wall at a front corner
looks like the lead, so use a clear floor.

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
| `traffic_light.py`, `light_cnn.py` | Trained CNN classifies the light's crop → RED / YELLOW / GREEN, or UNKNOWN below 80 % confidence. Falls back to a hand-tuned hue rule if `models/light_cnn.pt` is missing | P17 |
| `training/` | Builds the light dataset and trains + evaluates the CNN against the baselines | P17 |
| `policy.py` | Each project's rule as a small state machine, plus the arbiter (below) | all |
| `pipeline.py` | Wires one frame through all of the above | |
| `hud.py`, `main.py` | On-screen display and the demo loop | |
| `car_link.py`, `firmware/car/car.ino` | Decision → one byte over Bluetooth → Arduino drives the motors, with its own ultrasonic brake, IR swerve and failsafe | all |
| `teleop.py`, `teleop.html` | Browser panel to drive the car by hand and run the hardware tests over Bluetooth | all |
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
- The P17 test set is real street footage. Your phone-screen or LED light looks different, so capture
  your own crops (`l`) and retrain before relying on it. The spec wants ~400 per colour.
- YOLOv8n and YOLOv8n-pose are the stock COCO models. P07 fine-tuning on your own test figures is
  still to do.
- Ultralytics YOLO is AGPL-3.0: reusing this code beyond coursework means following its terms.

## Training the P17 light classifier

```bash
uv run python training/prepare_data.py                         # download + crop the dataset (~7 min first time)
uv run --group train python -m training.train_light_classifier  # train + evaluate (~20 s on the GPU)
```

**Data** (`data/lights/{train,val,test}/{red,yellow,green}`, not in git):
- [Udacity intro-to-self-driving-cars](https://github.com/udacity/iSDC-P5-traffic-light-classifier-starter-code) traffic-light crops.
- [LISA Traffic Light Dataset](https://huggingface.co/datasets/dronefreak/LISA-Traffic-Lights)
  (CC BY-NC-SA 4.0), day and night. Its train/val/test splits are different video clips, so test
  frames are never neighbours of training frames.
- Your own captures from the `l` key. The last 20 % of each capture session goes to test.

**Model:** 3 conv blocks on 32 × 32 crops (the spec's crop size), ~27k parameters. Augmentation
changes lighting and framing but never hue, since hue is the signal.

**Results on 1,197 held-out crops** (full report: `models/light_classifier_report.md`):

| Method | Accuracy |
|---|---|
| Hand-tuned hue rule (what the app used first) | 75.8 % |
| Colour features + linear SVM (spec baseline) | 85.6 % |
| **CNN** | **99.9 %** |

Spec P17 asks for ≥ 97 % and beating the SVM: both met on this test set.

**Add your own light:** run the app, press `l` and hold up the red light (move it around: distances
0.5–2.5 m, angles, room lights on and off), press `l` for yellow, then green, then off. Then run both
commands above again.

## Moving to the Raspberry Pi

- Export the model for the Pi's CPU: `uv run yolo export model=yolov8n.pt format=ncnn imgsz=320`,
  and set `MODEL = "yolov8n_ncnn_model"` in `config.py`. The spec target is ≥ 5 FPS at 320×320.
- Swap the webcam for the Pi Camera (picamera2). Everything after the frame is unchanged.
- Control runs as a separate process on the same Pi (see `../PROJECT_SCOPE.md`).
