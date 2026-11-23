"""Every tunable number in one place.

Values marked (spec) come from the course specifications for P03, P07, P16 and P17
(Project Materials/Project Details with Specifications). The rest are demo choices.
"""

# --- Camera and detector ---
CAMERA_SOURCE = 0
FRAME_SIZE = (1280, 720)
ASSUMED_HFOV_DEG = 70.0  # used only until the camera is calibrated with the `c` key
CALIBRATION_FILE = "calibration.json"
CALIBRATION_DISTANCE_M = 2.0  # stand this far from the camera, then press `c`
PLAUSIBLE_HFOV_DEG = (40.0, 110.0)  # calibrations implying a field of view outside this are rejected

MODEL = "yolov8n.pt"  # (spec P07) YOLOv8n, pretrained on COCO: vehicles, obstacles, traffic lights
POSE_MODEL = "yolov8n-pose.pt"  # YOLOv8n-pose: people plus 17 body keypoints for distance
KEYPOINT_MIN_CONFIDENCE = 0.5
DETECTION_CONFIDENCE = 0.3
TRAFFIC_LIGHT_LABEL = "traffic light"

# Real-world (height, width) in metres for each COCO class we treat as an obstacle.
# Distance from the camera is focal_px * real_size / size_in_pixels.
OBSTACLE_SIZE_M: dict[str, tuple[float, float]] = {
    "person": (1.7, 0.5),
    "bicycle": (1.0, 1.7),
    "car": (1.5, 1.8),
    "motorcycle": (1.1, 2.0),
    "bus": (3.0, 2.5),
    "truck": (3.0, 2.5),
    "dog": (0.5, 0.6),
    "chair": (0.9, 0.5),
    "suitcase": (0.6, 0.4),
    "backpack": (0.45, 0.3),
}
PEDESTRIAN_LABEL = "person"
# Adult body segments between COCO keypoints (approximate averages).
SHOULDER_WIDTH_M = 0.37  # left shoulder to right shoulder
TORSO_LENGTH_M = 0.50  # shoulder midpoint to hip midpoint
VEHICLE_LABELS = frozenset({"bicycle", "car", "motorcycle", "bus", "truck"})

# --- Robot geometry (top-down: x = right of the camera, z = straight ahead) ---
PATH_HALF_WIDTH_M = 0.4  # robot half-width plus safety margin
SIDE_LANE_WIDTH_M = 0.6  # (spec P16) free corridor >= 1.5 x robot width
OWN_SPEED_MPS = 0.0  # demo camera is stationary; on the car this comes from the wheel encoders

# --- P07 pedestrian zones ---
CAUTION_DISTANCE_M = 2.0  # (spec)
DANGER_DISTANCE_M = 1.0  # (spec)
ZONE_DEBOUNCE_FRAMES = 3  # (spec)
RESUME_CLEAR_S = 2.0  # (spec) path clear this long before moving again
CAUTION_SPEED_FRACTION = 0.4  # (spec) 40 % speed in CAUTION

# --- P03 automatic emergency braking ---
TTC_WARN_S = 2.0  # (spec)
TTC_BRAKE_S = 0.8  # (spec)
AEB_HYSTERESIS_S = 0.3  # (spec)
MIN_CLOSING_SPEED_MPS = 0.15  # slower than this counts as not approaching (no TTC)

# --- P16 collision avoidance ---
PREDICTION_HORIZON_S = 0.5  # (spec) Kalman prediction drawn on screen
CONFLICT_HORIZON_S = 1.2  # (spec)
CONFLICT_RANGE_M = 1.5  # only obstacles closer than this can be a conflict
CONFLICT_STEP_S = 0.1

# --- Kalman filter (constant velocity) ---
KF_ACCEL_NOISE = 2.0  # m/s^2, how quickly targets may change speed
KF_MEASUREMENT_NOISE_M = 0.15
TRACK_TIMEOUT_S = 1.0  # forget a track not seen for this long

# --- P17 traffic lights ---
LIGHT_DEBOUNCE_FRAMES = 3  # (spec)
LIGHT_MIN_CONFIDENCE = 0.8  # CNN softmax below this -> UNKNOWN (a dark, unlit light scores ~0.6)
CAPTURE_DIR = "data/lights/captured"  # `l` key saves labelled light crops here for training
CAPTURE_EVERY_N_FRAMES = 3  # consecutive frames are near-identical
# Hue-rule fallback, used only when models/light_cnn.pt is missing
LAMP_MIN_SATURATION = 90
LAMP_MIN_VALUE = 140
LAMP_MIN_FRACTION = 0.02  # lit-lamp pixels needed, as a fraction of the crop

# --- Failsafe ---
FAILSAFE_TIMEOUT_S = 0.3  # (spec) no fresh detections for this long means stop

# --- Car link (firmware/car/car.ino) ---
CAR_BAUD = 9600  # HC-05 factory default; the USB port ignores it
