"""YOLOv8n detectors with ByteTrack IDs.

People come from YOLOv8n-pose, which adds body keypoints used for distance (P07).
Vehicles, other obstacles (P03, P16) and traffic lights (P17) come from plain YOLOv8n.
"""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

import config
from distance import Box, Keypoints

# The two models track independently and both count IDs from 1; offset one so IDs never collide.
OBJECT_TRACK_ID_OFFSET = 1_000_000


@dataclass(frozen=True)
class Detection:
    track_id: int | None  # None until the tracker has confirmed the object
    label: str
    confidence: float
    box: Box
    keypoints: Keypoints | None = None  # people only


class Detector:
    def __init__(self) -> None:
        self.people = YOLO(config.POSE_MODEL)
        self.objects = YOLO(config.MODEL)
        wanted = (set(config.OBSTACLE_SIZE_M) - {config.PEDESTRIAN_LABEL}) | {config.TRAFFIC_LIGHT_LABEL}
        self.object_class_ids = [i for i, name in self.objects.names.items() if name in wanted]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        people = self.people.track(frame, persist=True, conf=config.DETECTION_CONFIDENCE, verbose=False)[0]
        objects = self.objects.track(
            frame, persist=True, classes=self.object_class_ids, conf=config.DETECTION_CONFIDENCE, verbose=False
        )[0]
        return _detections(people, id_offset=0) + _detections(objects, id_offset=OBJECT_TRACK_ID_OFFSET)


def _detections(result: Results, id_offset: int) -> list[Detection]:
    boxes = result.boxes
    ids = [i + id_offset for i in boxes.id.int().tolist()] if boxes.id is not None else [None] * len(boxes)
    keypoints = (
        [tuple(map(tuple, person)) for person in result.keypoints.data.tolist()]
        if result.keypoints is not None
        else [None] * len(boxes)
    )
    return [
        Detection(track_id, result.names[int(cls)], float(conf), tuple(map(float, xyxy)), kps)
        for track_id, cls, conf, xyxy, kps in zip(
            ids, boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), keypoints
        )
    ]
