"""YOLOv8n detector with ByteTrack IDs (P07, P03, P16 obstacles and P17 traffic lights)."""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

import config
from distance import Box


@dataclass(frozen=True)
class Detection:
    track_id: int | None  # None until the tracker has confirmed the object
    label: str
    confidence: float
    box: Box


class Detector:
    def __init__(self) -> None:
        self.model = YOLO(config.MODEL)
        wanted = set(config.OBSTACLE_SIZE_M) | {config.TRAFFIC_LIGHT_LABEL}
        self.class_ids = [i for i, name in self.model.names.items() if name in wanted]

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.track(
            frame, persist=True, classes=self.class_ids, conf=config.DETECTION_CONFIDENCE, verbose=False
        )[0]
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        return [
            Detection(track_id, self.model.names[int(cls)], float(conf), tuple(map(float, xyxy)))
            for track_id, cls, conf, xyxy in zip(ids, boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
        ]
