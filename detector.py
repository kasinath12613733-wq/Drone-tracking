"""2D drone detectors: they turn a video frame into pixel detections.

Backends
  * YoloDetector   - your trained drone model (Ultralytics YOLO) with tiled inference so
                     that tiny, distant drones (a few pixels wide) are still found.
  * MotionDetector - background subtraction, a zero-training fallback for testing on real
                     footage. Birds/insects/leaves will also trigger it.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Detection:
    u: float          # box centre x (pixels)
    v: float          # box centre y (pixels)
    w: float
    h: float
    conf: float = 1.0


def tile_coords(W: int, H: int, tile: int, overlap: float):
    """Yield (x0, y0, x1, y1) overlapping tiles covering the whole frame."""
    step = max(1, int(tile * (1 - overlap)))

    def starts(size):
        if size <= tile:
            return [0]
        s = list(range(0, size - tile + 1, step))
        if s[-1] + tile < size:
            s.append(size - tile)
        return s

    for y0 in starts(H):
        for x0 in starts(W):
            yield x0, y0, min(x0 + tile, W), min(y0 + tile, H)


class YoloDetector:
    def __init__(self, weights: str, conf: float = 0.3, imgsz: int = 640, tile: int = 640,
                 overlap: float = 0.25, full_frame: bool = True, classes=None,
                 device=None, nms_iou: float = 0.5):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("pip install ultralytics   (needed for backend: yolo)") from e
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.tile = conf, imgsz, tile
        self.overlap, self.full_frame = overlap, full_frame
        self.classes, self.device, self.nms_iou = classes, device, nms_iou

    def _run(self, crops):
        return self.model.predict(crops, imgsz=self.imgsz, conf=self.conf,
                                  device=self.device, verbose=False)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        H, W = frame.shape[:2]
        windows = list(tile_coords(W, H, self.tile, self.overlap))
        crops = [frame[y0:y1, x0:x1] for x0, y0, x1, y1 in windows]
        offsets = [(x0, y0) for x0, y0, _, _ in windows]
        if self.full_frame and (W > self.tile or H > self.tile):
            crops.append(frame)           # also see big/near drones that tiles cut apart
            offsets.append((0, 0))
        boxes, scores = [], []
        for (ox, oy), res in zip(offsets, self._run(crops)):
            for b in res.boxes:
                if self.classes is not None and int(b.cls) not in self.classes:
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                boxes.append([x1 + ox, y1 + oy, x2 - x1, y2 - y1])
                scores.append(float(b.conf))
        if not boxes:
            return []
        keep = np.array(cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.nms_iou)).reshape(-1)
        return [Detection(boxes[i][0] + boxes[i][2] / 2, boxes[i][1] + boxes[i][3] / 2,
                          boxes[i][2], boxes[i][3], scores[i]) for i in keep]


class MotionDetector:
    def __init__(self, min_area: int = 4, max_area: int = 4000, history: int = 300,
                 var_threshold: float = 25.0, **_):
        self.bg = cv2.createBackgroundSubtractorMOG2(history, var_threshold, False)
        self.min_area, self.max_area = min_area, max_area
        self.kernel = np.ones((2, 2), np.uint8)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        mask = self.bg.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if self.min_area <= area <= self.max_area:
                out.append(Detection(float(cents[i][0]), float(cents[i][1]), float(w), float(h), 0.5))
        return out


def build_detector(cfg: dict):
    backend = cfg.get("backend", "yolo")
    args = {k: v for k, v in cfg.items() if k != "backend"}
    if backend == "yolo":
        return YoloDetector(**args)
    if backend == "motion":
        return MotionDetector(**args)
    raise ValueError(f"unknown detector backend: {backend}")
