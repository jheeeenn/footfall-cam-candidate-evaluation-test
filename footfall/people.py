"""Person boxes from local OpenCV Zoo YOLOX-S weights."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Person:
    box: Box
    confidence: float
    source: str = "person"


def center(box):
    x0, y0, x1, y1 = box
    return np.array(((x0 + x1) / 2, (y0 + y1) / 2))


def area(box):
    x0, y0, x1, y1 = box
    return max(0., x1 - x0) * max(0., y1 - y0)


def intersection(a, b):
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(1., area(a) + area(b) - overlap)


def clip_box(box, width, height):
    x0, y0, x1, y1 = box
    return (float(np.clip(x0, 0, width)), float(np.clip(y0, 0, height)),
            float(np.clip(x1, 0, width)), float(np.clip(y1, 0, height)))


def transform_box(box, turn, width, height):
    """Undo an integer number of counterclockwise quarter turns."""
    x0, y0, x1, y1 = box
    if turn == 1:
        return width-y1, x0, width-y0, x1
    if turn == 2:
        return width-x1, height-y1, width-x0, height-y0
    if turn == 3:
        return y0, height-x1, y1, height-x0
    return box


def suppress(people, threshold=.48):
    result = []
    for candidate in sorted(people, key=lambda item: item.confidence, reverse=True):
        if all(iou(candidate.box, prior.box) < threshold for prior in result):
            result.append(candidate)
    return result


class YoloPeople:
    """Use the raw-head Zoo export, with its fixed 640-pixel RGB input."""

    size = 640

    def __init__(self, path, threshold=.23, rotations=(0, 2)):
        if not Path(path).is_file():
            raise ValueError(f"Person ONNX model does not exist: {path}")
        self.net = cv2.dnn.readNetFromONNX(str(path))
        self.threshold = threshold
        self.rotations = rotations
        grids, strides = [], []
        for stride in (8, 16, 32):
            side = self.size // stride
            yy, xx = np.indices((side, side), dtype=np.float32)
            grids.append(np.stack((xx.ravel(), yy.ravel()), axis=1))
            strides.extend([stride] * side**2)
        self.grid = np.concatenate(grids)
        self.strides = np.asarray(strides, dtype=np.float32)[:, None]

    def one_view(self, frame, turn):
        height, width = frame.shape[:2]
        rotated = np.ascontiguousarray(np.rot90(frame, turn)) if turn else frame
        rh, rw = rotated.shape[:2]
        scale = self.size / max(rh, rw)
        sw, sh = max(1, int(rw * scale)), max(1, int(rh * scale))
        padded = np.full((self.size, self.size, 3), 114, np.uint8)
        padded[:sh, :sw] = cv2.resize(rotated, (sw, sh), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(cv2.dnn.blobFromImage(padded, swapRB=True))
        predictions = self.net.forward()
        if predictions.shape != (1, len(self.grid), 85):
            raise ValueError(f"Expected Zoo YOLOX raw COCO output; got {predictions.shape}")
        rows = predictions[0]
        # COCO class zero is person. Final confidence combines class and objectness.
        probability = rows[:, 4] * rows[:, 5]
        indices = np.flatnonzero((probability >= self.threshold)
                                & (np.argmax(rows[:, 5:], axis=1) == 0))
        middle = (rows[indices, :2] + self.grid[indices]) * self.strides[indices] / scale
        half = np.exp(np.clip(rows[indices, 2:4], -8, 8)) * self.strides[indices] / (2*scale)
        boxes = np.concatenate((middle - half, middle + half), axis=1)
        people = []
        for box, score in zip(boxes, probability[indices]):
            native = clip_box(transform_box(box, turn, width, height), width, height)
            if area(native) >= (min(width, height)*.025)**2:
                people.append(Person(native, float(score)))
        return suppress(people)

    def detect(self, frame):
        return suppress([person for turn in self.rotations for person in self.one_view(frame, turn)])
