"""Lossless camera orientation and a budgeted pre-scan of marker evidence."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .people import suppress, transform_box
from .staff_evidence import MarkerSearch
from .video import open_video


@dataclass(frozen=True)
class Orientation:
    """An optional horizontal reflection followed by clockwise quarter turns."""

    turn: int = 0
    mirror: bool = False

    @property
    def name(self):
        return ("mirror" if self.mirror else "rot") + str(90 * self.turn) if self.turn else (
            "mirror" if self.mirror else "native")

    def size(self, size):
        return size[::-1] if self.turn % 2 else size

    def image(self, frame):
        if self.mirror:
            frame = cv2.flip(frame, 1)
        if self.turn:
            frame = cv2.rotate(frame, (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180,
                                       cv2.ROTATE_90_COUNTERCLOCKWISE)[self.turn - 1])
        return frame

    def from_input_box(self, box, size):
        x0, y0, x1, y1 = box
        w, h = size
        if self.mirror:
            x0, x1 = w - x1, w - x0
        return transform_box((x0, y0, x1, y1), self.turn, *self.size(size))

    def to_input_box(self, box, size):
        x0, y0, x1, y1 = transform_box(box, (-self.turn) % 4, *size)
        if self.mirror:
            x0, x1 = size[0] - x1, size[0] - x0
        return x0, y0, x1, y1

    def to_input_pixel(self, x, y, size):
        # A marker is an integer pixel index. A box is bounded by pixel edges.
        return self.to_input_box((x, y, x, y), (size[0] - 1, size[1] - 1))[:2]


VIEWS = {view.name: view for mirror in (False, True) for turn in range(4)
         for view in (Orientation(turn, mirror),)}
NATIVE = VIEWS["native"]


def scout_indices(count, budget):
    """Take reproducible jittered samples across the clip's time span."""
    samples = min(count, budget)
    return [int((i + (.23, .71, .43, .83, .56)[i % 5]) * count / samples)
            for i in range(samples)]


def scout_templates(prototypes, size):
    """One template per exemplar at one working scale, without angle variants."""
    scale = min(1., max(.55, max(size) / 900))
    output = []
    for image in prototypes:
        w, h = (max(7, round(d * scale) // 2 * 2 + 1) for d in image.shape[::-1])
        output.append(cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA))
    return output


def scout_people(detector, frame):
    views = [detector.one_view(frame, turn) for turn in range(4)]
    return [person.box for person in suppress([p for rows in views for p in rows])], views


def distinct_hits(hits, point, size):
    return all(np.linalg.norm(point - previous) > .035 * min(size) for previous in hits)


def choose_orientation(video: Path, detector, prototypes, progress=None, *, budget=28):
    """Test eight views on a sparse sample and normalize only on a clear vote."""
    if progress is not None:
        progress.stage("Checking camera orientation on a sparse sample")
    with open_video(video) as capture:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1:
            return NATIVE, {"samples": 0, "decision": "no-frame-count"}
        searcher = None
        sampled = 0
        scores = {view: [] for view in VIEWS.values()}
        for index in scout_indices(count, budget):
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                continue
            ok, frame = capture.read()
            if not ok:
                continue
            sampled += 1
            size = frame.shape[1], frame.shape[0]
            if searcher is None:
                searcher = MarkerSearch(scout_templates(prototypes, size), peaks=2)
            boxes, _ = scout_people(detector, frame)
            if not boxes:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for view, found in scores.items():
                working = view.image(gray)
                regions = [view.from_input_box(box, size) for box in boxes[:12]]
                peaks = [p for hits in searcher.search_many(working, regions) for p in hits
                         if p.correlation >= .85 and p.shape >= .42]
                if not peaks:
                    continue
                best = max(peaks, key=lambda p: p.correlation + .10 * p.shape)
                point = np.asarray(view.to_input_pixel(best.x, best.y, size))
                weight = (best.correlation - .82) + .10 * best.shape
                found.append((weight, point))
    totals = {}
    for view, found in scores.items():
        locations, total = [], 0.
        for weight, point in sorted(found, key=lambda item: item[0], reverse=True):
            if distinct_hits(locations, point, size):
                locations.append(point)
                total += weight
        totals[view] = (total, len(locations))
    first, second = sorted(totals, key=totals.get, reverse=True)[:2]
    best, distinct = totals[first]
    runner_up = totals[second][0]
    convincing = distinct >= 3 and best >= runner_up * 1.20 and best - runner_up >= .10
    selected = first if convincing else NATIVE
    return selected, {
        "samples": sampled, "decision": "marker-vote" if convincing else "ambiguous",
        "votes": {view.name: {"score": round(score, 4), "locations": places}
                  for view, (score, places) in totals.items()},
    }
