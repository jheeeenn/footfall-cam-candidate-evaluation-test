"""Video perturbations and reference coordinate maps for the frozen audit."""

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from itertools import zip_longest
from math import ceil
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Case:
    name: str
    category: str
    start: int = 0
    stop: int | None = None  # Exclusive source frame index.
    rate: str = "1"  # Output FPS / source FPS, with duration preserved.
    hold: int = 0  # Extra copies of the final selected source frame.
    transform: str = "identity"
    size_scale: float = 1.
    gain: float = 1.
    bias: float = 0.
    gaussian: float = 0.
    motion: int = 0
    jpeg: int | None = None
    crop: tuple[int, int, int, int] | None = None
    second_offset: int = 0  # Native-pixel side-by-side panels from two time offsets.
    negative: bool = False
    windows: dict[str, list[int]] = field(default_factory=dict)

    def mapping(self, count):
        stop = count if self.stop is None else self.stop
        rate = Fraction(self.rate)
        if rate <= 0 or not 0 <= self.start < stop <= count or self.hold < 0:
            raise ValueError(f"Invalid source range, rate or hold in {self.name}")
        if not 0 <= self.start + self.second_offset < stop + self.second_offset <= count:
            raise ValueError(f"Second panel exceeds source frames in {self.name}")
        span = (stop - self.start) * rate
        frames = [self.start + int(i / rate) for i in range(ceil(span))]
        return frames + [frames[-1]] * self.hold


# Matrices act on pixel-edge coordinates, including half-open box boundaries.
def edge_matrix(turn, width, height):
    matrices = {
        "identity": ((1, 0, 0), (0, 1, 0)),
        "horizontal": ((-1, 0, width), (0, 1, 0)),
        "vertical": ((1, 0, 0), (0, -1, height)),
        "rot180": ((-1, 0, width), (0, -1, height)),
        "rot90": ((0, -1, height), (1, 0, 0)),
        "rot270": ((0, 1, 0), (-1, 0, width)),
    }
    return np.array((*matrices[turn], (0, 0, 1)), dtype=float)


class SpatialMap:
    def __init__(self, case, width, height):
        self.crop = case.crop or (0, 0, width, height)
        x0, y0, x1, y1 = self.crop
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"Crop outside source in {case.name}")
        self.turn = case.transform
        w, h = x1 - x0, y1 - y0
        rw, rh = (h, w) if self.turn in {"rot90", "rot270"} else (w, h)
        # Even coded dimensions avoid silent truncation by video writers.
        ow, oh = (2 * round(v * case.size_scale / 2) for v in (rw, rh))
        if min(ow, oh) < 2:
            raise ValueError(f"Output too small in {case.name}")
        self.panel_size = ow, oh
        self.size = ow * (2 if case.second_offset else 1), oh
        translation = np.array(((1, 0, -x0), (0, 1, -y0), (0, 0, 1)))
        self.matrix = np.diag((ow / rw, oh / rh, 1)) @ edge_matrix(self.turn, w, h) @ translation
        self.inverse = np.linalg.inv(self.matrix)

    def point(self, x, y, panel=0, *, pixel_index=False):
        # An indexed marker pixel lives at +0.5 relative to the enclosing edges.
        offset = .5 if pixel_index else 0.
        value = self.matrix @ (x + offset, y + offset, 1.)
        return value[:2] + (panel * self.panel_size[0] - offset, -offset)

    def box(self, box, panel=0):
        x0, y0, x1, y1 = box
        points = np.array([self.point(x, y, panel) for x in (x0, x1) for y in (y0, y1)])
        return np.r_[points.min(axis=0), points.max(axis=0)]

    def image(self, source):
        x0, y0, x1, y1 = self.crop
        panel = source[y0:y1, x0:x1]
        if self.turn in {"horizontal", "vertical"}:
            panel = cv2.flip(panel, 1 if self.turn == "horizontal" else 0)
        rotations = {"rot90": cv2.ROTATE_90_CLOCKWISE, "rot180": cv2.ROTATE_180,
                     "rot270": cv2.ROTATE_90_COUNTERCLOCKWISE}
        if self.turn in rotations:
            panel = cv2.rotate(panel, rotations[self.turn])
        if panel.shape[1::-1] != self.panel_size:
            method = cv2.INTER_AREA if self.panel_size[0] < panel.shape[1] else cv2.INTER_CUBIC
            panel = cv2.resize(panel, self.panel_size, interpolation=method)
        return np.ascontiguousarray(panel)


def capture(path):
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise OSError(f"Cannot open {path}")
    return video


def frames_at(path, indices):
    """Sequentially decode and reuse frames for repeated source indices."""
    video = capture(path)
    index = -1
    try:
        for target in indices:
            if target < index:
                raise ValueError("Frame map must be nondecreasing")
            while index < target:
                ok, image = video.read()
                if not ok:
                    raise OSError(f"Cannot decode frame {index + 1} of {path}")
                index += 1
            yield image
    finally:
        video.release()


def transformed_frames(case, source, indices, spatial):
    first = frames_at(source, indices)
    second = (frames_at(source, (i + case.second_offset for i in indices))
              if case.second_offset else ())
    kernel = None
    if case.motion:
        kernel = np.zeros((case.motion, case.motion), np.float32)
        kernel[:, case.motion // 2] = 1. / case.motion
    lut = np.uint8(np.clip(np.round(case.gain * np.arange(256) + case.bias), 0, 255))
    for a, b in zip_longest(first, second):
        image = spatial.image(a)
        if b is not None:
            image = np.hstack((image, spatial.image(b)))
        if case.gain != 1. or case.bias:
            image = cv2.LUT(image, lut)
        if case.gaussian:
            image = cv2.GaussianBlur(image, (0, 0), case.gaussian)
        if kernel is not None:
            image = cv2.filter2D(image, -1, kernel)
        yield image


def make_video(case, source, path, indices, spatial, fps):
    """Encode FFV1 losslessly or actual MJPEG with checked writer quality."""
    cv2.setNumThreads(1)
    codec, backend = ("FFV1", cv2.CAP_FFMPEG) if case.jpeg is None else (
        "MJPG", cv2.CAP_OPENCV_MJPEG)
    writer = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*codec), fps, spatial.size)
    if not writer.isOpened():
        raise OSError(f"Cannot create {codec} video {path}")
    original = sha256()
    try:
        if case.jpeg is not None and not (
            writer.set(cv2.VIDEOWRITER_PROP_QUALITY, case.jpeg)
            and writer.get(cv2.VIDEOWRITER_PROP_QUALITY) == case.jpeg
        ):
            raise OSError("MJPEG writer did not accept requested quality")
        for image in transformed_frames(case, source, indices, spatial):
            if case.jpeg is None:
                original.update(image.tobytes())
            writer.write(image)
    finally:
        writer.release()
    decoded = sha256()
    video = capture(path)
    try:
        actual_fps = video.get(cv2.CAP_PROP_FPS)
        count = 0
        while True:
            ok, image = video.read()
            if not ok:
                break
            if image.shape[1::-1] != spatial.size:
                raise OSError(f"Unexpected decoded dimensions in {path}")
            if case.jpeg is None:
                decoded.update(image.tobytes())
            count += 1
    finally:
        video.release()
    exact = original.digest() == decoded.digest() if case.jpeg is None else None
    if exact is False or count != len(indices) or abs(actual_fps - fps) > .001:
        raise OSError(f"Encoded clip differs from the declared format: {path}")
    return {"codec": codec, "byte_size": path.stat().st_size, "exact_pixel_roundtrip": exact}


def default_cases():
    return [
        Case("source", "control"),
        *(Case(turn, "geometry", transform=turn)
          for turn in ("horizontal", "vertical", "rot180", "rot90", "rot270")),
        Case("scale_075", "quality", size_scale=.75),
        Case("scale_050", "quality", size_scale=.5),
        Case("dim", "quality", gain=.70, bias=-8),
        Case("flat_bright", "quality", gain=.58, bias=72),
        Case("gaussian", "quality", gaussian=1.1),
        Case("motion_7", "quality", motion=7),
        Case("mjpeg_85", "compression", jpeg=85),
        Case("mjpeg_25", "compression", jpeg=25),
        Case("fps_half", "rate", rate="1/2"),
        Case("fps_third", "rate", rate="1/3"),
        Case("fps_double", "rate", rate="2"),
    ]
