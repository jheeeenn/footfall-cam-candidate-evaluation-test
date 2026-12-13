"""Adaptive foreground and local, grayscale marker prototypes."""

from dataclasses import dataclass
import math
from zipfile import BadZipFile

import cv2
import numpy as np

from .marker import Candidate


@dataclass
class ForegroundView:
    mask: np.ndarray
    regions: list[tuple[int, int, int, int]]
    components: tuple[tuple[int, int, int, int], ...] = ()


class AdaptiveForeground:
    """Estimate foreground online from a stationary video without a stored scene."""

    def __init__(self, fps=None):
        self.time_aware = fps is not None
        history = 180 if fps is None else max(2, round(7.2 * fps))
        self.model = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=20, detectShadows=False
        )
        self.close_kernel = np.ones((5, 5), np.uint8)
        self.open_kernel = np.ones((3, 3), np.uint8)

    def update(self, gray):
        height, width = gray.shape
        reference = max(width, height) if self.time_aware else width
        scale = min(1, 320 / reference)
        small = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        raw = self.model.apply(small)
        if np.count_nonzero(raw) > raw.size * .35:
            return ForegroundView(np.zeros_like(gray), [])
        closed = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, self.close_kernel)
        cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, self.open_kernel)
        count, components, stats, _ = cv2.connectedComponentsWithStats(cleaned)
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = areas >= 75
        keep[0] = False
        mask = np.uint8(keep[components]) * 255
        mask = cv2.dilate(mask, self.close_kernel)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        regions = []
        components = []
        for index in range(1, count):
            if not keep[index]:
                continue
            x, y, w, h, _ = stats[index]
            components.append((math.floor(x / scale), math.floor(y / scale),
                               min(width, math.ceil((x + w) / scale)),
                               min(height, math.ceil((y + h) / scale))))
            regions.append((max(0, math.floor(x / scale) - 26),
                            max(0, math.floor(y / scale) - 26),
                            min(width, math.ceil((x + w) / scale) + 26),
                            min(height, math.ceil((y + h) / scale) + 26)))
        return ForegroundView(mask, regions, tuple(components))


def marker_patch(gray, box):
    """Extract an odd-sized prototype around an independently drawn native box."""
    x, y, w, h = box
    if not (0 <= x < x+w <= gray.shape[1] and 0 <= y < y+h <= gray.shape[0]):
        raise ValueError(f"Marker box outside frame: {box}")
    center = (x + (w - 1) / 2, y + (h - 1) / 2)
    return cv2.getRectSubPix(gray, (w + 6 + (w+1) % 2, h + 6 + (h+1) % 2), center)


def prototype_templates(prototypes):
    templates = []
    for patch in prototypes:
        h, w = patch.shape
        for scale, angle in ((.82, 0), (1., 0), (1.19, 0), (1., 20), (1., -20)):
            width, height = (max(7, round(value * scale)//2 * 2 + 1) for value in (w, h))
            pixels = cv2.resize(patch, (width, height), interpolation=cv2.INTER_LINEAR)
            if angle:
                transform = cv2.getRotationMatrix2D((width//2, height//2), angle, 1.)
                pixels = cv2.warpAffine(pixels, transform, (width, height),
                                         borderMode=cv2.BORDER_REPLICATE)
            templates.append(pixels)
    return templates


def find_prototype(gray, foreground, templates):
    """Search only where the proposed center lies on the adaptive foreground."""
    best, best_score = None, .35
    for x0, y0, x1, y1 in foreground.regions:
        view = gray[y0:y1, x0:x1]
        support = foreground.mask[y0:y1, x0:x1]
        height, width = view.shape
        for template in templates:
            h, w = template.shape
            if h > height or w > width:
                continue
            scores = cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED)
            allowed = support[h//2:height-h//2, w//2:width-w//2]
            _, score, _, (x, y) = cv2.minMaxLoc(scores, mask=allowed)
            if score > best_score:
                best_score = score
                best = Candidate(x0+x+w//2, y0+y+h//2, score, w-6, h-6, 0, 0.)
    return best


def save_prototypes(path, prototypes):
    np.savez_compressed(path, *prototypes)


def load_prototypes(path):
    try:
        archive = np.load(path,allow_pickle=False)
        if isinstance(archive,np.ndarray):
            raise ValueError("expected an NPZ archive")
        with archive:
            patches = [archive[key] for key in archive.files]
    except (OSError, ValueError, BadZipFile, EOFError) as error:
        raise ValueError(f"Unreadable marker prototypes: {path}") from error
    if not patches or any(patch.ndim != 2 or patch.dtype != np.uint8 or min(patch.shape) < 3
                          for patch in patches):
        raise ValueError(f"Unreadable marker prototypes: {path}")
    return patches
