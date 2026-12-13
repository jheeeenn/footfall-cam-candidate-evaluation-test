"""Native-resolution recognition of the assessment's three-prong staff marker."""

from collections import deque
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Template:
    pixels: np.ndarray
    width: int
    height: int
    angle: int
    contrast: float


@dataclass(frozen=True)
class Candidate:
    x: int
    y: int
    score: float
    width: int
    height: int
    angle: int
    contrast: float


def highpass(gray):
    image = gray.astype(np.float32, copy=False)
    return image - cv2.GaussianBlur(image, (0, 0), 1.2)


def template_bank(enhance=False):
    """Render the known geometry with grayscale surroundings and no video pixels."""
    templates = []
    for width in (11, 15, 20, 24):
        for ratio in (.43, .57):
            height = round(width * ratio)
            side = math.ceil(math.hypot(width, height)) + 6
            side += 1 - side % 2
            scale = 6  # Supersampling for subpixel strokes and rotated edges.
            center = side * scale // 2
            card_w, card_h = width * scale, height * scale
            left, top = center - card_w // 2, center - card_h // 2
            for surround in (.08, .72):
                artwork = np.full((side * scale, side * scale), surround, np.float32)
                artwork[top:top + card_h, left:left + card_w] = .94
                artwork[top:top + round(.24 * card_h), left:left + card_w] = .10
                for fraction in (.24, .49, .74):
                    x = left + round(fraction * card_w)
                    prong_w = round(.13 * card_w)
                    artwork[top:top + round(.68 * card_h), x:x + prong_w] = .10
                for angle in range(0, 360, 45):
                    transform = cv2.getRotationMatrix2D((center, center), angle, 1)
                    rotated = cv2.warpAffine(artwork, transform, artwork.shape[::-1],
                                             borderValue=surround)
                    pixels = cv2.resize(rotated, (side, side), interpolation=cv2.INTER_AREA)
                    pixels = cv2.GaussianBlur(pixels, (3, 3), .55)
                    yy, xx = np.where(np.abs(pixels - surround) > .025)
                    radius_x = min(side // 2, max(abs(xx - side // 2)) + 2)
                    radius_y = min(side // 2, max(abs(yy - side // 2)) + 2)
                    if enhance:
                        pixels = highpass(pixels)
                    mid = side // 2
                    pixels = np.ascontiguousarray(pixels[mid-radius_y:mid+radius_y+1,
                                                        mid-radius_x:mid+radius_x+1])
                    templates.append(Template(pixels, width, height, angle, surround))
    return templates


class MotionRegions:
    """Propose search regions from short-lag motion in a stationary camera."""

    def __init__(self, lag=3):
        self.frames = deque(maxlen=lag)
        self.kernel = np.ones((5, 5), np.uint8)

    def update(self, gray):
        height, width = gray.shape
        scale = min(1, 320 / width)
        small = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
        previous = self.frames[0] if len(self.frames) == self.frames.maxlen else None
        self.frames.append(small)
        if previous is None:
            return []
        difference = small.astype(np.int16) - previous
        difference -= int(np.median(difference))
        mask = np.uint8(np.abs(difference) >= 12)
        # A scene-wide change is poor evidence for a moving person.
        if mask.mean() > .30:
            return []
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)
        mask = cv2.dilate(mask, self.kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        regions = []
        margin = 14
        for x, y, w, h, area in stats[1:count]:
            if area < 32:
                continue
            regions.append((max(0, math.floor(x / scale) - margin),
                            max(0, math.floor(y / scale) - margin),
                            min(width, math.ceil((x + w) / scale) + margin),
                            min(height, math.ceil((y + h) / scale) + margin)))
        return regions


class MarkerMatcher:
    def __init__(self, enhance=False):
        self.enhance = enhance
        self.templates = template_bank(enhance)

    def candidates(self, gray, regions=None, limit=18):
        """Return deduplicated peaks, with centers in native pixel coordinates."""
        height, width = gray.shape
        search = [(0, 0, width, height)] if regions is None else regions
        if not search:
            return []
        image = highpass(gray) if self.enhance else gray.astype(np.float32)
        peaks = []
        per_map = 2 if limit > 1 else 1
        for x0, y0, x1, y1 in search:
            patch = image[y0:y1, x0:x1]
            for template in self.templates:
                h, w = template.pixels.shape
                if h > patch.shape[0] or w > patch.shape[1]:
                    continue
                scores = cv2.matchTemplate(patch, template.pixels, cv2.TM_CCOEFF_NORMED)
                for _ in range(per_map):
                    _, score, _, (x, y) = cv2.minMaxLoc(scores)
                    if score < .35:
                        break
                    native = gray[y0+y:y0+y+h, x0+x:x0+x+w]
                    if int(native.max()) - int(native.min()) >= 22:
                        peaks.append(Candidate(x0 + x + w//2, y0 + y + h//2, score,
                                               template.width, template.height, template.angle,
                                               template.contrast))
                    scores[max(0,y-7):y+8, max(0,x-7):x+8] = -1
        result = []
        for peak in sorted(peaks, key=lambda item: item.score, reverse=True):
            if all((peak.x - old.x)**2 + (peak.y - old.y)**2 > 8**2 for old in result):
                result.append(peak)
                if len(result) == limit:
                    break
        return result


def aligned_features(gray, candidate):
    """Normalize a proposal's pose and capture its shape, sharpness and context."""
    radians = math.radians(candidate.angle)
    cos, sin = math.cos(radians), math.sin(radians)
    sx, sy = candidate.width / 16, candidate.height / 8
    transform = np.float32([
        [cos * sx, sin * sy, candidate.x - cos * sx * 12 - sin * sy * 8],
        [-sin * sx, cos * sy, candidate.y + sin * sx * 12 - cos * sy * 8],
    ])
    patch = cv2.warpAffine(gray, transform, (25, 17),
                           flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    mean, deviation = patch.mean(), patch.std()
    scaled = (patch - mean) / max(float(deviation), 8)
    gradient = highpass(scaled)
    context = [candidate.score * 3, deviation / 35, candidate.contrast]
    return np.concatenate((scaled[::2, ::2].ravel(), gradient[1::2, 1::2].ravel(),
                           context)).astype(np.float32)


@dataclass(frozen=True)
class LinearScorer:
    """Class-balanced ridge regression on aligned marker proposals."""

    coefficients: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, features, targets):
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets, dtype=np.float64)
        positives = int(targets.sum())
        negatives = len(targets) - positives
        if not positives or not negatives:
            raise ValueError("Linear scorer requires positives and negatives")
        weights = np.where(targets == 1, .5 / positives, .5 / negatives)
        means = weights @ features
        centered = features - means
        weighted = centered * weights[:, None]
        gram = centered.T @ weighted + .08 * np.eye(features.shape[1])
        coefficients = np.linalg.solve(gram, weighted.T @ (targets - .5))
        return cls(coefficients, float(.5 - means @ coefficients))

    def score(self, features):
        return features @ self.coefficients + self.intercept

    def save(self, path):
        np.savez(path, coefficients=self.coefficients, intercept=self.intercept)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(archive["coefficients"], float(archive["intercept"]))


def rerank(gray, candidates, model):
    if not candidates:
        return []
    descriptors = np.stack([aligned_features(gray, candidate) for candidate in candidates])
    scores = model.score(descriptors)
    ranked = [(candidate, float(score)) for candidate, score in zip(candidates, scores)]
    return sorted(ranked, key=lambda item: item[1], reverse=True)
