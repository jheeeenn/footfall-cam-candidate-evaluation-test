"""Native-pixel marker banks for smaller apparent badges."""

from math import sqrt
from statistics import median

import cv2

from .people import area
from .staff_evidence import MarkerSearch


def small_templates(prototypes, scales=(.50, .64, .78)):
    """Downsample exemplars with area integration and symmetric odd support."""
    templates = []
    for patch in prototypes:
        for scale in scales:
            width, height = (max(5, round(d * scale) // 2 * 2 + 1) for d in patch.shape[::-1])
            templates.append(cv2.resize(patch, (width, height), interpolation=cv2.INTER_AREA))
    return templates


class SmallMarkerSearch(MarkerSearch):
    """Require an anchor-quality match when only a few tag pixels are available."""

    def body_peaks(self, patch, values, template_ids, left, top, box):
        peaks = super().body_peaks(patch, values, template_ids, left, top, box)
        return [hit for hit in peaks if hit.correlation >= .885 and hit.shape >= .53]


class AdaptiveMarkerSearch:
    """Route a body ROI to one scale bank using its projected image size."""

    def __init__(self, prototypes, native_templates):
        self.native = MarkerSearch(native_templates)
        self.small = SmallMarkerSearch(small_templates(prototypes))
        # The marker should occupy only a small fraction of the measured body.
        self.cutoff = 3.5 * median(max(patch.shape) for patch in prototypes)

    def search_many(self, gray, boxes):
        output = [[] for _ in boxes]
        small = [i for i, box in enumerate(boxes) if sqrt(area(box)) < self.cutoff]
        smaller = set(small)
        normal = [i for i in range(len(boxes)) if i not in smaller]
        for bank, indices in ((self.native, normal), (self.small, small)):
            matches = bank.search_many(gray, [boxes[i] for i in indices])
            for index, peaks in zip(indices, matches, strict=True):
                output[index] = peaks
        return output
