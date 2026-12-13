"""Measure person proposal coverage against independently reviewed boxes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from footfall.foreground import AdaptiveForeground
from footfall.people import iou
from footfall.video import decoded_frames, open_video

from .assess_staff import csv_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("boxes", type=Path)
    parser.add_argument("caches", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    keys = ("x0", "y0", "x1", "y1")
    manual = {int(row["frame"]): tuple(float(row[key]) for key in keys)
              for row in csv_rows(args.boxes)}
    proposals = defaultdict(list)
    for path in args.caches:
        for row in csv_rows(path):
            proposals[int(row["frame"])].append((
                int(row["turn"]),float(row["score"]),tuple(float(row[key]) for key in keys)))
    motion = {}
    background = AdaptiveForeground()
    with open_video(args.video) as capture:
        for index, frame in decoded_frames(capture):
            foreground = background.update(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            if index in manual:
                motion[index] = foreground.components
    results = {}

    def describe(overlaps):
        return {"reference_boxes":len(overlaps), "iou_at_least_03":sum(v >= .3 for v in overlaps),
                "iou_at_least_05":sum(v >= .5 for v in overlaps), "median_iou":float(np.median(overlaps))}

    results["adaptive_foreground_raw_components"] = describe([
        max((iou(box, candidate) for candidate in motion[index]),default=0.)
        for index,box in manual.items()])
    for turns in ((0,), (2,), (0,2), (0,1,2,3)):
        for score in (.14,.20):
            results[f"yolox_{turns}_threshold_{score}"] = describe([
                max((iou(box, candidate) for turn,prob,candidate in proposals[index]
                     if turn in turns and prob >= score),default=0.)
                for index,box in manual.items()])
    report = json.dumps(results,indent=2)+"\n"
    args.out.write_text(report)
    print(report,end="")


if __name__ == "__main__":
    main()
