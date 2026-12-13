"""Measure field-of-view luminance and native dimensions of manual marker boxes."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from footfall.video import decoded_frames, open_video


def describe(values):
    return dict(zip(("min", "median", "max"),
                    (round(float(value), 2) for value in
                     (min(values), np.median(values), max(values)))))


def measure(video, reference, out):
    out.mkdir(parents=True, exist_ok=True)
    with reference.open(newline="") as file:
        boxes = {int(row["frame"]): row for row in csv.DictReader(file)
                 if row["visibility"] == "visible"}
    markers, luminance = [], []
    timestamp_errors = []
    with open_video(video) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        for index, frame in decoded_frames(capture):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC)
            luminance.append((index, round(float(gray.mean()), 2), timestamp))
            if fps > 0:
                timestamp_errors.append(abs(timestamp - 1000 * index / fps))
            if index not in boxes:
                continue
            row = boxes[index]
            x, y, w, h = (int(row[key]) for key in ("x", "y", "w", "h"))
            patch = gray[y:y+h, x:x+w]
            if patch.shape != (h, w) or min(x, y, w, h) < 0:
                raise ValueError(f"Reference box outside frame {index}")
            low, median, high = np.percentile(patch, (5, 50, 95))
            markers.append((index, w, h, row["appearance"],
                            round(float(high - low), 1), round(float(median), 1)))
    if len(markers) != len(boxes):
        raise ValueError("Reference contains visible frames outside the video")

    with (out / "marker-properties.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "width_px", "height_px", "appearance",
                         "gray_p95_minus_p5", "gray_median"))
        writer.writerows(markers)
    with (out / "luminance.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "gray_mean", "timestamp_ms"))
        writer.writerows(luminance)
    summary = {"maximum_backend_vs_nominal_timestamp_delta_ms":
               round(max(timestamp_errors), 6) if timestamp_errors else None}
    for appearance in ("light", "dark"):
        rows = [row for row in markers if row[3] == appearance]
        if rows:
            summary[appearance] = {
                "count": len(rows), "width": describe([row[1] for row in rows]),
                "height": describe([row[2] for row in rows]),
                "contrast_p95_minus_p5": describe([row[4] for row in rows]),
            }
    report = json.dumps(summary, indent=2) + "\n"
    (out / "properties.json").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measure(args.video, args.reference, args.out)


if __name__ == "__main__":
    main()
