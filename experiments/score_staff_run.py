"""Score completed staff CLI outputs without running inference a second time."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from footfall.staff_evidence import Staff
from footfall.tracking import Observation

from .assess_staff import assess, csv_rows, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("reference_directory", type=Path)
    parser.add_argument("original_reference", type=Path)
    parser.add_argument("m1_csv", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.result_directory
    frames = csv_rows(root / "frames.csv")
    if [int(row["frame_index"]) for row in frames] != list(range(len(frames))):
        raise ValueError("Invalid frame numbering in result")
    points = defaultdict(list)
    for row in csv_rows(root / "staff.csv"):
        index = int(row["frame_index"])
        box = tuple(float(row[key]) for key in ("x0", "y0", "x1", "y1"))
        observation = Observation(index, box, row["location_source"], 0)
        points[index].append(Staff(int(row["track_id"]), observation, None))
    if any(int(row["staff_count"]) != len(points.get(index, ()))
           or int(row["staff_present"]) != bool(points.get(index))
           for index,row in enumerate(frames)):
        raise ValueError("Frame and track reports disagree")
    labels, boxes = references(args.reference_directory, len(frames))
    legacy = csv_rows(args.original_reference)
    m1 = {int(row["frame_index"]): True for row in csv_rows(args.m1_csv)
          if row["marker_detected"] == "1"}
    evaluation = {
        "m1": assess(m1, labels, boxes, legacy),
        "final": assess(points, labels, boxes, legacy),
        "multiple_predicted_staff_frames": sum(len(people) > 1 for people in points.values()),
        "runtime": json.loads((root / "summary.json").read_text()),
    }
    report = json.dumps(evaluation,indent=2)+"\n"
    args.out.write_text(report)
    print(report,end="")


if __name__ == "__main__":
    main()
