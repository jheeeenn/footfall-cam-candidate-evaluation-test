"""Cache offline person boxes by orientation for controlled comparisons."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2

from footfall.people import YoloPeople
from footfall.video import decoded_frames, open_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=int, default=2)
    parser.add_argument("--turns", type=int, nargs="+", default=[0, 2], choices=range(4))
    parser.add_argument("--stop", type=int)
    args = parser.parse_args()
    if args.step <= 0:
        parser.error("--step must be positive")
    cv2.setNumThreads(4)
    detector = YoloPeople(args.model, threshold=.14, rotations=())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with open_video(args.video) as capture, args.out.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "turn", "score", "x0", "y0", "x1", "y1"))
        for index, frame in decoded_frames(capture):
            if args.stop is not None and index >= args.stop:
                break
            if index % args.step:
                continue
            for turn in args.turns:
                for person in detector.one_view(frame, turn):
                    writer.writerow((index, turn, person.confidence, *person.box))
    print(f"Person proposal pass took {perf_counter()-start:.2f} seconds")


if __name__ == "__main__":
    main()
