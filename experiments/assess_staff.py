"""Evaluate the end-to-end detector on local references and replay evidence ablations."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from footfall.foreground import load_prototypes, prototype_templates
from footfall.people import Person, center, iou, suppress
from footfall.staff import ScanConfig, identify, intervals, scan_video, write_results
from footfall.staff_evidence import EvidenceConfig, classify

from .evaluate import counts_report


def csv_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_people(paths, config):
    by_frame = defaultdict(list)
    for path in paths:
        for row in csv_rows(path):
            if int(row["turn"]) not in config.rotations:
                continue
            score = float(row["score"])
            if score >= config.person_score:
                box = tuple(float(row[k]) for k in ("x0", "y0", "x1", "y1"))
                by_frame[int(row["frame"])].append(Person(box, score))
    return {index: suppress(people) for index, people in by_frame.items()}


def references(directory, frames):
    labels = {}
    for row in csv_rows(directory / "intervals.csv"):
        for index in range(int(row["start_frame"]), int(row["end_frame"])+1):
            if index in labels:
                raise ValueError(f"Overlapping reference intervals at {index}")
            labels[index] = row
    if labels.keys() != set(range(frames)):
        raise ValueError("Reference intervals do not cover exactly the input video")
    boxes = {int(row["frame"]): tuple(int(row[k]) for k in ("x0","y0","x1","y1"))
             for row in csv_rows(directory / "person_boxes.csv")}
    return labels, boxes


def presence_metrics(indices, prediction):
    counts = Counter((state == "present", bool(prediction.get(frame)))
                     for frame, state in indices if state != "unknown")
    tp, fp, fn, tn = (counts[True,True], counts[False,True],
                      counts[True,False], counts[False,False])
    result = counts_report(tp, fp, fn, tn)
    if tp + fp + fn + tn == 0:
        return None
    if fp + tn == 0:
        # With only labeled positives, the benchmark cannot estimate precision/F1.
        result["precision"] = result["f1"] = None
    return result


def assess(prediction, labels, boxes, original):
    center_errors, overlaps = [], []
    localized = 0
    wrong_or_extra = 0
    for index, box in boxes.items():
        points = prediction.get(index, ())
        if not points or points is True:
            continue
        distances = [np.linalg.norm(center(item.observation.box) - center(box)) for item in points]
        best = int(np.argmin(distances))
        distance = float(distances[best])
        center_errors.append(distance)
        overlaps.append(iou(box, points[best].observation.box))
        localized += distance <= 50
        wrong_or_extra += len(points) - int(distance <= 50)
    return {
        "legacy": {split: presence_metrics(((int(row["frame"]), row["presence"]) for row in original
                                           if row["split"] == split), prediction)
                   for split in ("dev", "heldout")},
        "expanded": presence_metrics(((index, row["presence"]) for index,row in labels.items()), prediction),
        "segments": {segment: presence_metrics(((index,row["presence"]) for index,row in labels.items()
                                                if row["segment"] == segment), prediction)
                     for segment in dict.fromkeys(row["segment"] for row in labels.values())},
        "xy": {"reference_count": len(boxes), "returned": len(center_errors),
               "within_50_px": localized, "wrong_or_extra": wrong_or_extra,
               "precision_at_50_px": (localized/(localized+wrong_or_extra)
                                       if localized+wrong_or_extra else None),
               "recall_at_50_px": localized/len(boxes) if boxes else None,
               "median_error_px": float(np.median(center_errors)) if center_errors else None,
               "p90_error_px": float(np.percentile(center_errors,90)) if center_errors else None,
               "median_box_iou": float(np.median(overlaps)) if overlaps else None},
        "positive_frames": sum(bool(rows) for rows in prediction.values()),
        "positive_intervals": list(intervals(bool(prediction.get(i)) for i in sorted(labels))),
    }


def compare_proposals(scan, original, prediction, radius=7):
    counts = Counter()
    for row in original:
        if row["visibility"] != "visible":
            continue
        key = row["split"]
        frame = int(row["frame"])
        if frame >= len(scan.timestamps):
            continue
        counts[key,"visible"] += 1
        x, y, w, h = (int(row[k]) for k in ("x", "y", "w", "h"))
        tag = (x+(w-1)/2, y+(h-1)/2)
        if any(item.marker and np.linalg.norm(np.asarray((item.marker.x,item.marker.y))-tag) <= radius
               for item in prediction.get(frame, ())):
            counts[key,"confirmed_direct"] += 1
        for track in scan.tracks + scan.motion_tracks:
            body = next((obs for obs in track.observations if obs.frame == frame), None)
            if body is None:
                continue
            if any(np.linalg.norm(np.asarray((hit.x,hit.y))-tag) <= radius for hit in body.candidates):
                counts[key,"proposal"] += 1
                break
    return {split: {k: counts[split,k] for k in ("visible","confirmed_direct","proposal")}
            for split in ("dev","heldout")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("marker_model", type=Path)
    parser.add_argument("reference", type=Path, help="Directory holding expanded intervals and person boxes")
    parser.add_argument("original_reference", type=Path)
    parser.add_argument("baseline_csv", type=Path)
    parser.add_argument("--person-cache", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", choices=("foreground","person","hybrid","fusion"), default="fusion")
    parser.add_argument("--rotations", type=int, nargs="+", default=[0,2])
    parser.add_argument("--no-flow", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--weak-anchor", action="store_true", help="Reproduce the first tracking pilot")
    args = parser.parse_args()
    cv2.setNumThreads(4)
    start = perf_counter()
    config = ScanConfig(rotations=tuple(args.rotations), use_flow=not args.no_flow,
                        use_foreground=args.source != "person",
                        foreground_only=args.source == "foreground", motion_fallback=args.source == "fusion")
    cache = load_people(args.person_cache, config) if args.person_cache else None
    proposals = (lambda index: cache.get(index, [])) if cache is not None else None
    scan = scan_video(args.video, prototype_templates(load_prototypes(args.marker_model)),
                      config, proposals=proposals)
    labels, boxes = references(args.reference, len(scan.timestamps))
    original = csv_rows(args.original_reference)
    m1 = {int(row["frame_index"]): True for row in csv_rows(args.baseline_csv)
          if row["marker_detected"] == "1"}
    fixed = EvidenceConfig()
    if args.weak_anchor:
        fixed = replace(fixed, anchor_correlation=-1, anchor_shape=-1)
    prediction = identify(scan, fixed)
    variants = {
        "offline": prediction, "causal": identify(scan, fixed, "causal"),
        "one_peak": identify(scan, replace(fixed, proposals=1)),
        "no_shape_gate": identify(scan, replace(fixed, shape_threshold=-1, anchor_shape=-1)),
        "without_stationary_bridge": identify(scan, fixed, bridge=False),
        "primary_track_only": classify(scan.tracks, scan.fps, fixed),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "scan_seconds_with_cached_detector": perf_counter()-start,
        "scan_configuration": asdict(config),
        "evidence_configuration": asdict(fixed),
        "track_count_unclassified": len(scan.tracks) + len(scan.motion_tracks),
        "scan_stages": scan.stage_seconds,
        "marker_checks_on_original_visible_frames": compare_proposals(scan, original, prediction),
        "m1": assess(m1, labels, boxes, original),
        **{name: assess(results, labels, boxes, original) for name, results in variants.items()}
    }
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_results(args.video, args.out, scan, prediction, args.render)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
