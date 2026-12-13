"""Fit on development observations or score the frozen methods on held-out labels."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from footfall.foreground import (AdaptiveForeground, find_prototype, load_prototypes,
                                 marker_patch, prototype_templates, save_prototypes)
from footfall.marker import LinearScorer, MarkerMatcher, MotionRegions, aligned_features
from footfall.video import contact_sheet, decoded_frames, open_video

METHODS = ("global-raw", "motion-raw", "motion-highpass", "motion-linear",
           "foreground-prototype")
RADIUS = 7


@dataclass(frozen=True)
class Reference:
    frame: int
    sequence: str
    appearance: str
    visibility: str
    presence: str
    box: tuple[int, ...]

    def distance(self, candidate):
        if not self.box or candidate is None:
            return None
        x, y, w, h = self.box
        return math.hypot(candidate.x - (x + (w - 1) / 2),
                          candidate.y - (y + (h - 1) / 2))


def load_reference(path, split):
    references = {}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["split"] != split:
                continue
            frame = int(row["frame"])
            if frame in references:
                raise ValueError(f"Duplicate reference for frame {frame}")
            box = tuple(int(row[key]) for key in ("x", "y", "w", "h")) if row["x"] else ()
            if bool(box) != (row["visibility"] == "visible"):
                raise ValueError(f"Invalid reference box at frame {frame}")
            references[frame] = Reference(frame, row["sequence"], row["appearance"],
                                          row["visibility"], row["presence"], box)
    if not references:
        raise ValueError(f"No references for {split}")
    return references


def extract(video, references, methods, prototype_banks):
    raw, enhanced, motion = MarkerMatcher(), MarkerMatcher(enhance=True), MotionRegions()
    background = AdaptiveForeground() if prototype_banks else None
    times = Counter()
    samples = {}
    with open_video(video) as capture:
        for index, frame in decoded_frames(capture):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            regions = motion.update(gray)
            if background is not None:
                start = perf_counter()
                foreground = background.update(gray)
                times["foreground_update_all_frames"] += perf_counter() - start
            if index not in references:
                continue
            sample = {"reference": references[index], "regions": regions}
            for method in methods:
                if method == "motion-linear":
                    continue
                start = perf_counter()
                if method == "foreground-prototype":
                    sequence = references[index].sequence
                    bank = prototype_banks.get(sequence, prototype_banks.get(None))
                    best = find_prototype(gray, foreground, bank)
                    candidates = [best] if best is not None else []
                    if references[index].box:
                        x, y, w, h = references[index].box
                        sample["foreground_center"] = bool(foreground.mask[y+h//2, x+w//2])
                else:
                    search = None if method == "global-raw" else regions
                    limit = 18 if method == "motion-highpass" else 1
                    matcher = enhanced if method == "motion-highpass" else raw
                    candidates = matcher.candidates(gray, search, limit)
                times[method] += perf_counter() - start
                sample[method] = candidates
            if "motion-linear" in methods:
                start = perf_counter()
                sample["features"] = np.asarray([
                    aligned_features(gray, candidate) for candidate in sample["motion-highpass"]
                ], dtype=np.float32)
                times["features"] += perf_counter() - start
            samples[index] = sample
            if len(samples) % 25 == 0:
                print(f"Processed {len(samples)}/{len(references)} labeled frames", flush=True)
    missing = references.keys() - samples.keys()
    if missing:
        raise ValueError(f"Reference frame outside video: {min(missing)}")
    return samples, times


def collect_prototypes(video, references):
    prototypes = []
    with open_video(video) as capture:
        for index, frame in decoded_frames(capture):
            reference = references.get(index)
            if reference is not None and reference.box:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                prototypes.append((reference.sequence, marker_patch(gray, reference.box)))
    if not prototypes:
        raise ValueError("No visible development markers for prototype extraction")
    return prototypes


def fit(samples):
    rows, targets = [], []
    for sample in samples:
        reference = sample["reference"]
        if reference.visibility == "unknown":
            continue
        for candidate, features in zip(sample["motion-highpass"], sample["features"]):
            distance = reference.distance(candidate)
            if distance is not None and RADIUS < distance <= 14:
                continue  # Uncertain near misses are weak negative training labels.
            rows.append(features)
            targets.append(1 if distance is not None and distance <= RADIUS else 0)
    counts = Counter(targets)
    if len(counts) < 2:
        raise ValueError(f"Too few localized proposals to fit both classes: {counts}")
    model = LinearScorer.fit(rows, targets)
    return model, counts


def rank_samples(samples, methods, model=None):
    predictions = {method: {} for method in methods}
    for index, sample in samples.items():
        for method in methods:
            if method == "motion-linear":
                candidates = sample["motion-highpass"]
                if len(candidates):
                    scores = model.score(sample["features"])
                    best = int(scores.argmax())
                    predictions[method][index] = (candidates[best], float(scores[best]))
                    continue
            else:
                candidates = sample[method]
                if candidates:
                    predictions[method][index] = (candidates[0], candidates[0].score)
                    continue
            predictions[method][index] = (None, -math.inf)
    return predictions


def grouped_predictions(samples):
    by_sequence = {}
    for index, sample in samples.items():
        by_sequence.setdefault(sample["reference"].sequence, {})[index] = sample
    predictions = {}
    for sequence, validation in by_sequence.items():
        training = [sample for other, rows in by_sequence.items() if other != sequence
                    for sample in rows.values()]
        model, _ = fit(training)
        predictions.update(rank_samples(validation, ("motion-linear",), model)["motion-linear"])
    return predictions


def counts_report(tp, fp, fn, tn):
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0,
                recall=tp/(tp+fn) if tp+fn else 0,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)


def metrics(references, predictions, threshold):
    direct = Counter()
    presence = Counter()
    localized = Counter()
    by_appearance = Counter()
    errors = []
    for index, truth in references.items():
        candidate, score = predictions[index]
        declared = candidate is not None and score >= threshold
        if truth.presence != "unknown":
            presence[truth.presence == "present", declared] += 1
        if truth.visibility == "unknown":
            continue
        visible = truth.visibility == "visible"
        direct[visible, declared] += 1
        if visible:
            distance = truth.distance(candidate) if declared else None
            correct = distance is not None and distance <= RADIUS
            by_appearance[(truth.appearance, "total")] += 1
            by_appearance[(truth.appearance, "localized")] += correct
            localized["tp" if correct else "fn"] += 1
            if correct:
                errors.append(distance)
            elif declared:
                localized["fp"] += 1
                localized["wrong_position"] += 1
        elif declared:
            localized["fp"] += 1
        else:
            localized["tn"] += 1

    def binary(counts):
        return counts_report(counts[True, True], counts[False, True],
                             counts[True, False], counts[False, False])

    summary = {
        "visible_frame": binary(direct),
        "presence_as_proxy": binary(presence),
        "localized": counts_report(*(localized[key] for key in ("tp", "fp", "fn", "tn"))),
        "wrong_position": localized["wrong_position"],
        "median_localized_error_px": float(np.median(errors)) if errors else None,
        "visible_by_appearance": {
            appearance: {field: by_appearance[appearance, field] for field in ("total", "localized")}
            for appearance in ("light", "dark")
        },
    }
    return summary


def choose_threshold(references, predictions):
    scores = sorted({score for _, score in predictions.values() if math.isfinite(score)})
    if not scores:
        return 1.0
    thresholds = scores + [scores[-1] + .001]
    def objective(threshold):
        result = metrics(references, predictions, threshold)["localized"]
        return result["f1"], result["precision"], threshold
    return max(thresholds, key=objective)


def diagnostic_sheets(video, references, predictions, thresholds, output):
    """Save local, context-preserving views that distinguish manual and predicted centers."""
    output.mkdir(exist_ok=True)
    for method, results in predictions.items():
        selected = {}
        examples = Counter()
        threshold = thresholds[method]
        for index, reference in references.items():
            if reference.visibility == "unknown":
                continue
            candidate, score = results[index]
            accepted = candidate is not None and score >= threshold
            distance = reference.distance(candidate) if accepted else None
            if distance is not None and distance <= RADIUS:
                label = "TP"
            elif reference.box and accepted:
                label = "WRONG"
            elif reference.box:
                label = "MISS"
            elif accepted:
                label = "FP"
            else:
                continue
            if examples[label] < 4:
                selected[index] = (label, reference, candidate, accepted, score)
                examples[label] += 1
        if not selected:
            continue
        tiles = []
        with open_video(video) as capture:
            for index, frame in decoded_frames(capture):
                if index not in selected:
                    continue
                label, reference, candidate, accepted, score = selected[index]
                views = []
                for is_reference in (True, False):
                    if is_reference and reference.box:
                        x, y, w, h = reference.box
                        center = (x + w//2, y + h//2)
                    elif not is_reference and candidate:
                        center = (candidate.x, candidate.y)
                    else:
                        views.append(np.full((150, 165, 3), 24, np.uint8))
                        continue
                    view = cv2.getRectSubPix(frame, (55, 50), center)
                    view = cv2.resize(view, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
                    if is_reference:
                        cv2.rectangle(view, (82-w*3//2, 75-h*3//2), (82+w*3//2, 75+h*3//2),
                                      (80, 235, 95), 1)
                    else:
                        color = (40, 135, 255) if accepted else (170, 170, 170)
                        cv2.drawMarker(view, (82, 75), color, cv2.MARKER_CROSS, 32, 1)
                    views.append(view)
                tiles.append((f"{index} {label} {score:.2f}   ref / proposal",
                              np.hstack(views)))
                if len(tiles) == len(selected):
                    break
        contact_sheet(output / f"{method}.png", tiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--split", choices=("dev", "heldout"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--sheets", action="store_true")
    args = parser.parse_args()
    if "motion-linear" in args.methods and "motion-highpass" not in args.methods:
        parser.error("motion-linear requires motion-highpass proposals")
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    args.out.mkdir(parents=True, exist_ok=True)
    references = load_reference(args.reference, args.split)
    reference_sha = hashlib.sha256(args.reference.read_bytes()).hexdigest()

    if args.split == "heldout":
        frozen = json.loads(args.freeze.read_text())
        if frozen["reference_sha256"] != reference_sha:
            parser.error("Reference changed after the development freeze")
        if not set(args.methods).issubset(frozen["thresholds"]):
            parser.error("Requested method has no frozen configuration")
    elif args.freeze.exists():
        parser.error("Freeze file already exists. Use a new path for a new experiment.")

    start = perf_counter()
    banks = {}
    if "foreground-prototype" in args.methods:
        prototype_path = args.freeze.with_suffix(".prototypes.npz")
        if args.split == "dev":
            prototypes = collect_prototypes(args.video, references)
            for sequence in {ref.sequence for ref in references.values()}:
                banks[sequence] = prototype_templates(
                    [patch for group, patch in prototypes if group != sequence])
            save_prototypes(prototype_path, [patch for _, patch in prototypes])
        else:
            banks[None] = prototype_templates(load_prototypes(prototype_path))
    samples, times = extract(args.video, references, args.methods, banks)
    methods_without_linear = [method for method in args.methods if method != "motion-linear"]
    predictions = rank_samples(samples, methods_without_linear)
    linear_counts = None
    linear_path = args.freeze.with_suffix(".linear.npz")
    if "motion-linear" in args.methods:
        start_linear = perf_counter()
        if args.split == "dev":
            predictions["motion-linear"] = grouped_predictions(samples)
            model, linear_counts = fit(samples.values())
            model.save(linear_path)
        else:
            model = LinearScorer.load(linear_path)
            predictions.update(rank_samples(samples, ("motion-linear",), model))
        times["linear_fit_or_rank"] = perf_counter() - start_linear

    if args.split == "dev":
        thresholds = {method: choose_threshold(references, results)
                      for method, results in predictions.items()}
        args.freeze.write_text(json.dumps(
            {"reference_sha256": reference_sha, "thresholds": thresholds,
             "localization_radius_px": RADIUS}, indent=2) + "\n")
    else:
        thresholds = frozen["thresholds"]

    summary = {
        "split": args.split, "references": len(references), "reference_sha256": reference_sha,
        "localization_radius_px": RADIUS,
        "visibility_counts": Counter(ref.visibility for ref in references.values()),
        "presence_counts": Counter(ref.presence for ref in references.values()),
        "recognition_seconds": dict(times), "wall_seconds_before_diagnostics": perf_counter() - start,
    }
    if linear_counts:
        summary["linear_training_candidates"] = dict(linear_counts)
    oracle = Counter()
    for sample in samples.values():
        truth = sample["reference"]
        if not truth.box:
            continue
        x, y, w, h = truth.box
        cx, cy = x + w/2, y + h/2
        oracle["visible"] += 1
        oracle["motion_regions_contain_reference"] += any(
            x0 <= cx < x1 and y0 <= cy < y1 for x0,y0,x1,y1 in sample["regions"])
        if "motion-highpass" in sample:
            oracle["highpass_proposal_within_radius"] += any(
                truth.distance(candidate) <= RADIUS for candidate in sample["motion-highpass"])
        if "foreground_center" in sample:
            oracle["adaptive_foreground_contains_reference"] += sample["foreground_center"]
    summary["proposal_coverage"] = dict(oracle)
    summary["methods"] = {
        method: {"threshold": thresholds[method], **metrics(references, results, thresholds[method])}
        for method, results in predictions.items()
    }
    with (args.out / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame","sequence","presence","visibility","appearance","method",
                         "x","y","score","accepted","distance_px"))
        for method, results in predictions.items():
            for index, (candidate, score) in results.items():
                ref = references[index]
                writer.writerow((index, ref.sequence, ref.presence, ref.visibility, ref.appearance,
                                 method, candidate.x if candidate else "", candidate.y if candidate else "",
                                 score if candidate else "", int(score >= thresholds[method]),
                                 ref.distance(candidate)))
    report = json.dumps(summary, indent=2) + "\n"
    (args.out / "metrics.json").write_text(report)
    print(report, end="")
    if args.sheets:
        diagnostic_sheets(args.video, references, predictions, thresholds, args.out / "review")


if __name__ == "__main__":
    main()
