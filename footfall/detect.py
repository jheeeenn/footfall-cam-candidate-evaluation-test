"""Write frame-level direct marker evidence for one local video."""

import argparse
from contextlib import ExitStack
import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from .foreground import AdaptiveForeground, find_prototype, load_prototypes, prototype_templates
from .marker import LinearScorer, MarkerMatcher, MotionRegions, rerank
from .video import decoded_frames, open_video


def detect(video, output, method, threshold, model_path=None):
    if video.resolve() == output.resolve():
        raise ValueError("Input and output must be different paths")
    if method in ("motion-linear", "foreground-prototype"):
        if model_path is None or not model_path.is_file():
            raise ValueError(f"{method} requires a trained local model via --model")
        if model_path.resolve() == output.resolve():
            raise ValueError("Model and output must be different paths")
        if method == "motion-linear":
            model = LinearScorer.load(model_path)
        else:
            templates = prototype_templates(load_prototypes(model_path))
    cv2.setNumThreads(1)
    foreground = AdaptiveForeground() if method == "foreground-prototype" else None
    matcher = None if foreground is not None else MarkerMatcher(
        enhance=method in ("motion-highpass", "motion-linear")
    )
    motion = MotionRegions() if method.startswith("motion-") else None
    output.parent.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        capture = stack.enter_context(open_video(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video backend did not report a positive frame rate")
        file = stack.enter_context(NamedTemporaryFile(
            mode="w", newline="", dir=output.parent, suffix=".tmp", delete=False
        ))
        temporary = Path(file.name)
        # Register cleanup before reading so partial decodes cannot publish partial reports.
        stack.callback(temporary.unlink, missing_ok=True)
        writer = csv.writer(file)
        writer.writerow(("frame_index", "timestamp_s", "marker_detected", "tag_x", "tag_y", "score"))
        for index, frame in decoded_frames(capture):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if foreground is not None:
                best = find_prototype(gray, foreground.update(gray), templates)
                ranked = [(best, best.score)] if best is not None else []
            else:
                regions = motion.update(gray) if motion is not None else None
                limit = 18 if method in ("motion-highpass", "motion-linear") else 1
                candidates = matcher.candidates(gray, regions, limit)
                if method == "motion-linear":
                    ranked = rerank(gray, candidates, model)
                else:
                    ranked = [(candidate, candidate.score) for candidate in candidates[:1]]
            candidate, score = ranked[0] if ranked else (None, None)
            accepted = score is not None and score >= threshold
            writer.writerow((index, f"{index/fps:.6f}", int(accepted),
                             candidate.x if accepted else "", candidate.y if accepted else "",
                             "" if score is None else f"{score:.8f}"))
        file.close()
        os.replace(temporary, output)
    return index + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=("global-raw", "motion-raw", "motion-highpass",
                                             "motion-linear", "foreground-prototype"), required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    try:
        count = detect(args.video, args.out, args.method, args.threshold, args.model)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {count} frame rows to {args.out}")


if __name__ == "__main__":
    main()
