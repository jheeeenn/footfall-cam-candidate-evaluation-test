"""Detect staff in a local video and write predictions, intervals and overlays."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from .association import (
    bridge_short_gaps, join_fragments, localize_reacquisitions, reconcile_motion,
    remove_stale_tails,
)
from .backward import recover_approach
from .foreground import AdaptiveForeground, load_prototypes, prototype_templates
from .fusion import linked_ids, merge_branches
from .marker_scale import AdaptiveMarkerSearch, SmallMarkerSearch, small_templates
from .orientation import NATIVE, VIEWS, Orientation, choose_orientation
from .people import YoloPeople, center
from .persistence import (
    Predictions, continue_corroborated, continue_detectors, continue_marker_handoffs,
    continue_transferred_motion,
)
from .staff_evidence import EvidenceConfig, MarkerSearch, assign_hits, classify
from .stationary import continue_stationary
from .tracking import BodyTracker
from .video import decoded_frames, open_video
from .visualization import overlay

MARKER_MODEL = Path("models/staff_marker_prototypes.npz")
PERSON_MODEL = Path("models/object_detection_yolox_2022nov.onnx")
ASSET_CHECKSUMS = {
    "marker": "61ac9f5ba3624046debf6db14e99152bd383b2303adafc7c39bfd4629640ae91",
    "person": "c5c2d13e59ae883e6af3b45daea64af4833a4951c92d116ec270d9ddbe998063",
}


class TerminalProgress:
    """Rate-limited stderr reporting that leaves stdout available for JSON."""

    def __init__(self):
        self.started = self.last = perf_counter()

    def stage(self, message):
        print(message, file=sys.stderr, flush=True)
        self.started = self.last = perf_counter()

    def frames(self, stage, done, total, *, final=False):
        now = perf_counter()
        if not final and now-self.last < 1.5:
            return
        count = f"{done}/{total}" if total else str(done)
        speed = done / max(.001, now-self.started)
        print(f"{stage} {count} frames · {speed:.1f} FPS", file=sys.stderr, flush=True)
        self.last = now


@dataclass(frozen=True)
class ScanConfig:
    detector_step: int = 2
    marker_step: int = 2
    person_score: float = .20
    rotations: tuple[int, ...] = (0, 2)
    use_flow: bool = True
    use_foreground: bool = True
    foreground_only: bool = False
    motion_fallback: bool = True
    time_aware: bool = False


@dataclass
class Scan:
    fps: float
    size: tuple[int, int]
    timestamps: list[float]
    quality: list[bool]
    tracks: list
    motion_tracks: list
    stage_seconds: dict
    orientation: Orientation = NATIVE
    time_aware: bool = False


def sample_due(index, fps, legacy_step, time_aware):
    if not time_aware:
        return index % legacy_step == 0
    increment = min(1., 25. / (legacy_step * fps))
    return math.floor(index * increment + 1e-9) > math.floor((index - 1) * increment + 1e-9)


class ExposureGuard:
    def __init__(self):
        self.level = None

    def update(self, gray):
        sample = gray[::8, ::8]
        median = float(np.median(sample))
        prior = self.level
        if prior is None:
            self.level = median
            return False
        low = median < max(10., .34 * prior) and median < prior - 23
        flash = abs(median-prior) > 44
        self.level = .92 * prior + .08 * median if low else .78 * prior + .22 * median
        return low or flash


def scan_video(video, templates, config, detector=None, proposals=None, progress=None, *,
               orientation=NATIVE, searcher=None):
    if not config.foreground_only and detector is None and proposals is None:
        raise ValueError("Supply a local person detector")
    with open_video(video) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or not math.isfinite(fps):
            raise ValueError("Video backend did not report a positive frame rate")
        advertised_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        total = int(advertised_frames) if math.isfinite(advertised_frames) and advertised_frames > 0 else None
        tracker = BodyTracker(fps, config.use_flow, config.use_foreground, config.foreground_only)
        alternate = (BodyTracker(fps, use_flow=config.use_flow, foreground_only=True)
                     if config.motion_fallback and config.use_foreground and not config.foreground_only
                     else None)
        background = AdaptiveForeground(fps if config.time_aware else None)
        exposure = ExposureGuard()
        searcher = searcher if searcher is not None else MarkerSearch(templates)
        timestamps, quality = [], []
        timings = Counter()
        size = None
        for index, image in decoded_frames(capture, orientation):
            native_size = image.shape[1], image.shape[0]
            if size is None and progress is not None:
                frame_hint = f" · {total} frames declared" if total else ""
                progress.stage(f"Video {native_size[0]}×{native_size[1]} · {fps:g} FPS{frame_hint}")
            if size is not None and native_size != size:
                raise ValueError("Video dimensions changed during decode")
            size = native_size
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            bad = exposure.update(gray)
            start = perf_counter()
            view = background.update(gray) if config.use_foreground and not bad else None
            timings["foreground"] += perf_counter() - start
            start = perf_counter()
            people = []
            if not config.foreground_only and not bad and sample_due(
                index, fps, config.detector_step, config.time_aware
            ):
                people = proposals(index) if proposals is not None else detector.detect(image)
            timings["person_detector"] += perf_counter() - start
            start = perf_counter()
            observations = tracker.update(index, gray, people, view.components if view else (), bad)
            backup = (alternate.update(index, gray, [], view.components if view else (), bad)
                      if alternate else ())
            timings["tracking"] += perf_counter() - start
            start = perf_counter()
            if not bad and sample_due(index, fps, config.marker_step, config.time_aware):
                assign_hits(gray, searcher, observations, backup)
            timings["marker_search"] += perf_counter() - start
            value = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(value) or value < 0 or (timestamps and value <= timestamps[-1]):
                value = timestamps[-1] + 1/fps if timestamps else index/fps
            timestamps.append(value)
            quality.append(bad)
            if progress is not None:
                progress.frames("Processed", index+1, total)
        if progress is not None:
            progress.frames("Processed", len(timestamps), total, final=True)
        tracks, motion_tracks = tracker.tracks(), alternate.tracks() if alternate else []
        offset = max((track.id for track in tracks), default=0)
        for track in motion_tracks:
            track.id += offset
        return Scan(fps, size, timestamps, quality, tracks, motion_tracks, dict(timings),
                    orientation, config.time_aware)


def identify(scan, evidence, mode="offline", bridge=True, *, video=None, corroborated=False):
    person = classify(scan.tracks, scan.fps, evidence, mode)
    result = person
    transfers = []
    aliases = None
    offline = mode == "offline"
    if scan.motion_tracks:
        # Foreground blobs can cover more than one body. Use a stricter marker floor.
        motion_evidence = replace(evidence,threshold=max(evidence.threshold,evidence.motion_threshold))
        motion = classify(scan.motion_tracks,scan.fps,motion_evidence,mode)
        claims = []
        if offline:
            motion, claims = reconcile_motion(person,motion,scan.tracks,scan.motion_tracks,
                                              scan.fps,evidence)
        aliases = linked_ids(person,motion,scan.fps,evidence) if offline else None
        result = merge_branches(person,motion,scan.tracks,scan.fps,evidence,
                                offline=offline,stationary=bridge,aliases=aliases)
        if offline:
            transfers = localize_reacquisitions(
                result,claims,person,motion,scan.tracks,aliases,scan.fps,evidence
            )
            joins = remove_stale_tails(result,scan.fps)
            joins += bridge_short_gaps(result,scan.tracks,scan.motion_tracks,aliases,
                                       scan.fps,evidence,scan.quality)
            join_fragments(result,joins)
    obscured = {frame for frame, weak in enumerate(scan.quality) if weak}
    result = Predictions({frame:rows for frame,rows in result.items()
                          if frame not in obscured}, obscured)
    if offline:
        recent_transfers = (continue_marker_handoffs(result, person, scan, aliases or {}, evidence)
                            if corroborated and scan.motion_tracks else [])
        continue_detectors(result,scan.tracks,scan.fps,scan.quality,evidence)
        motion_ends = continue_transferred_motion(result,transfers,scan)
        if recent_transfers:
            continue_transferred_motion(result, recent_transfers, scan, motion_seconds=.28)
        if video is not None:
            recover_approach(video,result,scan,evidence)
            if bridge:
                continue_stationary(video,result,motion_ends,scan)
        if corroborated:
            # A rejected handoff is not a new seed elsewhere in the fallback graph.
            blocked = {row.track_id for _, seed in (*transfers, *recent_transfers)
                       for row in result.get(seed.frame, ()) if row.observation is seed}
            new_ends = continue_corroborated(result, scan, evidence, blocked)
            renewed = {identity for identity, route in new_ends if any(
                body.source == "person" for body in route[-max(2, round(.30 * scan.fps)):]
            )}
            if renewed:
                continue_detectors(result, scan.tracks, scan.fps, scan.quality, evidence, renewed)
            if video is not None and bridge and new_ends:
                continue_stationary(video, result, new_ends, scan)
    return result


def intervals(frames):
    """Yield inclusive start/end indices for each consecutive positive run."""
    start = None
    for index, present in enumerate(frames):
        if present and start is None:
            start = index
        elif not present and start is not None:
            yield start, index-1
            start = None
    if start is not None:
        yield start, index


def input_claims(confirmed, orientation, size):
    """Map the public geometry after every offline continuation pass."""
    result = Predictions({}, getattr(confirmed, "unresolved", ()))
    for frame, rows in confirmed.items():
        converted = []
        for claim in rows:
            box = orientation.to_input_box(claim.observation.box, size)
            body = replace(claim.observation, box=box)
            marker = claim.marker
            if marker is not None:
                x, y = orientation.to_input_pixel(marker.x, marker.y, size)
                marker = replace(marker, x=x, y=y)
            converted.append(replace(claim, observation=body, marker=marker))
        result[frame] = converted
    return result


def write_results(video, destination, scan, confirmed, render=True, progress=None):
    orientation = getattr(scan, "orientation", NATIVE)
    size = orientation.size(scan.size)
    if orientation != NATIVE:
        confirmed = input_claims(confirmed, orientation, size)
    unresolved = getattr(confirmed, "unresolved", ())
    people_count = [len(confirmed.get(frame, ())) for frame in range(len(scan.timestamps))]
    spans = list(intervals(people_count))
    sources = Counter()
    with (destination / "frames.csv").open("w", newline="") as frame_file, (
        destination / "staff.csv"
    ).open("w", newline="") as staff_file:
        frames, staff = csv.writer(frame_file), csv.writer(staff_file)
        frames.writerow(("frame_index", "timestamp_s", "staff_present", "staff_count", "evidence",
                         "exposure_interruption"))
        staff.writerow(("frame_index", "timestamp_s", "track_id", "x", "y", "x0", "y0", "x1", "y1",
                        "location_source", "evidence", "tag_x", "tag_y", "tag_score", "shape_score"))
        for index, timestamp in enumerate(scan.timestamps):
            people = sorted(confirmed.get(index, ()), key=lambda item: item.track_id)
            ts = f"{timestamp:.6f}"
            evidence = "marker" if any(p.marker for p in people) else "inferred" if people else (
                "unresolved" if scan.quality[index] or index in unresolved else "none")
            frames.writerow((index, ts, int(bool(people)), len(people), evidence, int(scan.quality[index])))
            for person in people:
                box = person.observation.box
                location = (f"{coordinate:.2f}" for coordinate in (*center(box), *box))
                marker = person.marker
                sources[person.observation.source] += 1
                staff.writerow((index, ts, person.track_id, *location, person.observation.source,
                                "marker" if marker else "inferred",
                                marker.x if marker else "", marker.y if marker else "",
                                f"{marker.correlation:.5f}" if marker else "",
                                f"{marker.shape:.5f}" if marker else ""))
    with (destination / "intervals.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("start_frame", "end_frame", "start_s", "end_s", "frame_count"))
        for first, last in spans:
            writer.writerow((first, last, f"{scan.timestamps[first]:.6f}",
                             f"{scan.timestamps[last]:.6f}", last-first+1))
    if render:
        if progress is not None:
            progress.stage("Rendering annotated video")
        pad_x, pad_y = (dimension % 2 for dimension in size)
        render_size = (size[0]+pad_x, size[1]+pad_y)
        writer = cv2.VideoWriter(str(destination / "annotated.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), scan.fps, render_size)
        if not writer.isOpened():
            raise ValueError("Could not open the MP4 annotation writer")
        try:
            with open_video(video) as capture:
                for frame, image in decoded_frames(capture):
                    overlay(image, confirmed.get(frame, ()), scan.quality[frame], frame,
                            scan.timestamps[frame])
                    if pad_x or pad_y:
                        image = cv2.copyMakeBorder(image, 0, pad_y, 0, pad_x, cv2.BORDER_REPLICATE)
                    writer.write(image)
                    if progress is not None:
                        progress.frames("Rendered", frame+1, len(scan.timestamps))
                if frame+1 != len(scan.timestamps):
                    raise ValueError("Input changed between tracking and rendering")
        finally:
            writer.release()
        if progress is not None:
            progress.frames("Rendered", len(scan.timestamps), len(scan.timestamps), final=True)
    return {
        "frame_count": len(scan.timestamps), "video_width": size[0], "video_height": size[1],
        "nominal_fps": scan.fps, "staff_present_frames": sum(bool(count) for count in people_count),
        "staff_intervals": len(spans), "exposure_interruption_frames": sum(scan.quality),
        "confirmed_track_ids": len({p.track_id for people in confirmed.values() for p in people}),
        "direct_staff_rows": sum(p.marker is not None for people in confirmed.values() for p in people),
        "unresolved_identity_frames": sum(
            scan.quality[frame] or frame in unresolved for frame in range(len(scan.timestamps))
        ),
        "person_location_sources": dict(sources), "stage_seconds": scan.stage_seconds,
        "annotation_size": list(render_size) if render else None,
    }


def check_assets(marker_model, person_model=None):
    """Read local assets and report whether they match the assessment snapshot."""
    result = {}
    for kind, path in (("marker",marker_model),("person",person_model)):
        if path is None:
            continue
        if not path.is_file():
            raise ValueError(f"Missing {kind} model: {path}. See the local asset setup in README.md.")
        with path.open("rb") as file:
            digest = file_digest(file,"sha256").hexdigest()
        result[kind] = {"path":str(path),"sha256":digest,
                        "matches_assessment_snapshot":digest == ASSET_CHECKSUMS[kind]}
    result["marker"]["prototypes"] = len(load_prototypes(marker_model))
    if person_model is not None:
        cv2.dnn.readNetFromONNX(str(person_model))
    return result


def run(video, out, marker_model, person_model, scan_config, evidence, mode, render,
        stationary_extension=True, progress=None, *, orientation="native", corroborated=False,
        marker_scale="native"):
    if mode == "causal" and orientation == "auto":
        raise ValueError("Automatic orientation reads across the clip. Choose a fixed view for causal mode.")
    if out.exists():
        raise ValueError(f"Output directory already exists: {out}")
    if not marker_model.is_file():
        raise ValueError(f"Marker prototype archive does not exist: {marker_model}")
    cv2.setNumThreads(4)
    start = perf_counter()
    if progress is not None:
        progress.stage("Loading marker prototypes" if scan_config.foreground_only
                       else "Loading marker prototypes and person model")
    prototypes = load_prototypes(marker_model)
    templates = prototype_templates(prototypes)
    detector = None if scan_config.foreground_only else YoloPeople(
        person_model, scan_config.person_score, scan_config.rotations)
    scout_start = perf_counter()
    if orientation == "auto":
        if detector is None:
            raise ValueError("Automatic orientation requires the local person model")
        chosen, scout = choose_orientation(video, detector, prototypes, progress)
    else:
        chosen, scout = VIEWS[orientation], None
    scout_seconds = perf_counter() - scout_start
    if progress is not None and (scout is not None or chosen != NATIVE):
        progress.stage(f"Working orientation: {chosen.name}")
    searcher = None
    if marker_scale == "small":
        searcher = SmallMarkerSearch(small_templates(prototypes))
    elif marker_scale == "adaptive":
        searcher = AdaptiveMarkerSearch(prototypes, templates)
    scan = scan_video(video, templates, scan_config, detector=detector, progress=progress,
                      orientation=chosen, searcher=searcher)
    if scout is not None:
        scan.stage_seconds["orientation_scout"] = scout_seconds
    if progress is not None:
        progress.stage(f"Classifying staff tracks ({mode})")
    association_start = perf_counter()
    confirmed = identify(scan, evidence, mode, bridge=stationary_extension,
                         video=video, corroborated=corroborated)
    scan.stage_seconds["temporal_association"] = perf_counter()-association_start
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".staff-", dir=out.parent) as temporary:
        pending = Path(temporary) / "results"
        pending.mkdir()
        if progress is not None:
            progress.stage("Writing prediction tables")
        summary = write_results(video, pending, scan, confirmed, render, progress=progress)
        elapsed = perf_counter() - start
        summary.update(mode=mode, wall_seconds=elapsed, processing_fps=len(scan.timestamps)/elapsed,
                       stationary_extension=stationary_extension and mode == "offline",
                       scan_configuration=asdict(scan_config), evidence_configuration=asdict(evidence),
                       orientation={"requested": orientation, "applied": chosen.name, "scout": scout},
                       continuity="corroborated" if corroborated and mode == "offline" else "baseline",
                       marker_scale=marker_scale)
        (pending / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        pending.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("video", type=Path, nargs="?", help="Local input video")
    parser.add_argument("--out", type=Path, help="New directory for CSV, video and summary")
    parser.add_argument("--marker-model", type=Path, default=MARKER_MODEL, help="Local NPZ prototype bank")
    parser.add_argument("--person-model", type=Path, default=PERSON_MODEL, help="Local YOLOX-S ONNX weights")
    parser.add_argument("--check-assets", action="store_true", help="Validate local models and print SHA-256 hashes")
    parser.add_argument("--foreground-only", action="store_true", help="Use the classical comparison method")
    parser.add_argument("--mode", choices=("offline", "causal"), default="offline",
                        help="Permit future observations and fragment reconnection in offline mode")
    parser.add_argument("--no-stationary-extension", action="store_true",
                        help="Disable extra stationary preroll, gap filling and appearance resumption")
    parser.add_argument("--profile", choices=("baseline", "interview"), default="baseline",
                        help="Use frozen defaults or the G2 compatibility settings")
    parser.add_argument("--orientation", choices=("auto", *VIEWS),
                        help="Correction before detection, inverted at export. "
                             "Defaults to native for baseline and auto for interview.")
    parser.add_argument("--time-aware", action="store_true",
                        help="Schedule scans by nominal FPS and use a time-based background history")
    parser.add_argument("--corroborated-continuity", action="store_true",
                        help="Try conservative motion-supported extension after an offline confirmed bout")
    parser.add_argument("--marker-scale", choices=("native", "small", "adaptive"), default="native",
                        help="Choose native templates, smaller ones, or route by measured body size")
    parser.add_argument("--no-video", action="store_true", help="Write CSVs and summary only")
    parser.add_argument("--quiet", action="store_true", help="Hide progress on stderr")
    args = parser.parse_args()
    if not args.check_assets and (args.video is None or args.out is None):
        parser.error("supply VIDEO and --out, or use --check-assets")
    try:
        if args.check_assets:
            result = check_assets(args.marker_model, None if args.foreground_only else args.person_model)
        else:
            interview = args.profile == "interview"
            scan_config = ScanConfig(foreground_only=args.foreground_only,
                                     time_aware=args.time_aware or interview)
            result = run(args.video, args.out, args.marker_model, args.person_model, scan_config,
                         EvidenceConfig(), args.mode, not args.no_video, not args.no_stationary_extension,
                         None if args.quiet else TerminalProgress(),
                         orientation=args.orientation or ("auto" if interview and args.mode == "offline" else "native"),
                         corroborated=args.corroborated_continuity or interview,
                         marker_scale=args.marker_scale)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
