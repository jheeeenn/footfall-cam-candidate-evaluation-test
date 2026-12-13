"""Score staff claims against manual truth and, separately, frozen source predictions."""

from collections import Counter, defaultdict
import csv
from hashlib import file_digest
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .generalization_video import Case, SpatialMap


REFERENCE_FILES = ("m1/reference.csv", "m2/intervals.csv", "m2/person_boxes.csv",
                   "m32/final_intervals.csv", "m32/final_boxes.csv")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def write_json(path, data):
    contents = json.dumps(data, indent=2) + "\n"
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
        file.write(contents)
    Path(file.name).replace(path)


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def centroid(box):
    return (np.asarray(box[:2]) + box[2:]) / 2


def intersection(a, b):
    return np.prod(np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])))


def box_from(row):
    return np.array([float(row[key]) for key in ("x0", "y0", "x1", "y1")])


def bounds(row):
    return range(int(row["start_frame"]), int(row["end_frame"]) + 1)


def quantiles(values):
    return [round(float(value), 3) for value in np.percentile(values, (50, 90))] if values else None


def spans(indices):
    groups = []
    for frame in sorted(set(indices)):
        if not groups or frame > groups[-1][1] + 1:
            groups.append([frame, frame])
        else:
            groups[-1][1] = frame
    return groups


def manual_reference(annotations):
    presence = {i: row["presence"] for row in rows(annotations / "m2/intervals.csv")
                for i in bounds(row)}
    presence.update({i: row["status"] for row in rows(annotations / "m32/final_intervals.csv")
                     for i in bounds(row)})
    bodies = {int(row["frame"]): box_from(row)
              for path in ("m2/person_boxes.csv", "m32/final_boxes.csv")
              for row in rows(annotations / path)}
    visibility = {int(row["frame"]): row for row in rows(annotations / "m1/reference.csv")
                  if row["presence"] == "present"}
    return presence, bodies, visibility


def predictions(path):
    frames, staff = rows(path / "frames.csv"), defaultdict(list)
    for row in rows(path / "staff.csv"):
        row.update(frame_index=int(row["frame_index"]), track_id=int(row["track_id"]),
                   x=float(row["x"]), y=float(row["y"]), box=box_from(row))
        staff[row["frame_index"]].append(row)
    for index, frame in enumerate(frames):
        claims = staff[index]
        if (int(frame["frame_index"]) != index or int(frame["staff_count"]) != len(claims)
                or int(frame["staff_present"]) != bool(claims)
                or (frame["evidence"] == "marker") != any(p["evidence"] == "marker" for p in claims)
                or any(np.linalg.norm(centroid(p["box"]) - (p["x"], p["y"])) > .015 for p in claims)
                or len({p["track_id"] for p in claims}) != len(claims)):
            raise ValueError(f"Invalid or inconsistent frame/track CSV at {path}, frame {index}")
    if any(i < 0 or i >= len(frames) for i in staff):
        raise ValueError(f"Track CSV contains out-of-range frame indices in {path}")
    return frames, staff


def clip_to(box, crop):
    result = np.r_[np.maximum(box[:2], crop[:2]), np.minimum(box[2:], crop[2:])]
    return (result if intersection(box, crop) >= .5 * np.prod(box[2:] - box[:2])
            and np.all(result[2:] > result[:2]) else None)


def reference_at(case, spatial, source_index, panel, manual):
    """Map inherited observations, withholding uncertified crop-wide negatives."""
    presence, bodies, visibility = manual
    if case.negative:
        return "absent", None, "absent", None
    state = presence.get(source_index, "unknown")
    box = bodies.get(source_index) if state == "present" else None
    if case.crop is not None:
        box = clip_to(box, spatial.crop) if box is not None else None
        state = "present" if box is not None else "unknown"
    label = visibility.get(source_index)
    marker_state, marker = (label["visibility"], None) if label else ("unlabeled", None)
    if marker_state == "visible":
        x, y, w, h = (int(label[field]) for field in ("x", "y", "w", "h"))
        x0, y0, x1, y1 = spatial.crop
        if x0 <= x and y0 <= y and x+w <= x1 and y+h <= y1:
            marker = spatial.box((x, y, x+w, y+h), panel)
        else:
            marker_state = "crop_cut"
    if case.crop is not None and state == "unknown" and marker is not None:
        state = "present"  # An independently localized visible tag remains in view.
    if case.crop is not None and state == "unknown" and marker_state == "hidden":
        marker_state = "unlabeled"
    return state, None if box is None else spatial.box(box, panel), marker_state, marker


def panel_claims(claims, spatial, panel):
    lo = panel * spatial.panel_size[0]
    hi = lo + spatial.panel_size[0]
    return [p for p in claims if lo <= p["x"] < hi or p["x"] == hi == spatial.size[0]]


def distance(a, b, spatial):
    """Use native-source pixel units, even when the transformed image is smaller."""
    return float(np.linalg.norm(spatial.inverse[:2, :2] @ (np.asarray(a) - b)))


def label_row(frame, source_index, panel, ref, claims, spatial, baseline):
    state, body, visibility, marker = ref
    best, xy_error, iou = None, None, None
    if body is not None and claims:
        best = min(claims, key=lambda p: distance((p["x"], p["y"]), centroid(body), spatial))
        xy_error = distance((best["x"], best["y"]), centroid(body), spatial)
        overlap = intersection(body, best["box"])
        iou = float(overlap / (np.prod(body[2:] - body[:2])
                               + np.prod(best["box"][2:] - best["box"][:2]) - overlap))
    direct = [p for p in claims if p["evidence"] == "marker"]
    tag_error = None
    if marker is not None and direct:
        tag_ctr = centroid(marker)
        tag_error = min(distance((float(p["tag_x"]) + .5, float(p["tag_y"]) + .5),
                                 tag_ctr, spatial) for p in direct)
    projected = []
    if state != "absent":
        for prediction in baseline:
            x, y = prediction["x"], prediction["y"]
            x0, y0, x1, y1 = spatial.crop
            if x0 <= x < x1 and y0 <= y < y1:
                projected.append(spatial.point(x, y, panel))
    pair_errors = []
    if projected and claims:
        # Each panel has one reference wearer. Associations outside the gate still
        # contribute to baseline residuals, so large drifts cannot disappear.
        pair_errors = [min(distance((p["x"], p["y"]), point, spatial) for p in claims)
                       for point in projected]
    return {
        "frame": frame, "source_frame": source_index, "panel": panel,
        "reference": state, "nominal_visibility": visibility,
        "reference_body": None if body is None else body.tolist(),
        "reference_marker": None if marker is None else marker.tolist(),
        "projected_baseline": [point.tolist() for point in projected],
        "claim_ids": [p["track_id"] for p in claims], "direct_rows": len(direct),
        "center_error_px": xy_error, "iou": iou, "marker_error_px": tag_error,
        "matched_id": best["track_id"] if xy_error is not None and xy_error <= 50 else None,
        "association_flags": len(claims) - int(xy_error is not None and xy_error <= 50)
        if body is not None or state == "absent" else None,
        "baseline_center_errors_px": pair_errors,
    }


def confusion(actual, expected):
    count = Counter()
    for prediction, label in zip(actual, expected, strict=True):
        if label == "unknown":
            count["unknown_claimed" if prediction else "unknown_unclaimed"] += 1
        elif label == "present":
            count["tp" if prediction else "fn"] += 1
        else:
            count["fp" if prediction else "tn"] += 1
    return dict.fromkeys(("tp", "fp", "fn", "tn", "unknown_claimed", "unknown_unclaimed"), 0) | count


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def track_stats(frame_rows, staff, panels, fps):
    track_frames = defaultdict(list)
    last, nearby_changes = {}, 0
    for row in panels:
        track, panel, frame = row["matched_id"], row["panel"], row["frame"]
        if track is None:
            continue
        if panel in last:
            prior_frame, prior_track = last[panel]
            nearby_changes += frame - prior_frame <= round(.6 * fps) and prior_track != track
        last[panel] = frame, track
    for frame, claims in staff.items():
        for claim in claims:
            track_frames[claim["track_id"]].append(frame)
    episodes = sum(len(spans(indices)) for indices in track_frames.values())
    missing = spans(i for i, row in enumerate(frame_rows) if row["manual"] == "present"
                    and not row["present"])
    return {"ids": len(track_frames), "id_episodes": episodes,
            "nearby_matched_id_changes": nearby_changes, "known_positive_gap_runs": missing}


def score_case(case, provenance, run, manual, source_staff, reviewed_panels=None):
    spatial = SpatialMap(case, *provenance["source_size"])
    frame_map = case.mapping(provenance["source_frames"])
    frame_rows, panels = [], []
    frames, staff = predictions(run)
    summary = json.loads((run / "summary.json").read_text())
    if len(frames) != len(frame_map):
        raise ValueError(f"Unexpected decoded frame count in {case.name}")
    for i, source in enumerate(frame_map):
        sources = [source, source + case.second_offset] if case.second_offset else [source]
        entries = []
        for panel, source_index in enumerate(sources):
            ref = reference_at(case, spatial, source_index, panel, manual)
            reviewed = (reviewed_panels or {}).get((panel, source_index))
            if reviewed and case.crop is not None and ref[0] == "unknown":
                ref = (reviewed, *ref[1:])
            claims = panel_claims(staff[i], spatial, panel)
            entry = label_row(i, source_index, panel, ref, claims, spatial,
                              source_staff.get(source_index, ()) if not case.negative else ())
            entry["visibility_split"] = manual[2].get(source_index, {}).get("split")
            entries.append(entry)
        panels.extend(entries)
        states = [entry["reference"] for entry in entries]
        state = "present" if "present" in states else (
            "absent" if all(s == "absent" for s in states) else "unknown")
        frame_rows.append({
            "frame": i, "source_frame": source, "manual": state, "present": bool(staff[i]),
            "direct": frames[i]["evidence"] == "marker", "staff_count": len(staff[i]),
            "unresolved": frames[i]["evidence"] == "unresolved",
            "baseline_count": sum(len(entry["projected_baseline"]) for entry in entries),
        })

    observed, expected = [row["present"] for row in frame_rows], [row["manual"] for row in frame_rows]
    baseline = [bool(row["baseline_count"]) for row in frame_rows]
    man = confusion(observed, expected)
    known_neg = man["fp"] + man["tn"]
    man.update(
        precision=fraction(man["tp"], man["tp"]+man["fp"]) if known_neg else None,
        recall=fraction(man["tp"], man["tp"]+man["fn"]),
        f1=fraction(2*man["tp"], 2*man["tp"]+man["fp"]+man["fn"]) if known_neg else None,
    )
    comparable = case.crop is None
    same = sum(a == b for a, b in zip(observed, baseline)) if comparable else None
    comp = {"agree": same, "evaluated": len(observed) if comparable else 0,
            "lost": sum(b and not a for a,b in zip(observed, baseline)) if comparable else None,
            "added": sum(a and not b for a,b in zip(observed, baseline)) if comparable else None}
    localization = [p for p in panels if p["reference_body"] is not None]
    returned = [p for p in localization if p["center_error_px"] is not None]
    matched = [p for p in localization if p["matched_id"] is not None]
    tag_visible = [p for p in panels if p["nominal_visibility"] == "visible"]
    tag_hidden = [p for p in panels if p["nominal_visibility"] == "hidden"]
    errors = [error for p in panels for error in p["baseline_center_errors_px"]]
    dual = {p["frame"] for p in panels if p["panel"] == 1 and p["reference_body"] is not None} & {
        p["frame"] for p in panels if p["panel"] == 0 and p["reference_body"] is not None
    } if case.second_offset else set()
    dual_matched = Counter(p["frame"] for p in matched if p["frame"] in dual)
    two_visible, two_claimed = 0, 0
    if case.second_offset:
        for a, b in zip(panels[::2], panels[1::2], strict=True):
            if a["reference"] == b["reference"] == "present":
                two_visible += 1
                two_claimed += bool(a["claim_ids"] and b["claim_ids"])
    results = {
        "category": case.category, "width": summary["video_width"], "height": summary["video_height"],
        "fps": summary["nominal_fps"], "frames": len(frames), "manual": man, "consistency": comp,
        "staff_frames": sum(observed), "direct_frames": sum(row["direct"] for row in frame_rows),
        "direct_staff_rows": summary["direct_staff_rows"],
        "direct_on_nominal_visible": [sum(bool(p["direct_rows"]) for p in tag_visible), len(tag_visible)],
        "direct_on_nominal_hidden": [sum(bool(p["direct_rows"]) for p in tag_hidden), len(tag_hidden)],
        "direct_on_visible_by_m1_split": {split: [
            sum(bool(p["direct_rows"]) for p in tag_visible if p["visibility_split"] == split),
            sum(p["visibility_split"] == split for p in tag_visible),
        ] for split in sorted({p["visibility_split"] for p in tag_visible if p["visibility_split"]})},
        "marker_error_med_p90_px": quantiles([p["marker_error_px"] for p in tag_visible
                                               if p["marker_error_px"] is not None]),
        "localized": [len(matched), len(localization)], "returned_centers": len(returned),
        "manual_xy_med_p90_px": quantiles([p["center_error_px"] for p in returned]),
        "matched_iou_med_p90": quantiles([p["iou"] for p in matched]),
        "association_flags": sum(p["association_flags"] or 0 for p in panels),
        "baseline_xy_med_p90_px": quantiles(errors), "baseline_xy_pairs": len(errors),
        "baseline_xy_above_50": sum(error > 50 for error in errors),
        "simultaneous_staff_frames": sum(row["staff_count"] > 1 for row in frame_rows),
        "joint_reference_frames": [sum(count == 2 for count in dual_matched.values()), len(dual)],
        "two_panel_presence": [two_claimed, two_visible],
        "panel_presence": {str(i): confusion(
            [bool(row["claim_ids"]) for row in panels if row["panel"] == i],
            [row["reference"] for row in panels if row["panel"] == i],
        ) for i in range(2 if case.second_offset else 1)},
        "unresolved_frames": summary["unresolved_identity_frames"],
        "exposure_frames": summary["exposure_interruption_frames"],
        "tracks": track_stats(frame_rows, staff, panels, summary["nominal_fps"]),
        "wall_seconds": round(summary["wall_seconds"], 3),
        "processing_fps": round(summary["processing_fps"], 3),
        "person_location_sources": summary["person_location_sources"],
        "stage_seconds": summary["stage_seconds"],
    }
    results["windows"] = {}
    for name, (first, stop) in case.windows.items():
        window = [row for row in frame_rows if first <= row["source_frame"] < stop]
        results["windows"][name] = {
            "count": len(window), "present": sum(row["present"] for row in window),
            "manual_present": sum(row["manual"] == "present" for row in window),
            "marker": sum(row["direct"] for row in window),
        }
    if case.hold:
        hold = frame_rows[-case.hold:]
        results["held_frames"] = [sum(row["present"] for row in hold), len(hold)]
    return results, {"frames": frame_rows, "panels": panels}


def score_audit(root, annotations, panel_reference=None):
    provenance = json.loads((root / "provenance.json").read_text())
    if {file: digest(annotations / file) for file in REFERENCE_FILES} != provenance["references"]:
        raise ValueError("Manual references differ from the audit provenance")
    manual = manual_reference(annotations)
    reviewed = defaultdict(dict)
    if panel_reference is not None:
        for row in rows(panel_reference):
            panel, state = int(row["panel"]), row["presence"]
            if panel not in (0, 1) or state != "present":
                raise ValueError("Supplementary crop reviews must describe verified panel presence")
            for index in bounds(row):
                reviewed[row["case"]][panel, index] = state
    _, source_staff = predictions(root / "runs/source")
    results = {}
    details = root / "scoring"
    details.mkdir(exist_ok=True)
    for path in sorted((root / "cases").glob("*.json")):
        metadata = json.loads(path.read_text())
        case = Case(**metadata["case"])
        run = root / "runs" / case.name
        if not (run / "summary.json").exists():
            continue
        result, diagnostic = score_case(case, provenance, run, manual, source_staff,
                                        reviewed.get(case.name))
        results[case.name] = result | {"media": metadata["media"]}
        write_json(details / f"{case.name}.json", diagnostic)
    write_json(root / "scoring_provenance.json", {
        "panel_reference": None if panel_reference is None else {
            "path": str(panel_reference.resolve()), "sha256": digest(panel_reference)},
        "scored_cases": list(results),
    })
    write_json(root / "results.json", results)
    write_table(root / "results.csv", results)
    print(f"Scored {len(results)} completed cases in {root}")


def write_table(path, results):
    with path.open("w", newline="") as file:
        table = csv.writer(file)
        keys = ("category", "width", "height", "fps", "frames", "staff_frames", "direct_frames",
                "direct_staff_rows", "association_flags", "baseline_xy_pairs",
                "baseline_xy_above_50", "simultaneous_staff_frames", "unresolved_frames",
                "exposure_frames", "wall_seconds", "processing_fps")
        manual = ("tp", "fp", "fn", "tn", "unknown_claimed", "unknown_unclaimed",
                  "precision", "recall", "f1")
        consistency = ("agree", "evaluated", "lost", "added")
        table.writerow(("case", *keys, *manual, *consistency, "centers_matched", "centers_labeled",
                        "manual_xy_p50", "manual_xy_p90", "baseline_xy_p50", "baseline_xy_p90",
                        "ids", "id_episodes", "nearby_matched_id_changes"))
        for name, result in results.items():
            table.writerow((name, *(result[key] for key in keys),
                            *(result["manual"][key] for key in manual),
                            *(result["consistency"][key] for key in consistency),
                            *result["localized"], *(result["manual_xy_med_p90_px"] or [None]*2),
                            *(result["baseline_xy_med_p90_px"] or [None]*2),
                            *(result["tracks"][key] for key in
                              ("ids", "id_episodes", "nearby_matched_id_changes"))))
