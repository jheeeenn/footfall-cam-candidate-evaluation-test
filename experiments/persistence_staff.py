"""Measure identity persistence on artificial scenes with known person trajectories."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np

from experiments.robustness_staff import marker_card
from footfall.foreground import prototype_templates
from footfall.people import Person, center, iou
from footfall.staff import Scan, ScanConfig, identify, scan_video, write_results
from footfall.staff_evidence import EvidenceConfig, MarkerHit
from footfall.tracking import Observation, Track, diagonal

FPS = 25
SIZE = (400, 260)
MARKER_FRAMES = (12, 14, 16, 18, 20)


@dataclass(frozen=True)
class Body:
    identity: str
    staff: bool
    box: tuple[float, float, float, float]


def body(identity, staff, x, y=110):
    return Body(identity, staff, (x-22, y-35, x+22, y+38))


def observation(frame, item, marker=False, epoch=0, source=None):
    sample = Observation(frame, item.box, source or ("person" if frame % 2 == 0 else "flow"), epoch)
    if marker:
        x, y = center(item.box)
        sample.candidates.append(MarkerHit(round(x), round(y-4), .97, .78))
    return sample


def track(identity, observations):
    last = observations[-1]
    return Track(identity, last.box, np.zeros(2), last.frame, observations=observations)


def injected_scan(truth, tracks, exposure=()):
    frames = len(truth)
    return Scan(FPS, SIZE, [frame/FPS for frame in range(frames)],
                [frame in exposure for frame in range(frames)], tracks, [], {})


def backward_approach():
    """A later marker anchors a previously visible body on the same measured path."""
    truth = [(body("wearer",True,50+1.25*f), body("visitor",False,315,188))
             for f in range(190)]
    observations = [observation(f, rows[0], 130 <= f <= 140 and f%2 == 0)
                    for f, rows in enumerate(truth)]
    visitor = [observation(f, rows[1]) for f, rows in enumerate(truth)]
    return injected_scan(truth,[track(1,observations),track(2,visitor)]), truth


def departure_and_replacement():
    """The wearer exits at the frame edge. A different track later takes that route."""
    truth = []
    for frame in range(185):
        if frame < 112:
            wearer = body("wearer",True,min(377,62+2.85*frame))
            truth.append((wearer,))
        elif frame < 119:
            truth.append(())
        else:
            visitor = body("visitor",False,max(180,377-2.9*(frame-119)))
            truth.append((visitor,))
    wearer = [observation(f, truth[f][0], f in MARKER_FRAMES) for f in range(112)]
    visitor = [observation(f, truth[f][0]) for f in range(119,len(truth))]
    return injected_scan(truth,[track(1,wearer),track(2,visitor)]), truth


def unsupported_shadow():
    """Motion/flow estimates continue after the detector has lost the wearer."""
    truth = [(body("wearer",True,min(218,72+2*f)),) if f < 76 else ()
             for f in range(142)]
    observations = [observation(f, rows[0], f in MARKER_FRAMES)
                    for f, rows in enumerate(truth) if rows]
    shadow = truth[75][0]
    observations.extend(observation(f, shadow, source="foreground" if f%3 == 0 else "flow")
                        for f in range(76,110))
    return injected_scan(truth,[track(1,observations)]), truth


def two_wearers_flash():
    """Two confirmed wearers stay on separate paths through a fully obscured interval."""
    full = [(body("left",True,min(153,59+1.2*f),92),
             body("right",True,max(235,347-1.4*f),168))
            for f in range(215)]
    exposure = {*range(60,65), *range(124,129)}
    tracks = [track(actor+1,[observation(f, rows[actor], f in MARKER_FRAMES)
                            for f, rows in enumerate(full) if f not in exposure])
              for actor in range(2)]
    truth = [None if f in exposure else rows for f, rows in enumerate(full)]
    return injected_scan(truth,tracks,exposure), truth


def ambiguous_epoch():
    """After an ambiguous crossing, the old tracker ID belongs to the visitor."""
    full = [(body("wearer",True,60+1.7*f), body("visitor",False,310-1.7*f))
            for f in range(155)]
    ambiguous = range(63,85)
    old_id, split_id = [], []
    for f, (wearer, visitor) in enumerate(full):
        if f < ambiguous.start:
            old_id.append(observation(f,wearer,f in MARKER_FRAMES))
            split_id.append(observation(f,visitor))
        elif f >= ambiguous.stop:
            old_id.append(observation(f,visitor,epoch=1))
            split_id.append(observation(f,wearer,epoch=1))
    truth = [None if f in ambiguous else rows for f, rows in enumerate(full)]
    return injected_scan(truth,[track(1,old_id),track(2,split_id)]), truth


def stationary_layers(directory):
    """Use rendered pixels for a clothing change and injected detector boxes for identity."""
    path = directory / "stationary_layers.avi"
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),FPS,SIZE)
    if not writer.isOpened():
        raise OSError(f"Could not create controlled video: {path}")
    truth, proposals = [], {}
    marker = marker_card()
    try:
        for frame in range(235):
            x, y = min(179,55+2*frame), 135
            wearer = body("wearer",True,x,y)
            visitor = body("visitor",False,311,105)
            truth.append((wearer,visitor))
            proposals[frame] = [Person(item.box,.99) for item in truth[-1]]
            image = np.full((*SIZE[::-1],3),195,np.uint8)
            cv2.line(image,(0,195),(SIZE[0]-1,195),(181,181,181),2)
            for item in truth[-1]:
                cx,cy = map(round,center(item.box))
                jacket = (156,149,122) if frame < 112 else (62,54,75)
                if not item.staff:
                    jacket = (150,103,94)
                cv2.ellipse(image,(cx,cy),(20,27),0,0,360,jacket,-1)
                cv2.circle(image,(cx,cy-25),10,(52,52,52),-1)
                if not item.staff:
                    continue
                # An existing bright edge briefly becomes a shoulder seam during the change.
                if 108 <= frame < 120:
                    cv2.line(image,(cx-17,cy+5),(cx+19,cy+8),(170,170,170),3)
                if frame < 32:
                    height,width = marker.shape
                    left,top = cx-width//2,cy-height//2
                    image[top:top+height,left:left+width] = marker[...,None]
            writer.write(image)
    finally:
        writer.release()
    scan = scan_video(path,prototype_templates([marker]),ScanConfig(),proposals=proposals.__getitem__)
    return path, scan, truth


def measure(truth, predicted, unresolved):
    report = Counter(frames=len(truth))
    errors, box_overlaps = [], []
    identities = {}
    last_identity = {}
    for frame, references in enumerate(truth):
        claims = predicted.get(frame,())
        if references is None:
            report["occluded_frames"] += 1
            report["unresolved_occluded_frames"] += frame in unresolved
            report["claims_on_occluded_frames"] += len(claims)
            continue
        wearers = sum(item.staff for item in references)
        report["known_wearer_rows"] += wearers
        report["known_positive_frames"] += bool(wearers)
        report["presence_tp"] += bool(wearers and claims)
        report["presence_fn"] += bool(wearers and not claims)
        report["presence_fp"] += bool(claims and not wearers)
        report["presence_tn"] += not claims and not wearers
        report["unresolved_visible_frames"] += frame in unresolved
        report["known_two_wearer_frames"] += wearers == 2
        matched_staff = 0
        eligible = []
        for claim_index, claim in enumerate(claims):
            for body_index,item in enumerate(references):
                box = claim.observation.box
                distance = np.linalg.norm(center(box)-center(item.box))
                overlap = iou(box,item.box)
                if overlap >= .24 and distance <= .44*diagonal(item.box):
                    eligible.append((-overlap,distance,claim_index,body_index))
        used_claims, used_bodies = set(), set()
        for negative_overlap,distance,claim_index,body_index in sorted(eligible):
            if claim_index in used_claims or body_index in used_bodies:
                continue
            used_claims.add(claim_index)
            used_bodies.add(body_index)
            item = references[body_index]
            if not item.staff:
                report["ordinary_person_claims"] += 1
                continue
            matched_staff += 1
            identity = claims[claim_index].track_id
            ids = identities.setdefault(item.identity,set())
            if ids and last_identity[item.identity] != identity:
                report["staff_id_changes"] += 1
            last_identity[item.identity] = identity
            ids.add(identity)
            errors.append(distance)
            box_overlaps.append(-negative_overlap)
        report["matched_wearer_rows"] += matched_staff
        report["matched_two_wearer_frames"] += matched_staff == 2
        report["unmatched_claims"] += len(claims)-len(used_claims)
    report["missed_wearer_rows"] = report["known_wearer_rows"]-report["matched_wearer_rows"]
    results = dict(report)
    results["distinct_ids_per_wearer"] = {key:len(value) for key,value in identities.items()}
    results["matched_median_center_error_px"] = median(errors) if errors else None
    results["matched_median_box_iou"] = median(box_overlaps) if errors else None
    return results


def compare(scan, truth):
    started = perf_counter()
    predicted = identify(scan,EvidenceConfig())
    elapsed = perf_counter()-started
    unresolved = set(getattr(predicted,"unresolved",())) | {
        f for f, weak in enumerate(scan.quality) if weak and not predicted.get(f)
    }
    return predicted, dict(measure(truth,predicted,unresolved), classification_seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(4)
    results = {}
    for scenario in (backward_approach, departure_and_replacement, unsupported_shadow,
                     two_wearers_flash, ambiguous_epoch):
        scan, truth = scenario()
        _, results[scenario.__name__] = compare(scan,truth)
    path, scan, truth = stationary_layers(args.out)
    prediction, results["stationary_layers"] = compare(scan,truth)
    render = args.out / "stationary_layers"
    render.mkdir()
    write_results(path,render,scan,prediction)
    result = json.dumps(results,indent=2)+"\n"
    (args.out/"metrics.json").write_text(result)
    print(result,end="")


if __name__ == "__main__":
    main()
