"""Recover a short pre-marker approach between two measured body track fragments."""

from collections import defaultdict

import cv2
import numpy as np

from .foreground import AdaptiveForeground
from .fusion import reliable_marker
from .people import area, center, clip_box, iou
from .staff_evidence import EvidenceConfig, Staff
from .tracking import Observation, diagonal, move_box, pair_cost
from .video import open_video


def backward_shift(previous, current, mask, box, velocity):
    """Follow a coherent group of moving corners with a round trip and motion prior."""
    x0, y0, x1, y1 = map(round, box)
    inset_x, inset_y = round(.15*(x1-x0)), round(.15*(y1-y0))
    x0, x1 = x0+inset_x, x1-inset_x
    y0, y1 = y0+inset_y, y1-inset_y
    if min(x1-x0, y1-y0) < 8:
        return None

    points = cv2.goodFeaturesToTrack(previous[y0:y1, x0:x1], 55, .012, 4,
                                     mask=mask[y0:y1, x0:x1])
    if points is None:
        return None
    points += np.array((x0, y0), dtype=np.float32)
    velocity = np.asarray(velocity, dtype=np.float32)
    options = dict(winSize=(21,21), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    forward, valid, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, points+velocity,
                                               **options)
    if forward is None:
        return None
    returned, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward,
                                                  forward-velocity, **options)
    if returned is None:
        return None

    scale = diagonal(box)
    error = np.linalg.norm((returned-points)[:,0,:], axis=1)
    shifts = (forward-points)[:,0,:][(valid[:,0] & reverse[:,0]).astype(bool) & (error <= 2)]
    deviation = np.linalg.norm(shifts-velocity, axis=1)
    speed = np.linalg.norm(velocity)
    for tolerance in (max(.064*scale,.5*speed), max(.13*scale,.86*speed)):
        cluster = shifts[deviation < tolerance]
        if len(cluster) < 4:
            continue
        shift = np.median(cluster,axis=0)
        scatter = np.median(np.linalg.norm(cluster-shift,axis=1))
        if .014*scale <= np.linalg.norm(shift) <= .40*scale and scatter < .05*scale:
            return shift
    return None


def approach_starts(result, fps, evidence):
    """Seed a reverse check only from a measured body before a verified marker run."""
    by_staff = defaultdict(dict)
    for frame, rows in result.items():
        for row in rows:
            by_staff[row.track_id][frame] = row

    for rows in by_staff.values():
        start = min(rows)
        if start == 0:
            continue
        prefix = []
        for frame in range(start, start+max(5,round(.95*fps))):
            if frame not in rows:
                break
            prefix.append(rows[frame])
        direct = [row for row in prefix if row.marker is not None]
        if len(direct) < 3 or sum(reliable_marker(row,evidence) for row in direct) < 2:
            continue
        for row in prefix:
            body = row.observation
            if body.frame > min(start+round(.48*fps),direct[0].observation.frame):
                break
            if body.source == "person":
                yield start, row
                break


def read_motion_window(capture, first, last, fps, size, quality, orientation=None,
                       time_aware=False):
    """Read a bounded lookback with a short MOG2 warmup."""
    warm = max(0,first-round(2.4*fps))
    if not capture.set(cv2.CAP_PROP_POS_FRAMES,warm):
        return {}
    if abs(capture.get(cv2.CAP_PROP_POS_FRAMES)-warm) > .5:
        return {}
    foreground = AdaptiveForeground(fps if time_aware else None)
    samples = {}
    for frame in range(warm,last+1):
        ok, image = capture.read()
        if not ok:
            return {}
        if orientation is not None:
            image = orientation.image(image)
        if image.shape[1::-1] != size:
            return {}
        if quality[frame]:
            continue
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        view = foreground.update(gray)
        if frame >= first:
            samples[frame] = gray, view.mask
    return samples


def reverse_route(samples, observed, start, seed, fps, size, confirmed):
    """Accept only the part of the return path bounded by repeated detector matches."""
    box = seed.observation.box
    seed_frame = seed.observation.frame
    seed_keys = [key for key,obs in observed.get(seed_frame,()) if iou(obs.box,box) >= .65]
    if len(seed_keys) != 1:
        return []
    key = seed_keys[0]
    velocity = np.zeros(2)
    route, anchors = [], []
    predecessor = None
    for frame in range(seed_frame-1,min(samples)-1,-1):
        if frame not in samples or frame+1 not in samples:
            break
        if seed_frame-frame > round(.80*fps) and predecessor is None:
            break
        previous, mask = samples[frame+1]
        shift = backward_shift(previous,samples[frame][0],mask,box,velocity)
        if shift is None:
            break
        predicted = clip_box(move_box(box,shift),*size)
        if area(predicted) < .64*area(box):
            break

        matches = [(pair_cost(predicted,obs.box), owner, obs)
                   for owner,obs in observed.get(frame,())]
        matches = sorted((item for item in matches if item[0] < .75),
                         key=lambda item: item[0])
        if len(matches) > 1 and matches[1][0]-matches[0][0] < .10:
            break
        source = "flow"
        epoch = seed.observation.epoch
        box = predicted
        if matches and matches[0][0] < .65:
            _, owner, obs = matches[0]
            if predecessor is not None and owner != predecessor:
                break
            if owner != key:
                if frame >= start:
                    break
                predecessor = owner
                anchors.append(obs)
            elif frame < start:
                break
            box = tuple(.30*p+.70*m for p,m in zip(predicted,obs.box))
            source, epoch = "person", obs.epoch
        if any(row.track_id != seed.track_id and iou(box,row.observation.box) >= .34
               for row in confirmed.get(frame,())):
            break
        velocity = .4*velocity+.6*shift
        route.append(Observation(frame,box,source,epoch))

    if len(anchors) < 3:
        return []
    if any(newer.frame-older.frame > max(2,round(.48*fps))
           for newer,older in zip(anchors,anchors[1:])):
        return []
    newest, oldest = anchors[0], anchors[-1]
    if np.linalg.norm(center(newest.box)-center(oldest.box)) < .22*diagonal(newest.box):
        return []
    # Stop at the earliest corroborated body. Earlier flow can follow scenery.
    return [obs for obs in route if oldest.frame <= obs.frame < start]


def recover_approach(video, result, scan, evidence=EvidenceConfig()):
    """Prepend only uniquely corroborated paths before otherwise confirmed staff."""
    starts = list(approach_starts(result,scan.fps,evidence))
    if not starts:
        return
    observed = defaultdict(list)
    for track in scan.tracks:
        for obs in track.observations:
            if obs.source == "person":
                observed[obs.frame].append(((track.id,obs.epoch),obs))

    proposals = defaultdict(list)
    rejected_ids = set()
    with open_video(video) as capture:
        for start,seed in starts:
            first = max(0,start-round(1.6*scan.fps))
            window = read_motion_window(capture,first,seed.observation.frame,scan.fps,
                                        scan.size,scan.quality, getattr(scan, "orientation", None),
                                        getattr(scan, "time_aware", False))
            if not window:
                continue
            route = reverse_route(window,observed,start,seed,scan.fps,scan.size,result)
            for body in route:
                rivals = [row.track_id for row in proposals[body.frame]
                          if iou(row.observation.box,body.box) >= .34]
                if rivals:
                    rejected_ids.update((*rivals,seed.track_id))
                distance = seed.seed_distance+seed.observation.frame-body.frame
                proposals[body.frame].append(Staff(seed.track_id,body,None,distance))

    for frame, rows in proposals.items():
        for row in rows:
            if row.track_id not in rejected_ids:
                result.setdefault(frame,[]).append(row)
