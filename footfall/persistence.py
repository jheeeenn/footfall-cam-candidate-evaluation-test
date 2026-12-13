"""Keep an established staff identity while body observations support it."""

from collections import defaultdict

import numpy as np

from .association import (
    Reacquisition, blend_box, localize_reacquisitions, marker_chain, marker_owner,
    person_observations,
)
from .fusion import reliable_marker, track_epoch
from .people import area, center, iou
from .staff_evidence import Staff
from .tracking import Observation, diagonal


class Predictions(dict):
    """Frame-to-staff mapping with identity uncertainty outside its staff rows."""

    def __init__(self, rows, unresolved=()):
        super().__init__(rows)
        self.unresolved = set(unresolved)


def collision(box, frame, owner, identity, observed, result, max_person_area=float("inf")):
    """A nearby second observed body can invalidate a geometric continuation."""
    return (any(track_id != owner and area(body.box) <= max_person_area
                and iou(box, body.box) >= .32
                for track_id, body in observed.get(frame, ()))
            or any(row.track_id != identity and iou(box, row.observation.box) >= .24
                   for row in result.get(frame, ())))


def add_inferred(result, identity, body):
    rows = result.setdefault(body.frame, [])
    if all(row.track_id != identity for row in rows):
        rows.append(Staff(identity, body, None))


def continue_detectors(result, tracks, fps, quality, config, identities=None):
    """Renew identity at unambiguous person detections in the same raw track epoch."""
    observed = person_observations(tracks)
    by_observation_id = {}
    for track in tracks:
        for body in track.observations:
            if body.source == "person":
                by_observation_id[id(body)] = track, body
    histories = defaultdict(list)
    for frame in sorted(result):
        for row in result[frame]:
            histories[row.track_id].append(row)
    max_gap = max(2, round(.30 * fps))
    for identity, rows in histories.items():
        if identities is not None and identity not in identities:
            continue
        confirmed = False
        segment_start = 0
        for index, row in enumerate(rows):
            confirmed |= reliable_marker(row, config)
            terminal = row.observation.frame
            following = rows[index+1].observation.frame if index+1 < len(rows) else len(quality)
            if following == terminal+1:
                continue
            if confirmed:
                recent = rows[max(segment_start,index-max_gap):index+1]
                measured = [by_observation_id[id(item.observation)] for item in recent
                            if terminal-max_gap <= item.observation.frame
                            and id(item.observation) in by_observation_id]
                if measured:
                    track, previous = measured[-1]
                    extend_detector_path(result, identity, track, previous, terminal, following,
                                         max_gap, observed, quality)
            segment_start = index+1


def extend_detector_path(result, identity, track, previous, terminal, following, max_gap,
                         observed, quality):
    # The last accepted position needs repeated detector support from this epoch.
    if not any(body.source == "person" and body.epoch == previous.epoch
               and 0 < previous.frame-body.frame <= max_gap for body in track.observations):
        return
    for body in track.observations:
        if body.source != "person" or body.frame <= previous.frame:
            continue
        span = body.frame-previous.frame
        if body.frame > following:
            break
        start = max(terminal+1,previous.frame+1)
        if span > max_gap:
            # A nearby new epoch is evidence of ambiguity, never of occupancy.
            if body.epoch != previous.epoch and iou(previous.box,body.box) >= .24:
                stop = min(following,body.frame+1,previous.frame+3*max_gap+1)
                result.unresolved.update(range(start,stop))
            break
        scale = diagonal(previous.box)
        if body.epoch != previous.epoch or not (
            .58 <= diagonal(body.box)/scale <= 1.72
            and np.linalg.norm(center(body.box)-center(previous.box)) <= min(.49,.15*span)*scale
        ):
            result.unresolved.update(range(start,min(following,body.frame+1)))
            break
        path = [Observation(frame, blend_box(previous, body, frame),
                            "interpolated", body.epoch) for frame in range(start,body.frame)]
        path.append(body)
        # Close measured endpoints can bridge a flash. No XY is emitted during it.
        exposure = any(quality[previous.frame+1:body.frame])
        if ((exposure and iou(previous.box,body.box) < .58)
                or any(collision(row.box,row.frame,track.id,identity,observed,result)
                       for row in path if not quality[row.frame])):
            result.unresolved.update(row.frame for row in path if terminal < row.frame < following)
            break
        for row in path:
            if terminal < row.frame < following and not quality[row.frame]:
                add_inferred(result,identity,row)
        previous = body


def motion_support(scan):
    """Group actually measured foreground components by frame."""
    by_frame = defaultdict(dict)
    for track in scan.motion_tracks:
        for body in track.observations:
            if body.source == "foreground":
                by_frame[body.frame][track.id,body.epoch] = body
    return by_frame


def continue_transferred_motion(result, transfers, scan, *, motion_seconds=None):
    """Continue a measured marker transfer on a unique observed foreground path."""
    motion = motion_support(scan)
    observed = person_observations(scan.tracks)
    endpoints = []
    for raw_id, seed in transfers:
        identity = next((row.track_id for row in result.get(seed.frame, ())
                         if row.observation is seed), None)
        if identity is None:
            continue
        if any(row.track_id == identity for frame, rows in result.items()
               if frame > seed.frame for row in rows):
            # The detector-based continuation already owns this trajectory.
            continue
        candidates = [(key, body) for key,body in motion.get(seed.frame, {}).items()
                      if iou(seed.box, body.box) >= .45]
        if len(candidates) != 1:
            continue
        key, previous = candidates[0]
        trajectory = [previous]
        motion_steps = []
        stop = len(scan.quality)
        if motion_seconds is not None:
            stop = min(stop, seed.frame + 1 + max(1, round(motion_seconds * scan.fps)))
        for frame in range(seed.frame+1, stop):
            if scan.quality[frame]:
                break
            options = motion.get(frame, {})
            body = options.get(key)
            scale = diagonal(previous.box)
            velocity = np.median(motion_steps[-5:],axis=0) if motion_steps else np.zeros(2)
            speed = np.linalg.norm(velocity)
            old_key = key
            if (body is not None and speed >= 2
                    and np.dot(center(body.box)-center(previous.box),velocity) < -.12*scale*speed):
                body = None
            if body is None:
                # A partly occluded body can become a smaller component, but
                # the new path must overlap and continue the last motion.
                matches = [(other,item) for other,item in options.items() if (
                    other != old_key and iou(previous.box,item.box) >= .20
                    and np.linalg.norm(center(item.box)-center(previous.box))
                    <= .38*diagonal(previous.box)
                    and np.dot(center(item.box)-center(previous.box),velocity) > 0
                    and np.linalg.norm(velocity) >= 2
                )]
                if len(matches) != 1:
                    if matches:
                        result.unresolved.add(frame)
                    break
                key, body = matches[0]
            shift = center(body.box)-center(previous.box)
            if (iou(previous.box,body.box) < .30 and key == old_key
                    or np.linalg.norm(shift) > .40*diagonal(previous.box)
                    or not .33 <= area(body.box)/max(1,area(previous.box)) <= 1.9
                    or collision(body.box,frame,raw_id,identity,observed,result,
                                    max_person_area=2.0*area(seed.box))):
                result.unresolved.add(frame)
                break
            motion_steps.append(shift)
            trajectory.append(body)
            add_inferred(result,identity,body)
            previous = body
        if len(trajectory) > 1:
            endpoints.append((identity,trajectory))
            if motion_seconds is not None and previous.frame + 1 == stop < len(scan.quality):
                result.unresolved.add(stop)
    return endpoints


def motion_seed(history, motion, fps):
    """Find one measured motion epoch corroborating the end of a confirmed path."""
    end = history[-1].observation.frame
    votes = defaultdict(list)
    for claim in reversed(history):
        body = claim.observation
        if end - body.frame > round(.45 * fps):
            break
        matches = [(key, iou(body.box, item.box)) for key, item in motion.get(body.frame, {}).items()]
        for key, overlap in matches:
            if overlap >= .32:
                votes[key].append((body.frame, overlap))
    eligible = [(key, scores) for key, scores in votes.items()
                if len(scores) >= 3 and end - scores[0][0] <= max(1, round(.12 * fps))]
    if len(eligible) != 1:
        return None
    key, _ = eligible[0]
    return key


def continuation_measurement(options, detections, key, previous, velocity, span):
    """Select compatible, unambiguous body support near the expected position."""
    past = center(previous.box)
    scale = diagonal(previous.box)
    predicted = past + velocity * span
    viable = []
    for owner, item in options.items():
        shift = center(item.box) - past
        overlap = iou(previous.box, item.box)
        if not (.33 <= area(item.box) / max(1., area(previous.box)) <= 2.
                and np.linalg.norm(center(item.box) - predicted) <= .31 * scale
                and np.linalg.norm(shift) <= .60 * scale):
            continue
        if owner == key and overlap >= .20:
            viable.append((owner, item))
        elif owner != key and overlap >= .26 and np.linalg.norm(velocity) >= .018 * scale:
            if np.dot(shift, velocity) > 0:
                viable.append((owner, item))
    if len(viable) != 1:
        return None
    owner, motion_body = viable[0]
    measured = [(track, body) for track, body in detections
                if iou(motion_body.box, body.box) >= .33
                and .42 <= area(body.box) / max(1., area(motion_body.box)) <= 1.75]
    if len(measured) > 1:
        return None
    # A detector box can merge a wearer with somebody already at that location.
    # Use its geometry only when it agrees with the measured moving component.
    body = motion_body
    if measured:
        proposed = measured[0][1]
        if np.linalg.norm(center(proposed.box) - center(motion_body.box)) <= .20 * diagonal(motion_body.box):
            body = proposed
    return owner, motion_body, body


def continue_corroborated(result, scan, config, blocked=()):
    """Extend confirmed bouts through unique motion and detector observations.

    A marker establishes identity. This pass can only append to an established
    path and interpolate between observed endpoints. Neither an unobserved body
    nor a stale optical-flow box renews identity.
    """
    motion = motion_support(scan)
    people = person_observations(scan.tracks)
    histories = defaultdict(list)
    for frame in sorted(result):
        for row in result[frame]:
            histories[row.track_id].append(row)

    endpoints = []
    for identity, history in histories.items():
        if identity in blocked:
            continue
        previous = history[-1].observation
        if previous.frame >= len(scan.quality) - 1 or not any(reliable_marker(p, config) for p in history):
            continue
        key = motion_seed(history, motion, scan.fps)
        if key is None:
            continue
        tail = [p.observation for p in history[-5:]]
        velocity = np.median([(center(b.box) - center(a.box)) / (b.frame - a.frame)
                              for a, b in zip(tail, tail[1:])], axis=0) if len(tail) > 1 else np.zeros(2)
        max_gap = max(1, round(.14 * scan.fps))
        route = []
        last_motion = motion.get(previous.frame, {}).get(key, previous)
        for frame in range(previous.frame + 1, len(scan.quality)):
            gap = frame - previous.frame
            if scan.quality[frame] or gap > max_gap:
                break
            candidate = continuation_measurement(motion.get(frame, {}), people.get(frame, ()),
                                                 key, last_motion, velocity, gap)
            if candidate is None:
                continue
            owner, measured_motion, body = candidate
            if any(other.track_id != identity and iou(other.observation.box, body.box) >= .22
                   for other in result.get(frame, ())):
                break
            # A repeated flow forecast is never used to advance the certified endpoint.
            steps = [Observation(i, blend_box(previous, body, i), "interpolated", body.epoch)
                     for i in range(previous.frame + 1, body.frame)]
            route.extend((*steps, body))
            velocity = .5 * velocity + .5 * (center(measured_motion.box) - center(last_motion.box)) / gap
            key, previous, last_motion = owner, body, measured_motion
        if len(route) < max(3, round(.16 * scan.fps)):
            continue
        for body in route:
            add_inferred(result, identity, body)
        if previous.frame + 1 < len(scan.quality):
            result.unresolved.add(previous.frame + 1)
        endpoints.append((identity, route))
    return endpoints


def continue_marker_handoffs(result, person, scan, aliases, config):
    """Relocate a recently confirmed tag across a raw detector epoch boundary."""
    motion = motion_support(scan)
    observed = person_observations(scan.tracks)
    motion_tracks = {track.id: track for track in scan.motion_tracks}
    histories = defaultdict(list)
    for frame in sorted(result):
        for row in result[frame]:
            histories[row.track_id].append(row)
    transfers = []
    for history in histories.values():
        terminal = history[-1].observation.frame
        recent = [row for row in history if terminal - row.observation.frame <= .32 * scan.fps
                  and reliable_marker(row, config)]
        if not recent:
            continue
        seed = recent[-1]
        start = seed.observation.frame
        raw = [row for row in person.get(start, ()) if row.marker == seed.marker
               and aliases.get(track_epoch(row), track_epoch(row))[0] == seed.track_id]
        key = motion_seed(history, motion, scan.fps)
        if len(raw) != 1 or key is None:
            continue
        track_id, epoch = key
        track = motion_tracks[track_id]
        chain = marker_chain(track, start, epoch, scan.fps, config, observed, raw[0].track_id, raw[0])
        if not chain or chain[-1][0].frame <= terminal:
            continue
        last, hit = chain[-1]
        owner = marker_owner(hit, observed.get(last.frame, ()))
        if owner is None or any(row.track_id == owner and row.marker is not None
                                for frame in range(start, last.frame + 1)
                                for row in person.get(frame, ())):
            continue
        if not any(track_id == owner and any(np.hypot(p.x - hit.x, p.y - hit.y) <= 2
                                             for p in obs.candidates)
                   for track_id, obs in observed[last.frame]):
            continue
        support = {}
        last_check = last.frame + round(.48 * scan.fps)
        marked_frames = {obs.frame for obs, _ in chain}
        for obs in track.observations:
            if not chain[0][0].frame <= obs.frame <= last_check or obs.epoch != epoch:
                continue
            if obs.source == "foreground" or obs.frame in marked_frames:
                support[obs.frame] = [Staff(track.id, obs, None)]
        claim = Reacquisition(track.id, raw[0].track_id, chain)
        transfers.extend(localize_reacquisitions(
            result, [claim], person, support, scan.tracks, aliases, scan.fps, config, retain_chain=True
        ))
    return transfers
