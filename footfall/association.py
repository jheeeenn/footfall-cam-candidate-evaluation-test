"""Validate marker ownership when a foreground component crosses bodies."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
import math

import numpy as np

from .fusion import reliable_marker, track_epoch
from .people import area, center, iou
from .staff_evidence import MarkerHit, Staff, relative
from .tracking import Observation, diagonal


@dataclass(frozen=True)
class Reacquisition:
    motion_id: int
    prior_id: int
    chain: tuple[tuple[Observation, MarkerHit], ...]


def person_observations(tracks):
    """Index observed body boxes with their track identity for spatial checks."""
    index = defaultdict(list)
    for track in tracks:
        for observation in track.observations:
            if observation.source == "person":
                index[observation.frame].append((track.id, observation))
    return index


def marker_owner(marker, people):
    """Return an unambiguous detector body around the marker center."""
    candidates = []
    for track_id, body in people:
        offset = relative(marker,body.box)
        if np.all((.03 <= offset) & (offset <= .97)):
            candidates.append((np.linalg.norm(offset-.5),track_id))
    candidates.sort()
    if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.08):
        return None
    return candidates[0][1]


def strong(hit, config):
    return hit.correlation >= config.anchor_correlation and hit.shape >= config.anchor_shape


def marker_chain(track, start, epoch, fps, config, detector, old_owner, prior):
    """Find three coherent marker positions after a suspected ownership change."""
    max_step = max(2,round(.15*fps))
    limit = start + max(4,round(.60*fps))
    observations = []
    for obs in track.observations:
        if obs.epoch != epoch or not start < obs.frame <= limit:
            continue
        hits = [hit for hit in obs.candidates
                if hit.correlation >= config.motion_threshold and hit.shape >= config.shape_threshold
                and marker_owner(hit,detector.get(obs.frame,())) != old_owner]
        if hits:
            observations.append((obs,hits))
    for index,(first,initial) in enumerate(observations):
        for j,(middle,second) in enumerate(observations[index+1:],index+1):
            if middle.frame-first.frame > max_step:
                break
            for last,third in observations[j+1:]:
                if last.frame-middle.frame > max_step:
                    break
                for a,b,c in product(initial,second,third):
                    if not strong(a,config) or sum(strong(hit,config) for hit in (a,b,c))<2:
                        continue
                    span = last.frame-first.frame
                    share = (middle.frame-first.frame)/span
                    start_xy, finish_xy = np.array((a.x,a.y)),np.array((c.x,c.y))
                    body_scale = min(diagonal(first.box),diagonal(middle.box),diagonal(last.box))
                    if np.linalg.norm(np.array((b.x,b.y))-(
                        start_xy+(finish_xy-start_xy)*share
                    )) > max(7.,.07*body_scale):
                        continue
                    if np.linalg.norm(finish_xy-start_xy) > .42*body_scale*span:
                        continue
                    owners = {owner for obs,hit in ((first,a),(middle,b),(last,c))
                              if (owner:=marker_owner(hit,detector.get(obs.frame,()))) is not None}
                    if len(owners)>1:
                        continue
                    previous = np.array((prior.marker.x,prior.marker.y))
                    advance = start_xy-previous
                    if (np.linalg.norm(advance) > .45*diagonal(prior.observation.box) *
                        max(1,first.frame-prior.observation.frame)
                        or np.dot(advance,finish_xy-start_xy) < -np.linalg.norm(advance)*10):
                        continue
                    return ((first,a),(middle,b),(last,c))
    return ()


def reconcile_motion(person, motion, person_tracks, motion_tracks, fps, config):
    """Reject cross-body support and reacquire only from a coherent marker path."""
    detector = person_observations(person_tracks)
    by_id = {track.id:track for track in motion_tracks}
    suspects = defaultdict(list)
    for frame, people in motion.items():
        independent = [candidate for candidate in person.get(frame,())
                       if reliable_marker(candidate,config)]
        if not independent:
            continue
        for claim in people:
            if claim.marker is None or strong(claim.marker,config):
                continue
            owner = marker_owner(claim.marker,detector.get(frame,()))
            if owner is None:
                continue
            for prior in independent:
                if (prior.track_id != owner and
                    math.hypot(prior.marker.x-claim.marker.x,prior.marker.y-claim.marker.y) >= 15):
                    suspects[claim.track_id].append((frame,owner,prior,claim.observation.epoch))

    replacements = {}
    reacquisitions = []
    for track_id, cases in suspects.items():
        track = by_id[track_id]
        for index in range(len(cases)-1):
            (first,owner,prior,epoch),(last,other,next_prior,next_epoch) = cases[index:index+2]
            if (owner != other or epoch != next_epoch or last-first > max(2,round(.18*fps))
                    or track_epoch(prior) != track_epoch(next_prior)):
                continue
            # An independently confirmed wearer may have a weak marker view at a
            # crossing. Keep their evidence even if this component later switches.
            nearby = max(2,round(.24*fps))
            if any(item.track_id == owner
                   for frame in range(max(0,first-nearby),last+nearby+1)
                   for item in person.get(frame,())):
                continue
            chain = marker_chain(track,last,epoch,fps,config,detector,owner,next_prior)
            if not chain:
                continue
            earliest = first-round(config.pre_roll_s*fps)
            for frame in sorted(motion,reverse=True):
                if frame >= first or frame < earliest:
                    continue
                if any(item.track_id == track_id and reliable_marker(item,config)
                       for item in motion[frame]):
                    earliest = frame+1
                    break
            replacements[track_id] = (earliest,chain[0][0].frame,chain)
            reacquisitions.append(Reacquisition(track_id,prior.track_id,chain))
            break

    if not replacements:
        return motion, reacquisitions
    output = {}
    for frame,people in motion.items():
        kept = [item for item in people if item.track_id not in replacements or not (
            replacements[item.track_id][0] <= frame < replacements[item.track_id][1])]
        if kept:
            output[frame] = kept
    for track_id,(_,_,chain) in replacements.items():
        for obs,hit in chain:
            rows = [item for item in output.get(obs.frame,()) if item.track_id != track_id]
            rows.append(Staff(track_id,obs,hit,0))
            output[obs.frame] = rows
    return output, reacquisitions


def blend_box(first, following, frame):
    fraction = (frame-first.frame)/(following.frame-first.frame)
    return tuple(a+(b-a)*fraction for a,b in zip(first.box,following.box))


def localize_reacquisitions(result, claims, person, motion, person_tracks, aliases, fps, config,
                            *, retain_chain=False):
    """Track the new marker owner with measured body boxes instead of a merged blob."""
    if not claims:
        return []
    transfers = []
    detector = person_observations(person_tracks)
    by_id = {track.id:track for track in person_tracks}
    for claim in claims:
        first = claim.chain[0][0].frame
        last, hit = claim.chain[-1]
        owner = marker_owner(hit,detector[last.frame])
        if owner is None or owner == claim.prior_id:
            continue
        earlier = [item for frame in range(max(0,first-round(.35*fps)),first)
                   for item in person.get(frame,()) if item.track_id == claim.prior_id
                   and reliable_marker(item,config)]
        if not earlier:
            continue
        prior_key = track_epoch(earlier[-1])
        motion_key = claim.motion_id, claim.chain[0][0].epoch
        prior_id = aliases.get(prior_key,prior_key)[0]
        replaced_ids = {prior_id,aliases.get(motion_key,motion_key)[0],claim.motion_id}
        before = earlier[-1].observation
        observations = [body for body in by_id[owner].observations if body.frame >= last.frame]
        if not observations or observations[0].frame != last.frame:
            continue
        after = observations[0]
        if np.linalg.norm(center(before.box)-center(after.box)) > 1.1*diagonal(before.box):
            continue
        measured = [body for body in observations if body.source == "person"
                    and body.frame <= last.frame+round(.48*fps)]
        support = sum(any(item.track_id==claim.motion_id and
                          iou(item.observation.box,body.box)>=.30
                          for item in motion.get(body.frame,())) for body in measured)
        if support < max(3,math.ceil(.55*len(measured))):
            continue
        if any(np.any((offset:=relative(marker,blend_box(before,after,obs.frame))) < 0)
               or np.any(offset > 1) for obs,marker in claim.chain[:-1]):
            continue
        path = [Observation(frame,blend_box(before,after,frame),"interpolated",before.epoch)
                for frame in range(first,last.frame)]
        previous = after
        last_measurement = after.frame
        max_gap = max(2,round(.20*fps))
        # A transferred anchor has a shorter lifetime than directly verified staff.
        end = last.frame + round(min(config.post_roll_s,1.8)*fps)
        for body in observations:
            if body.source == "person":
                last_measurement = body.frame
            if (body.frame > end or body.frame-previous.frame > max_gap
                    or body.frame-last_measurement > max(3,round(.36*fps))
                    or body.epoch != after.epoch):
                break
            scale = diagonal(previous.box)
            if (np.linalg.norm(center(body.box)-center(previous.box)) > .50*scale
                    or not .65 <= diagonal(body.box)/scale <= 1.54):
                break
            path.extend(Observation(frame,blend_box(previous,body,frame),"interpolated",body.epoch)
                        for frame in range(previous.frame+1,body.frame))
            path.append(body)
            previous = body
        accepted = []
        chain_markers = {sample.frame: hit for sample, hit in claim.chain} if retain_chain else {}
        for body in path:
            frame = body.frame
            if any(item.track_id not in replaced_ids and
                   iou(item.observation.box,body.box) >= .45 for item in result.get(frame,())):
                break
            candidates = [item.marker for item in result.get(frame,())
                          if item.track_id in replaced_ids and item.marker is not None]
            if frame in chain_markers:
                candidates.append(chain_markers[frame])
            marker = max(candidates,key=lambda hit: hit.correlation,default=None)
            if marker is not None and np.any((relative(marker,body.box) < 0) |
                                             (relative(marker,body.box)>1)):
                marker = None
            others = [item for item in result.get(frame,())
                      if item.track_id not in replaced_ids]
            result[frame] = others + [Staff(prior_id,body,marker,
                                              min(abs(frame-obs.frame) for obs,_ in claim.chain))]
            if body.source == "person":
                accepted.append(body)
        if len(accepted) >= 3:
            transfers.append((owner,accepted[-1]))
    return transfers


def remove_stale_tails(result, fps):
    """Retire a frozen, unmarked flow tail when a confirmed path continues past it."""
    by_id = defaultdict(dict)
    for frame, rows in result.items():
        for row in rows:
            by_id[row.track_id][frame] = row

    joins = []
    minimum = max(3, round(.16*fps))
    for track_id, rows in by_id.items():
        end = max(rows)
        last = rows[end]
        if last.marker is not None or last.observation.source != "flow":
            continue
        frozen = center(last.observation.box)
        tail = []
        for frame in range(end, max(-1,end-round(.45*fps)), -1):
            row = rows.get(frame)
            if (row is None or row.marker is not None
                    or row.observation.source not in ("flow", "interpolated")
                    or np.linalg.norm(center(row.observation.box)-frozen) > 3):
                break
            tail.append(frame)
        if len(tail) < minimum:
            continue
        # Include the transition into the frozen tail if the alternative already exists.
        start = min(tail)
        if (prior := rows.get(start-1)) is not None and prior.marker is None:
            if prior.observation.source == "interpolated":
                start -= 1
        previous = rows.get(start-1)
        older = rows.get(start-1-max(2,round(.16*fps)))
        if previous is None or older is None:
            continue
        delta = frozen-center(older.observation.box)
        scale = diagonal(last.observation.box)
        if np.linalg.norm(delta) < .25*scale:
            continue
        candidates = set.intersection(*[
            {row.track_id for row in result[frame] if row.track_id != track_id}
            for frame in range(start,end+1)
        ])
        successors = []
        for candidate in candidates:
            next_rows = by_id[candidate]
            initial = center(next_rows[start].observation.box)
            advance = center(next_rows[end].observation.box)-initial
            if (np.linalg.norm(initial-center(previous.observation.box)) <= .40*scale
                    and np.linalg.norm(advance) >= .35*scale
                    and np.dot(advance,delta) >= .75*np.linalg.norm(advance)*np.linalg.norm(delta)
                    and any(row.observation.source == "person"
                            for frame,row in next_rows.items()
                            if end <= frame <= end+max(2,round(.20*fps)))):
                successors.append(candidate)
        if len(successors) != 1:
            continue
        successor = successors[0]
        for frame in range(start,end+1):
            result[frame] = [row for row in result[frame] if row.track_id != track_id]
        limit = max(4,round(.40*fps))
        first_body = next((rows[f].observation for f in range(start-1,start-limit,-1)
                           if f in rows and rows[f].observation.source == "person"),None)
        next_body = next((row.observation for frame in range(start,end+1)
                          if (row := by_id[successor][frame]).observation.source == "person"),None)
        if first_body and next_body and next_body.frame-first_body.frame <= limit:
            for frame in range(first_body.frame+1,next_body.frame):
                expected = blend_box(first_body,next_body,frame)
                result[frame] = [replace(row,observation=Observation(
                    frame,expected,"interpolated",row.observation.epoch
                )) if (row.track_id in (track_id,successor) and row.marker is None
                       and row.observation.source == "foreground"
                       and area(row.observation.box) > 1.32*area(expected)
                       and iou(row.observation.box,expected) >= .24) else row
                    for row in result[frame]]
        joins.append((track_id,successor))
    return joins


def body_velocity(rows):
    first, last = rows[0], rows[-1]
    return (center(last.box)-center(first.box))/(last.frame-first.frame)


def projected_centers(left, right, fps):
    """Check independent approaches to either side of a gap before interpolating."""
    if len(left) < 2 or len(right) < 2:
        return False
    first, following = left[-1],right[0]
    v, w = body_velocity(left),body_velocity(right)
    span = following.frame-first.frame
    scale = min(diagonal(first.box),diagonal(following.box))
    travel = center(following.box)-center(first.box)
    return (span <= max(3,round(.36*fps))
            and np.dot(v,w) > .55*np.linalg.norm(v)*np.linalg.norm(w)
            and all(np.linalg.norm(travel-speed*span) <= .42*scale for speed in (v,w))
            and .62 <= diagonal(first.box)/diagonal(following.box) <= 1.62)


def gap_anchors(rows, fps, config):
    detector_frames = {row.observation.frame for row in rows
                       if row.observation.source == "person"}
    return [row.observation for row in rows if (
        row.observation.source == "person" or reliable_marker(row,config)
        or (row.marker is not None and any(abs(frame-row.observation.frame) <=
            max(2,round(.08*fps)) for frame in detector_frames))
    )]


def bridge_short_gaps(result, tracks, motion_tracks, aliases, fps, config, quality):
    """Reconnect a short offline gap using measured paths on both sides."""
    frames = sorted(result)
    joins = []
    for left, right in zip(frames,frames[1:]):
        if not 1 < right-left <= max(3,round(.64*fps)):
            continue
        if any(quality[left:right+1]) or len(result[left]) != 1 or len(result[right]) != 1:
            continue
        a, b = result[left][0],result[right][0]
        if a.seed_distance > round(config.post_roll_s*fps):
            continue
        context = max(4,round(.32*fps))
        early = [row for f in range(max(0,left-context),left+1)
                 for row in result.get(f,()) if row.track_id == a.track_id]
        late = [row for f in range(right,right+context+1)
                for row in result.get(f,()) if row.track_id == b.track_id]
        measured_left = gap_anchors(early, fps, config)
        measured_right = gap_anchors(late, fps, config)
        path = []
        start = left+1

        # A previously linked foreground track can outlive a drifting detector box.
        if a.track_id == b.track_id:
            supported = []
            for track in motion_tracks:
                samples = {o.frame:o for o in track.observations
                           if left-context <= o.frame <= right+context and
                           aliases.get((track.id,o.epoch)) == (a.track_id,a.observation.epoch)}
                if (all(f in samples and samples[f].source == "foreground"
                        for f in range(left+1,right))
                        and any(o.frame <= left and iou(o.box,samples[o.frame].box) >= .36
                                for row in early if (o := row.observation).frame in samples)
                        and sum(iou(o.box,samples[o.frame].box) >= .36
                                for o in measured_right if o.frame in samples) >= 2):
                    supported.append(samples)
            if len(supported) == 1:
                samples = supported[0]
                while start-1 in samples and start > left-context+1:
                    f = start-1
                    row = next((r for r in early if r.observation.frame == f),None)
                    if (len(result.get(f,())) != 1 or quality[f]
                            or row is None or row.marker is not None
                            or row.observation.source not in ("flow", "interpolated")
                            or samples[f].source != "foreground"
                            or iou(row.observation.box,samples[f].box) >= .18):
                        break
                    start -= 1
                path = [samples[f] for f in range(start,right)]

        # Require detector updates inside a longer gap. An untracked blob is insufficient.
        if not path and measured_right:
            supported = []
            for track in tracks:
                samples = {o.frame:o for o in track.observations if left-2 <= o.frame <= right}
                if (not all(f in samples for f in range(left+1,right+1))
                        or not any(iou(samples[f].box,row.observation.box) >= .45
                                   for row in early if (f := row.observation.frame) in samples)
                        or not any(iou(samples[f].box,b.observation.box) >= .45
                                   for f in (right-1,right) if f in samples)):
                    continue
                sequence = [samples[f] for f in range(left+1,right+1)]
                if (len({o.epoch for o in sequence}) == 1
                        and sum(o.source == "person" for o in sequence) >= 2
                        and all(np.linalg.norm(center(x.box)-center(y.box)) <= .36*diagonal(x.box)
                                for x,y in zip(sequence,sequence[1:]))):
                    supported.append(sequence[:-1])
            if len(supported) == 1:
                path = supported[0]

        # For a brief merged or missing region, agree on a person-sized path
        # from opposite directions using two independent updates on each side.
        if (not path and measured_right and measured_right[0].frame == right
                and projected_centers(measured_left[-3:],measured_right[:3],fps)):
            first, following = measured_left[-1],measured_right[0]
            if not any(quality[first.frame:following.frame+1]) and all(
                   len(result.get(f,())) <= 1 and
                   all(row.track_id == a.track_id and row.marker is None
                       for row in result.get(f,()))
                   for f in range(first.frame+1,right)):
                path = [Observation(f,blend_box(first,following,f),"interpolated",first.epoch)
                        for f in range(first.frame+1,right)]

        if not path:
            continue
        for body in path:
            result[body.frame] = [Staff(a.track_id,body,None,
                                        min(abs(body.frame-left)+a.seed_distance,
                                            right-body.frame+b.seed_distance))]
        if a.track_id != b.track_id:
            joins.append((a.track_id,b.track_id))
    return joins


def join_fragments(result, joins):
    """Share an ID across an unambiguous sequence of non-coexisting fragments."""
    successors, predecessors = defaultdict(set), defaultdict(set)
    for first, second in joins:
        successors[first].add(second)
        predecessors[second].add(first)
    if not successors:
        return
    observed = defaultdict(set)
    for frame, rows in result.items():
        for row in rows:
            observed[row.track_id].add(frame)
    aliases = {}
    for first in successors.keys()-predecessors.keys():
        sequence = [first]
        occupied = observed[first].copy()
        current = first
        while len(successors[current]) == 1:
            following = next(iter(successors[current]))
            if len(predecessors[following]) != 1 or observed[following] & occupied:
                break
            sequence.append(following)
            occupied.update(observed[following])
            current = following
        aliases.update(dict.fromkeys(sequence,min(sequence)))
    for frame, rows in result.items():
        result[frame] = [replace(row,track_id=aliases[row.track_id])
                         if row.track_id in aliases and aliases[row.track_id] != row.track_id else row
                         for row in rows]
