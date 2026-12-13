"""Combine complementary body-track evidence without assuming a single staff member."""

from collections import Counter, defaultdict
from dataclasses import replace

import numpy as np

from .people import center, iou
from .staff_evidence import EvidenceConfig, Staff, interpolation, relative
from .tracking import diagonal


def same_body(a, b):
    """Require overlapping envelopes and compatible body centers."""
    return (iou(a, b) >= .24
            and np.linalg.norm(center(a)-center(b)) <= .30*max(diagonal(a), diagonal(b)))


def track_epoch(staff):
    return staff.track_id, staff.observation.epoch


def marker_distance(first, second):
    if first.marker is None or second.marker is None:
        return None
    return np.hypot(first.marker.x-second.marker.x, first.marker.y-second.marker.y)


def reliable_marker(item, config):
    marker = item.marker
    return (marker is not None and marker.correlation >= config.anchor_correlation
            and marker.shape >= config.anchor_shape)


def pairings(first, second):
    possibles = []
    for a in first:
        for b in second:
            distance = marker_distance(a,b)
            if distance is not None and distance >= 12:
                continue
            if same_body(a.observation.box,b.observation.box):
                shared_marker = distance is not None and distance <= 6
                possibles.append((shared_marker,iou(a.observation.box,b.observation.box),
                                  track_epoch(a),track_epoch(b)))
    chosen, left, right = [], set(), set()
    for _, _, a, b in sorted(possibles, reverse=True):
        if a not in left and b not in right:
            chosen.append((a,b))
            left.add(a)
            right.add(b)
    return chosen


def linked_ids(person, foreground, fps, config=EvidenceConfig()):
    counts, shared, markers, conflicts = Counter(), Counter(), Counter(), Counter()
    reliable, weak_conflicts = set(), set()
    for frame in sorted(person.keys() & foreground.keys()):
        counts.update(pairings(person[frame], foreground[frame]))
        for a in person[frame]:
            for b in foreground[frame]:
                key = (track_epoch(a),track_epoch(b))
                shared[key] += 1
                distance = marker_distance(a,b)
                if distance is None:
                    continue
                if distance <= 6 and same_body(a.observation.box,b.observation.box):
                    markers[key] += 1
                    if reliable_marker(a,config) and reliable_marker(b,config):
                        reliable.add(key)
                elif distance >= 12:
                    if reliable_marker(a,config) and reliable_marker(b,config):
                        conflicts[key] += 1
                    else:
                        weak_conflicts.add(key)
    series = defaultdict(dict)
    for frame, people in person.items():
        for staff in people:
            series[track_epoch(staff)][frame] = staff
    for frame, people in foreground.items():
        for staff in people:
            series[track_epoch(staff)][frame] = staff
    primary = {track_epoch(staff) for people in person.values() for staff in people}
    aliases, members = {}, {}

    def compatible(a, b):
        if conflicts[a,b] or conflicts[b,a]:
            return False
        if (a in primary) != (b in primary):
            return True
        frames = series[a].keys() & series[b].keys()
        if not frames:
            return True
        # A motion track can support sequential detector fragments, but cannot
        # join independently supported bodies that coexist on different paths.
        # Allow a stale tail after both fragments separately shared real anchors
        # with the same opposite-branch track.
        for frame in frames:
            first, second = series[a][frame],series[b][frame]
            if (marker_distance(first,second) or 0) >= 12:
                return False
            if not same_body(first.observation.box,second.observation.box) and max(
                first.seed_distance,second.seed_distance
            ) < round(.65*fps):
                return False
        return True

    minimum_markers = max(2,round(.10*fps))
    ranked = sorted(counts,key=lambda pair: (pair in reliable and markers[pair] >= minimum_markers,
                                            markers[pair],counts[pair]),reverse=True)
    for a,b in ranked:
        key = (a,b)
        anchored = key in reliable and markers[key] >= minimum_markers
        geometric = (key not in weak_conflicts and counts[key] >= max(4,round(.28*fps))
                     and counts[key]/shared[key] >= .64)
        if conflicts[key] or not (anchored or geometric):
            continue
        root_a, root_b = aliases.get(a,a), aliases.get(b,b)
        if root_a == root_b:
            continue
        left, right = members.get(root_a,{a}), members.get(root_b,{b})
        if not anchored and (len(left)>1 or len(right)>1):
            continue
        if all(compatible(x,y) for x in left for y in right):
            root = min(root_a,root_b)
            members[root] = left | right
            for member in members[root]:
                aliases[member] = root
    return aliases


def merge_pair(first, second):
    close = same_body(first.observation.box, second.observation.box)
    if close:
        loc = first if first.observation.source in ("person","flow") else second
    else:
        order = {"person": 0, "foreground": 1, "flow": 2, "interpolated": 3}
        loc = min((first, second), key=lambda item: (
            item.marker is None, item.seed_distance, order[item.observation.source]))
    hits = [item.marker for item in (first, second) if item.marker is not None
            and np.linalg.norm(relative(item.marker, loc.observation.box) - .5) < .59]
    return replace(loc, marker=max(hits, key=lambda hit: hit.correlation, default=None),
                   seed_distance=min(first.seed_distance,second.seed_distance))


def detach_merged_tails(person, foreground, aliases, fps):
    """Require fresh support when a linked foreground envelope splits off."""
    output = {}
    detached = set()
    for frame in sorted(foreground):
        primary = {aliases.get(track_epoch(item),track_epoch(item)):item
                   for item in person.get(frame, ())}
        for motion in foreground[frame]:
            key = track_epoch(motion)
            alternate = primary.get(aliases.get(key,key))
            if motion.marker is not None:
                detached.discard(key)
            elif alternate is not None:
                foreground_box, person_box = motion.observation.box, alternate.observation.box
                if same_body(foreground_box,person_box):
                    detached.discard(key)
                elif (alternate.seed_distance <= round(.45*fps)
                      and alternate.observation.source != "interpolated"
                      and diagonal(foreground_box) >= 1.42*diagonal(person_box)):
                    detached.add(key)
            if key not in detached:
                output.setdefault(frame,[]).append(motion)
    return output


def stationary_bridges(result, tracks, fps, config):
    """Bridge a bracketed stationary period only on a continuously observed person track."""
    active = sorted(result)
    potential = [(a,b) for a,b in zip(active,active[1:]) if 1 < b-a <= round(4.4*fps)]
    if not potential:
        return
    minimum_support = max(3,round(.17*fps))
    support_window = max(minimum_support, round(.36*fps))
    proposals = defaultdict(list)
    for track in tracks:
        groups = defaultdict(list)
        for obs in track.observations:
            groups[obs.epoch].append(obs)
        for group in groups.values():
            direct = {obs.frame:obs for obs in group}
            filled = {obs.frame:obs for obs in interpolation(group,fps,config)}
            for left,right in potential:
                if right <= group[0].frame or left >= group[-1].frame:
                    continue
                if any(index not in filled for index in range(left,right+1)):
                    continue
                support = [sum(any(same_body(direct[i].box, p.observation.box)
                                   for p in result.get(i, ()))
                               for i in range(*frames) if i in direct)
                           for frames in ((left-support_window,left+1),(right,right+support_window+1))]
                if min(support) < minimum_support:
                    continue
                middle = [filled[i] for i in range(left+1,right)]
                if sum(obs.source=="person" for obs in middle) < .25*len(middle):
                    continue
                origin = center(filled[left].box)
                if max(np.linalg.norm(center(obs.box)-origin) for obs in middle) > .45*diagonal(
                    filled[left].box
                ):
                    continue
                matching = [p for p in result[left] + result[right] if (
                    same_body(p.observation.box, filled[p.observation.frame].box))]
                if not matching:
                    continue
                track_id = min(p.track_id for p in matching)
                proposals[left,right].append([Staff(track_id, obs, None) for obs in middle])
    for solutions in proposals.values():
        if len(solutions) == 1:
            for staff in solutions[0]:
                result[staff.observation.frame] = [staff]


def stationary_preroll(result, confirmed_person, tracks, fps, config):
    """Use later confirmation to cover a recently stationary, continuously observed body."""
    max_history = round(config.bridge_s*fps)
    minimum = max(5, round(.55*fps))
    proposals = defaultdict(list)
    for track in tracks:
        groups = defaultdict(list)
        for obs in track.observations:
            groups[obs.epoch].append(obs)
        for group in groups.values():
            start = next((obs for obs in group if any(p.track_id == track.id
                         for p in confirmed_person.get(obs.frame, ()))), None)
            if start is None or start.frame-group[0].frame < minimum:
                continue
            rows = {obs.frame:obs for obs in interpolation(group, fps, config)}
            x, y = center(start.box)
            max_shift = .30*diagonal(start.box)
            previous = []
            for frame in range(start.frame-1,max(-1,start.frame-max_history-1),-1):
                body = rows.get(frame)
                if body is None or frame in result:
                    break
                cx, cy = center(body.box)
                if np.hypot(cx-x,cy-y) > max_shift:
                    break
                if not .64 <= diagonal(body.box)/max(1.,diagonal(start.box)) <= 1.55:
                    break
                previous.append(body)
            if len(previous) < minimum or sum(obs.source == "person" for obs in previous) < .29*len(previous):
                continue
            person_anchors = [start.frame, *(obs.frame for obs in previous if obs.source == "person")]
            person_anchors.append(previous[-1].frame)
            if max(a-b for a,b in zip(person_anchors,person_anchors[1:])) > round(.45*fps):
                continue
            for obs in previous:
                proposals[obs.frame].append(Staff(track.id, obs, None))
    for frame, people in proposals.items():
        if len(people) == 1:
            result[frame] = people


def merge_branches(person, foreground, person_tracks, fps, config, offline=True,
                   stationary=True, aliases=None):
    """Merge mutually supported staff boxes and prefer localized person detections."""
    if aliases is None:
        aliases = linked_ids(person, foreground, fps, config) if offline else {}
    if aliases:
        foreground = detach_merged_tails(person,foreground,aliases,fps)
    combined = {}
    for frame in sorted(person.keys() | foreground.keys()):
        first = list(person.get(frame, ()))
        second = list(foreground.get(frame, ()))
        pairs = set(pairings(first, second))
        items = []
        used = set()
        for a in first:
            key = track_epoch(a)
            canonical = aliases.get(key,key)
            partners = []
            for b in second:
                other = track_epoch(b)
                distance = marker_distance(a,b)
                linked = aliases.get(other,other) == canonical
                if other in used:
                    continue
                if distance is not None and distance >= 12 and (
                    not linked or (reliable_marker(a,config) and reliable_marker(b,config))
                ):
                    continue
                if linked or (key,other) in pairs:
                    partners.append(b)
            if not partners:
                items.append(replace(a,track_id=canonical[0]))
                continue
            b = max(partners,key=lambda other: (
                aliases.get(track_epoch(other),track_epoch(other)) == canonical,
                iou(a.observation.box,other.observation.box)))
            used.add(track_epoch(b))
            items.append(replace(merge_pair(a,b),track_id=canonical[0]))
        for b in second:
            other = track_epoch(b)
            if other in used:
                continue
            target = aliases.get(other,other)[0]
            if any(item.track_id == target and (marker_distance(item,b) or 0) >= 12
                   and reliable_marker(item,config) and reliable_marker(b,config)
                   for item in items):
                target = b.track_id
            items.append(replace(b,track_id=target))
        winners = {}
        for person_item in items:
            old = winners.get(person_item.track_id)
            if old is None or (person_item.marker is None,person_item.seed_distance) < (
                old.marker is None,old.seed_distance
            ):
                winners[person_item.track_id] = person_item
        combined[frame] = list(winners.values())
    if offline and stationary:
        stationary_bridges(combined, person_tracks, fps, config)
        stationary_preroll(combined, person, person_tracks, fps, config)
    return combined
