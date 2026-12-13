"""Spatial marker proposals and bounded person-track confirmation."""

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .marker import highpass
from .tracking import Observation, diagonal


@dataclass(frozen=True)
class MarkerHit:
    x: int
    y: int
    correlation: float
    shape: float


@dataclass(frozen=True)
class EvidenceConfig:
    threshold: float = .846
    shape_threshold: float = .28
    proposals: int = 3
    hits: int = 3
    window_s: float = .55
    pre_roll_s: float = 2.4
    post_roll_s: float = 2.2
    bridge_s: float = 8.
    interpolation_s: float = .36
    anchor_correlation: float = .885
    anchor_shape: float = .53
    motion_threshold: float = .855


@dataclass(frozen=True)
class Staff:
    track_id: int
    observation: Observation
    marker: MarkerHit | None
    seed_distance: float = math.inf


class MarkerSearch:
    """Share native-resolution correlation maps and keep per-body peaks."""

    def __init__(self, templates, peaks=3):
        self.templates = templates
        self.shapes = [highpass(template) for template in templates]
        self.peaks = peaks
        self.context = max([17] + [max(template.shape)//2 for template in templates])

    @staticmethod
    def area(box):
        return (box[2]-box[0]) * (box[3]-box[1])

    def crops(self, boxes, width, height):
        """Merge crops only when a shared rectangle processes fewer pixels."""
        groups = []
        for index, (x0, y0, x1, y1) in enumerate(boxes):
            rect = (max(0, int(x0)-self.context), max(0, int(y0)-self.context),
                    min(width, int(x1)+self.context+1), min(height, int(y1)+self.context+1))
            members = [index]
            add = []
            for other, indices in groups:
                union = (min(rect[0],other[0]), min(rect[1],other[1]),
                         max(rect[2],other[2]), max(rect[3],other[3]))
                if self.area(union) <= .94*(self.area(rect)+self.area(other)):
                    rect = union
                    members.extend(indices)
                else:
                    add.append((other,indices))
            groups = add + [(rect,members)]
        return groups

    def maps(self, patch):
        ph, pw = patch.shape
        values = np.full((ph,pw), -1, np.float32)
        template_ids = np.zeros((ph,pw), np.int32)
        for index, template in enumerate(self.templates):
            th, tw = template.shape
            if th > ph or tw > pw:
                continue
            corr = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
            ys, xs = slice(th//2, ph-th//2), slice(tw//2, pw-tw//2)
            target = values[ys,xs]
            better = corr > target
            np.copyto(target,corr,where=better)
            np.copyto(template_ids[ys,xs],index,where=better)
        return values, template_ids

    def body_peaks(self, patch, values, template_ids, left, top, box):
        x0, y0, x1, y1 = box
        w, h = x1-x0, y1-y0
        ph, pw = patch.shape
        # Every body retains its own inset and peak suppression, even on a shared map.
        a, b = max(0, math.ceil(x0+.055*w)-left), min(pw, math.floor(x1-.055*w)-left+1)
        c, d = max(0, math.ceil(y0+.055*h)-top), min(ph, math.floor(y1-.055*h)-top+1)
        if a >= b or c >= d:
            return []
        scores = values[c:d,a:b].copy()
        hits = []
        for _ in range(self.peaks):
            _, score, _, (px,py) = cv2.minMaxLoc(scores)
            if score < .74:
                break
            x, y = px+a, py+c
            template_index = template_ids[y,x]
            th, tw = self.templates[template_index].shape
            native = patch[y-th//2:y+th//2+1, x-tw//2:x+tw//2+1]
            if int(native.max()) - int(native.min()) >= 26:
                detail = highpass(native)
                shape = float(cv2.matchTemplate(detail, self.shapes[template_index],
                                                cv2.TM_CCOEFF_NORMED)[0,0])
                hits.append(MarkerHit(x+left,y+top,score,shape))
            scores[max(0,py-9):py+10,max(0,px-9):px+10] = -1
        return hits

    def search_many(self, gray, boxes):
        height, width = gray.shape
        output = [[] for _ in boxes]
        for (left, top, right, bottom), indices in self.crops(boxes,width,height):
            patch = gray[top:bottom,left:right]
            values, template_ids = self.maps(patch)
            for index in indices:
                output[index] = self.body_peaks(patch,values,template_ids,left,top,boxes[index])
        return output



def relative(hit, box):
    x0, y0, x1, y1 = box
    return np.array(((hit.x-x0)/max(1., x1-x0), (hit.y-y0)/max(1., y1-y0)))


def assign_hits(gray, searcher, *branches):
    """Share search across branches while resolving candidate ownership within each branch."""
    boxes = [obs.box for branch in branches for obs in branch]
    peaks = iter(searcher.search_many(gray,boxes))
    for observations in branches:
        for observation in observations:
            for candidate in next(peaks):
                offset = np.linalg.norm(relative(candidate, observation.box)-.5)
                alternatives = [np.linalg.norm(relative(candidate, other.box)-.5)
                                for other in observations if other is not observation]
                if min(alternatives, default=math.inf) > offset + .09:
                    observation.candidates.append(candidate)


def qualified_windows(observations, fps, config):
    eligible = []
    for observation in observations:
        candidates = [c for c in observation.candidates[:config.proposals]
                      if c.correlation >= config.threshold and c.shape >= config.shape_threshold]
        if candidates:
            eligible.append((observation, candidates))
    events = []
    minimum_span = max(2, round(.095 * fps))
    max_span = max(minimum_span, round(config.window_s * fps))
    for start, (first, seeds) in enumerate(eligible):
        for seed in seeds:
            position = relative(seed, first.box)
            points = [(first, seed)]
            for last, options in eligible[start+1:]:
                if last.frame - first.frame > max_span:
                    break
                viable = [hit for hit in options
                          if np.linalg.norm(relative(hit, last.box)-position) <= .24]
                if not viable:
                    continue
                points.append((last, max(viable, key=lambda item: item.correlation)))
                if len(points) < config.hits or last.frame-first.frame < minimum_span:
                    continue
                delta = np.array((points[-1][1].x-seed.x, points[-1][1].y-seed.y))
                start_center = np.array(((first.box[0]+first.box[2])/2, (first.box[1]+first.box[3])/2))
                end_box = points[-1][0].box
                displacement = np.array(((end_box[0]+end_box[2])/2,
                                         (end_box[1]+end_box[3])/2)) - start_center
                body_motion = np.linalg.norm(displacement)
                moves_with_body = (body_motion >= 6 and np.linalg.norm(delta) >= 5
                                   and np.dot(delta, displacement) > .25 * body_motion**2)
                stationary = (body_motion <= 7 and sum(
                    hit.correlation >= .925 and hit.shape >= .46 for _, hit in points
                ) >= config.hits)
                reliable_anchor = any(hit.correlation >= config.anchor_correlation
                                      and hit.shape >= config.anchor_shape for _, hit in points)
                if reliable_anchor and (moves_with_body or stationary):
                    events.append(tuple((sample.frame, hit) for sample, hit in points))
                    break
    return events


def interpolation(observations, fps, config):
    maximum = max(0, round(config.interpolation_s * fps))
    for index, first in enumerate(observations):
        yield first
        if index + 1 >= len(observations):
            continue
        following = observations[index+1]
        gap = following.frame - first.frame
        if gap <= 1 or gap > maximum+1:
            continue
        if np.linalg.norm(np.asarray(first.box)-following.box) > .95*diagonal(first.box):
            continue
        for step in range(1, gap):
            fraction = step / gap
            box = tuple(a + (b-a)*fraction for a,b in zip(first.box, following.box))
            yield Observation(first.frame+step, box, "interpolated", first.epoch)


def classify(tracks, fps, config, mode="offline"):
    """Causal confirmation or offline classification of continuous track epochs."""
    result = defaultdict(list)
    pre = round(config.pre_roll_s * fps)
    post = round(config.post_roll_s * fps)
    bridge = round(config.bridge_s * fps)
    for track in tracks:
        groups = defaultdict(list)
        for observation in track.observations:
            groups[observation.epoch].append(observation)
        for observations in groups.values():
            events = qualified_windows(observations, fps, config)
            if not events:
                continue
            direct = {}
            confirmation = []
            for event in events:
                confirmed_at = event[-1][0]
                confirmation.append(confirmed_at)
                for frame, hit in event:
                    if mode == "causal" and frame != confirmed_at:
                        continue
                    if frame not in direct or hit.correlation > direct[frame].correlation:
                        direct[frame] = hit
            anchors = sorted(direct)
            if mode == "causal":
                anchors = sorted(set(confirmation))
            samples = interpolation(observations, fps, config) if mode == "offline" else observations
            for observation in samples:
                frame = observation.frame
                location = bisect_left(anchors, frame)
                before = frame - anchors[location-1] if location else math.inf
                after = anchors[location] - frame if location < len(anchors) else math.inf
                causal = after == 0 or before <= post
                offline = after <= pre or before <= post or before + after <= bridge
                active = causal if mode == "causal" else offline
                if active:
                    distance = min(before, after) if mode == "offline" else 0 if after == 0 else before
                    result[frame].append(Staff(track.id, observation, direct.get(frame), distance))
    return result
