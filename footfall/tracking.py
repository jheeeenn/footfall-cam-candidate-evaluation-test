"""Short-range anonymous body associations with explicit ambiguity and coast limits."""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from .people import Box, Person, area, center, clip_box, intersection, iou


@dataclass
class Observation:
    frame: int
    box: Box
    source: str
    epoch: int
    candidates: list = field(default_factory=list)


@dataclass
class Track:
    id: int
    box: Box
    velocity: np.ndarray
    last_anchor: int
    observations: list[Observation] = field(default_factory=list)
    epoch: int = 0
    ambiguous: bool = False


def move_box(box, delta):
    dx, dy = delta
    return box[0]+dx, box[1]+dy, box[2]+dx, box[3]+dy


def diagonal(box):
    return math.hypot(box[2]-box[0], box[3]-box[1])


def pair_cost(expected, detected):
    ratio = area(detected) / max(area(expected), 1.)
    if not .34 <= ratio <= 2.9:
        return math.inf
    dist = np.linalg.norm(center(expected) - center(detected)) / max(18., diagonal(expected))
    overlap = iou(expected, detected)
    if dist > .46 or (overlap < .08 and dist > .25):
        return math.inf
    return .68 * (1 - overlap) + .71 * dist + .17 * abs(math.log(ratio))


def local_flow(previous, current, tracks):
    """Estimate translation from central patch features with a round-trip check."""
    points, owners = [], []
    for index, track in enumerate(tracks):
        x0, y0, x1, y1 = track.box
        dx, dy = (x1-x0)*.19, (y1-y0)*.19
        x0, x1 = int(x0+dx), int(x1-dx)
        y0, y1 = int(y0+dy), int(y1-dy)
        if x1-x0 < 7 or y1-y0 < 7:
            continue
        patch = previous[y0:y1, x0:x1]
        found = cv2.goodFeaturesToTrack(patch, 18, .035, 5)
        if found is not None:
            points.extend(found[:, 0, :] + (x0, y0))
            owners.extend([index] * len(found))
    if not points:
        return {}
    seed = np.asarray(points, np.float32).reshape(-1, 1, 2)
    next_points, valid, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, seed, None, winSize=(23, 23), maxLevel=2)
    if next_points is None:
        return {}
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, next_points, None, winSize=(23, 23), maxLevel=2)
    if back is None:
        return {}
    displacement = (next_points - seed)[:, 0, :]
    good = (valid[:, 0] & reverse[:, 0]).astype(bool)
    good &= np.linalg.norm((back-seed)[:, 0, :], axis=1) <= 1.6
    owners = np.asarray(owners)
    flow = {}
    for index, track in enumerate(tracks):
        values = displacement[good & (owners == index)]
        if len(values) < 5:
            continue
        median = np.median(values, axis=0)
        dispersion = np.median(np.linalg.norm(values-median, axis=1))
        if dispersion < 4 and np.linalg.norm(median) < .42 * diagonal(track.box):
            flow[track.id] = median
    return flow


class BodyTracker:
    def __init__(self, fps, use_flow=True, use_foreground=True, foreground_only=False):
        self.max_coast = max(2, round(.52 * fps))
        self.max_flow = max(2, round(.28 * fps))
        self.use_flow = use_flow
        self.use_foreground = use_foreground
        self.foreground_only = foreground_only
        self.active = []
        self.finished = []
        self.next_id = 1
        self.previous = None

    def update(self, frame, gray, detections, foreground, exposure_bad=False):
        height, width = gray.shape
        flow = {}
        if self.use_flow and not exposure_bad and self.previous is not None:
            flow = local_flow(self.previous, gray, self.active)
        # A pre-exposure image must not be the optical-flow reference after a flash.
        self.previous = None if exposure_bad else gray
        guesses = [clip_box(move_box(track.box, flow.get(track.id, track.velocity)),
                            width, height) for track in self.active]
        min_area = (.052 * min(width, height))**2
        max_area = .10 * width * height
        components = [box for box in foreground if min_area <= area(box) <= max_area
                      and min(box[2]-box[0], box[3]-box[1]) >= .038 * min(width, height)]
        observations = ([Person(box, .3, "foreground") for box in components]
                        if self.foreground_only else detections)
        matches, ambiguous, consumed = self.assign(guesses, observations)
        if self.use_foreground and not self.foreground_only and components:
            self.attach_foreground(guesses, observations, matches, ambiguous, components)

        current, keep = [], []
        for index, track in enumerate(self.active):
            matched = matches.get(index)
            guess = guesses[index]
            if index in ambiguous:
                if not track.ambiguous:
                    track.epoch += 1
                track.ambiguous = True
            if matched is not None:
                # Detector positions are preferred over propagated positions.
                velocity = center(matched.box) - center(track.box)
                track.velocity = .48 * track.velocity + .52 * velocity
                track.last_anchor = frame
                track.box = matched.box
                if index not in ambiguous:
                    track.ambiguous = False
                    current.append(self.record(track, frame, matched.source))
            else:
                track.velocity *= .80
                track.box = guess
                if (track.id in flow and not track.ambiguous
                        and frame - track.last_anchor <= self.max_flow):
                    current.append(self.record(track, frame, "flow"))
            if frame - track.last_anchor <= self.max_coast and area(track.box) >= min_area/4:
                keep.append(track)
            else:
                self.finished.append(track)

        for index, person in enumerate(observations):
            if index in consumed:
                continue
            # A second proposal beside an already updated track must not fork evidence.
            if any(iou(person.box, track.box) >= .52 for track in keep):
                continue
            track = Track(self.next_id, person.box, np.zeros(2), frame)
            self.next_id += 1
            keep.append(track)
            current.append(self.record(track, frame, person.source))
        self.active = keep
        return current

    @staticmethod
    def record(track, frame, source):
        observation = Observation(frame, track.box, source, track.epoch)
        track.observations.append(observation)
        return observation

    @staticmethod
    def assign(guesses, detections):
        matches, ambiguous, consumed = {}, set(), set()
        costs = np.asarray([[pair_cost(box, person.box) for person in detections]
                            for box in guesses], dtype=float)
        if not costs.size:
            return matches, ambiguous, consumed
        # Strong near ties suggest a crossing or one merged person proposal.
        for j, person in enumerate(detections):
            order = np.argsort(costs[:, j])
            if (len(order) > 1 and costs[order[1], j] < .72
                    and costs[order[1], j] - costs[order[0], j] < .085
                    and iou(guesses[order[0]], guesses[order[1]]) > .30):
                ambiguous.update(map(int, order[:2]))
                consumed.add(j)

        for i, j in sorted(np.ndindex(costs.shape), key=lambda pair: costs[pair]):
            if costs[i, j] >= .88:
                break
            if i not in matches and j not in consumed and i not in ambiguous:
                matches[i] = detections[j]
                consumed.add(j)
        return matches, ambiguous, consumed

    @staticmethod
    def attach_foreground(guesses, detections, matches, ambiguous, components):
        for box in components:
            if any(intersection(box, person.box) / max(1., area(box)) > .40
                   for person in detections):
                continue
            nearby = [i for i, guess in enumerate(guesses)
                      if intersection(guess, box) / max(1., min(area(guess), area(box))) > .30]
            if len(nearby) != 1:
                continue
            index = nearby[0]
            if index in matches or index in ambiguous:
                continue
            ratio = area(box) / max(1., area(guesses[index]))
            if .52 <= ratio <= 1.74 and pair_cost(guesses[index], box) < .72:
                # Blend the motion blob with the prediction to reduce merged limbs and shadows.
                stable = tuple(.58*a + .42*b for a, b in zip(guesses[index], box))
                matches[index] = Person(stable, .3, "foreground")

    def tracks(self):
        return self.finished + self.active
