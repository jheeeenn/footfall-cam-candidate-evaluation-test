"""Verify a stationary, previously observed body through a short exposure interruption."""

from itertools import product
import math

import cv2
import numpy as np

from .people import center, clip_box, iou
from .association import person_observations
from .persistence import add_inferred
from .tracking import Observation, diagonal, move_box
from .video import decoded_frames, open_video


def stationary_window(trajectory, scan):
    last = trajectory[-1].frame
    quality = scan.quality
    if last+1 >= len(quality) or not quality[last+1]:
        return None
    resume = next((f for f in range(last+2, min(len(quality), last+2+round(.24*scan.fps)))
                   if not quality[f]), None)
    if resume is None:
        return None
    history = max(6, round(.52*scan.fps))
    recent = trajectory[-history:]
    if len(recent) < history or recent[-1].frame-recent[0].frame != history-1:
        return None
    box = tuple(round(value) for value in np.median([row.box for row in recent], axis=0))
    if any(np.linalg.norm(center(row.box)-center(box)) > .23*diagonal(box) for row in recent):
        return None
    arrival = next((row.frame for row in trajectory if iou(row.box, box) >= .22), None)
    if arrival is None:
        return None
    step = max(1,round(.12*scan.fps))
    background = [f for f in range(max(0,arrival-round(2.4*scan.fps)),
                                  arrival-round(.5*scan.fps),step) if not quality[f]]
    refs = [row.frame for row in recent[::step]][-5:]
    if len(background) < 5 or len(refs) < 3:
        return None
    return box, resume, background, refs


def appearance_patches(box, frames, background, refs, radius):
    """Choose separate, textured patches which differ from the pre-arrival scene."""
    x0,y0,x1,y1 = box
    width,height = x1-x0,y1-y0
    side = max(12, round(.22*min(width,height)))
    step = max(4, side//3)
    xs = range(round(x0+.19*width), round(x1-.15*width)-side+1, step)
    ys = range(round(y0+.40*height), round(y1-.13*height)-side+1, step)
    base = np.median([frames[f] for f in background], axis=0)
    image_height,image_width = base.shape
    ranked = []
    for x,y in product(xs,ys):
        if not (radius <= x <= image_width-side-radius
                and radius <= y <= image_height-side-radius):
            continue
        rect = (x,y,x+side,y+side)
        values = [frames[f][y:y+side,x:x+side] for f in refs]
        if min(np.std(array) for array in values) < 6:
            continue
        changed = min(np.mean(np.abs(patch-base[y:y+side,x:x+side]) > 23) for patch in values)
        if changed < .58:
            continue
        views = [frames[f][y-radius:y+side+radius,x-radius:x+side+radius] for f in refs]
        nearby = [cv2.minMaxLoc(cv2.matchTemplate(view,patch,cv2.TM_CCOEFF_NORMED))[1]
                  for view,patch in zip(views[1:],values)]
        if min(nearby) < .84:
            continue
        negative = max(cv2.minMaxLoc(cv2.matchTemplate(
            frames[f][y-radius:y+side+radius,x-radius:x+side+radius],
            values[-1], cv2.TM_CCOEFF_NORMED))[1] for f in background)
        ranked.append((min(nearby)-negative+.22*changed,rect,values))
    selected = []
    for _,rect,values in sorted(ranked,key=lambda row:row[0],reverse=True):
        if all(iou(rect,previous) <= .21 for previous,_ in selected):
            selected.append((rect,values))
        if len(selected) == 4:
            break
    return selected if len(selected) >= 3 else []


def matched_offset(gray, patches, radius):
    """Find one common small translation across immutable body patches."""
    views = [gray[y0-radius:y1+radius,x0-radius:x1+radius] for (x0,y0,x1,y1),_ in patches]
    for templates in zip(*(values for _,values in patches)):
        signatures = [cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED)
                      for view,template in zip(views,templates)]
        votes = np.sum(np.asarray(signatures) >= .80, axis=0)
        scores = np.where(votes >= len(signatures)-1,np.median(signatures,axis=0),-1)
        _,nearest,_,(x,y) = cv2.minMaxLoc(scores)
        if nearest < .88:
            continue
        # A separated, similarly strong patch arrangement is ambiguous.
        exclusion = max(4,radius//2)
        scores[max(0,y-exclusion):y+exclusion+1,max(0,x-exclusion):x+exclusion+1] = -1
        if scores.max() < max(.88, nearest-.04):
            yield np.array((x-radius,y-radius)),nearest


def continue_stationary(video, result, endpoints, scan):
    """Resume a supported stationary identity only while its same local image persists."""
    plans = []
    for identity,trajectory in endpoints:
        window = stationary_window(trajectory,scan)
        if window is not None:
            plans.append((identity,trajectory[-1].epoch,*window))
    if not plans:
        return
    detections = person_observations(scan.tracks)
    active = list(range(len(plans)))
    chips = [{} for _ in plans]
    banks = {}
    with open_video(video) as capture:
        for frame,image in decoded_frames(capture, getattr(scan, "orientation", None)):
            if not active or frame >= len(scan.quality):
                break
            for index in active.copy():
                identity,epoch,box,resume,bg_frames,refs = plans[index]
                bg = chips[index]
                radius = max(5,round(.11*min(box[2]-box[0],box[3]-box[1])))
                # Crop around the track; appearance patches never leave this local area.
                left,top = max(0,box[0]-radius),max(0,box[1]-radius)
                x0,y0 = box[0]-left,box[1]-top
                x1,y1 = box[2]-left,box[3]-top
                if frame not in bg_frames and frame not in refs and frame < resume:
                    continue
                if scan.quality[frame]:
                    if frame >= resume:
                        active.remove(index)
                    continue
                gray = cv2.cvtColor(image[top:box[3]+radius,left:box[2]+radius],cv2.COLOR_BGR2GRAY)
                if frame < resume:
                    bg[frame] = gray
                    continue
                if index not in banks:
                    patches = (appearance_patches((x0,y0,x1,y1),bg,bg_frames,refs,radius)
                               if all(f in bg for f in (*bg_frames,*refs)) else [])
                    banks[index] = patches, np.zeros(2)
                    bg.clear()
                patches, previous = banks[index]
                matches = list(matched_offset(gray,patches,radius)) if patches else []
                delta, _ = max(matches, key=lambda row:row[1], default=(None, None))
                if (delta is None or np.linalg.norm(delta-previous) > max(3,.06*diagonal(box))
                        or any(np.linalg.norm(other-delta) > radius for other,_ in matches)):
                    result.unresolved.add(frame)
                    active.remove(index)
                    continue
                localized = clip_box(move_box(box, delta),*scan.size)
                already_reported = result.get(frame,())
                if (any(iou(localized,body.box) >= .24
                        for _,body in detections.get(frame,()))
                        or any(row.track_id != identity and iou(localized,row.observation.box) >= .24
                               for row in already_reported)):
                    result.unresolved.add(frame)
                    active.remove(index)
                    continue
                add_inferred(result, identity, Observation(frame,localized,"appearance",epoch))
                banks[index] = patches, delta
