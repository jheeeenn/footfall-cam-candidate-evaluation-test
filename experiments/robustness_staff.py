"""Controlled graphic scenes with generated geometry and injected body proposals."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from footfall.foreground import prototype_templates
from footfall.people import Person, area, center, clip_box, iou
from footfall.staff import ScanConfig, identify, scan_video, write_results
from footfall.staff_evidence import EvidenceConfig
from footfall.tracking import diagonal


@dataclass(frozen=True)
class Actor:
    id: str
    staff: bool
    x: float
    y: float
    size: float = 1.
    angle: int = 0
    marker_size: float = 1.
    marker_hidden: bool = False
    blurred: bool = False

    def box(self):
        return (self.x-23*self.size,self.y-38*self.size,
                self.x+23*self.size,self.y+40*self.size)


def marker_card():
    """Artificial marker with known geometry and no footage-derived pixels."""
    patch = np.full((13,19),130,np.uint8)
    patch[2:11,2:17] = 24
    for x in (4,8,12):
        patch[4:10,x:x+2] = 232
    patch[9:11,4:14] = 232
    return patch


SCENES = {
    "crossing": (384,260,20,8),
    "dwell": (640,360,15,8),
    "scale_blur": (320,224,30,5),
    "occupied_negative": (512,320,25,5),
}


def actors(scene, t):
    if scene == "crossing":
        return [Actor("A",True,-18+52*t,101,angle=-20),
                Actor("B",True,400-52*t,134,angle=160),
                Actor("visitor",False,280,205-8*t,.84)]
    if scene == "dwell":
        x = min(175,-25+205*t/2.1) if t < 5.3 else 175+196*(t-5.3)
        return [Actor("A",True,x,172,1.25,marker_hidden=2.65<t<4.6,blurred=5.8<t<6.2),
                Actor("visitor",False,177,320-39*t)]
    if scene == "scale_blur":
        return [Actor("A",True,-16+69*t,85,.79,31,.79,blurred=1.25<t<1.95),
                Actor("B",True,223,156,1.15,180,1.15,marker_hidden=2.4<t<3.65)]
    return [Actor("visitor1",False,65+61*t,109),
            Actor("visitor2",False,355,150+13*t),
            Actor("visitor3",False,235,244-7*t,.89)]


def draw(image, actor, patch):
    x, y = round(actor.x), round(actor.y)
    s = actor.size
    shade = 130 if actor.staff else (154 if actor.id.endswith("1") else 168)
    cv2.ellipse(image,(x,y), (round(23*s),round(29*s)), 0,0,360,(shade,shade,shade),-1)
    cv2.circle(image,(x,round(y-27*s)),round(11*s),(60,60,60),-1)
    for side in (-1,1):
        cv2.line(image,(x+round(side*9*s),y+round(16*s)),
                 (x+round(side*12*s),y+round(38*s)),(82,82,82),round(8*s))
    if actor.marker_hidden:
        return
    if not actor.staff:
        patch = patch.copy()
        patch[4:9,12:14] = 24  # Two prongs make a deliberate distractor.
    height, width = patch.shape
    transform = cv2.getRotationMatrix2D((width//2,height//2), actor.angle, actor.marker_size)
    tag = cv2.warpAffine(patch,transform,(width,height),borderValue=shade)
    if actor.blurred:
        tag = cv2.GaussianBlur(tag,(5,3),1.1)
    left, top = x-width//2,y-height//2
    h, w = image.shape[:2]
    x0,y0,x1,y1 = max(0,left),max(0,top),min(w,left+width),min(h,top+height)
    if x1>x0 and y1>y0:
        image[y0:y1,x0:x1] = tag[y0-top:y1-top,x0-left:x1-left,None]


def sequence(directory, name):
    width,height,fps,seconds = SCENES[name]
    video = directory / f"{name}.avi"
    writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),fps,(width,height))
    if not writer.isOpened():
        raise OSError(f"Could not create local synthetic clip: {video}")
    truth, proposals = {}, {}
    patch = marker_card()
    try:
        for frame in range(fps*seconds):
            t = frame/fps
            image = np.full((height,width,3),185,np.uint8)
            for x in range(0,width,36):
                cv2.line(image,(x,0),(x,height-1),(179,179,179),1)
            visible = []
            for actor in actors(name,t):
                box = clip_box(actor.box(),width,height)
                if area(box) <= 0:
                    continue
                visible.append((actor,box))
                draw(image,actor,patch)
            if name == "dwell" and 3.3 <= t < 3.52:
                image = (image*.12).astype(np.uint8)
            writer.write(image)
            truth[frame] = visible
            people = [Person(box,.99) for _,box in visible if area(box) >= 280]
            if name == "crossing" and 3.87 <= t <= 4.12 and len(people) >= 2:
                a,b = people[:2]
                people = [Person((min(a.box[0],b.box[0]),min(a.box[1],b.box[1]),
                                  max(a.box[2],b.box[2]),max(a.box[3],b.box[3])),.9),
                          *people[2:]]
            proposals[frame] = people
    finally:
        writer.release()
    return video,truth,proposals


def score(truth, prediction, fps):
    count = Counter(total_frames=len(truth))
    last = {}
    for frame, actors_now in truth.items():
        predicted = prediction.get(frame, ())
        staff = sum(actor.staff for actor,_ in actors_now)
        count["expected_person_frames"] += staff
        count["staff_present_frames"] += bool(staff)
        count["presence_tp" if predicted else "presence_fn"] += bool(staff)
        count["negative_fp"] += bool(predicted) and not staff
        count["multi_expected"] += staff > 1
        count["multi_returned"] += len(predicted) > 1
        free = list(actors_now)
        for claim in predicted:
            box = claim.observation.box
            closest = max(range(len(free)),key=lambda i:iou(box,free[i][1]),default=None)
            if closest is None or iou(box, free[closest][1]) < .24:
                count["unmatched_person_rows"] += 1
                continue
            actor, reference = free.pop(closest)
            if np.linalg.norm(center(box)-center(reference)) > .44*diagonal(reference):
                count["unmatched_person_rows"] += 1
                continue
            if not actor.staff:
                count["ordinary_person_claims"] += 1
                continue
            count["matched_staff_rows"] += 1
            prior = last.get(actor.id)
            if prior and frame-prior[0] <= round(.6*fps) and claim.track_id != prior[1]:
                count["nearby_id_changes"] += 1
            last[actor.id] = (frame,claim.track_id)
    count["missed_staff_rows"] = count["expected_person_frames"]-count["matched_staff_rows"]
    return dict(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(4)
    patch = marker_card()
    templates = prototype_templates([patch,np.rot90(patch,2).copy()])
    report = {}
    for name in SCENES:
        video, truth, proposals = sequence(args.out,name)
        scan = scan_video(video,templates,ScanConfig(),proposals=proposals.__getitem__)
        prediction = identify(scan,EvidenceConfig())
        report[name] = score(truth,prediction,scan.fps)
        report[name]["exposure_guard_frames"] = sum(scan.quality)
        target = args.out / name
        target.mkdir()
        write_results(video,target,scan,prediction,render=True)
    result = json.dumps(report,indent=2)+"\n"
    (args.out / "metrics.json").write_text(result)
    print(result,end="")


if __name__ == "__main__":
    main()
