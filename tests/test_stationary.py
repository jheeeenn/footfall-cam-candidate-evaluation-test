"""Regression cases for stationary image support after a short exposure break."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from footfall.persistence import Predictions
from footfall.staff import Scan
from footfall.stationary import continue_stationary, matched_offset, stationary_window
from footfall.tracking import Observation, Track


class StationaryTests(unittest.TestCase):
    def fixture(self, directory, outcome):
        size = (220,160)
        box = (67,42,142,117)
        trajectory = [
            Observation(f,tuple(value+(min(0, f-60)*3 if i%2==0 else 0)
                                for i,value in enumerate(box)),"foreground",0)
            for f in range(46,90)
        ]
        quality = [90 <= f < 94 or outcome == "stable" and 107 <= f < 109 for f in range(115)]
        scan = Scan(25,size,[f/25 for f in range(len(quality))],quality,[],[],{})
        video = Path(directory)/"stationary.avi"
        writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),25,size)
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(416)
        wearer, stranger = rng.integers(20,122,(2,75,75),dtype=np.uint8)
        try:
            for frame, dark in enumerate(quality):
                image = np.full((*size[::-1],3),195,np.uint8)
                if dark:
                    image.fill(10)
                elif 46 <= frame < 90:
                    left,top,right,bottom = trajectory[frame-46].box
                    image[top:bottom,left:right] = wearer[...,None]
                elif frame >= 94 and outcome != "empty":
                    left,top,right,bottom = box
                    visible = wearer if outcome == "stable" else stranger
                    image[top:bottom,left:right] = visible[...,None]
                writer.write(image)
        finally:
            writer.release()
        return video, scan, trajectory

    def test_clear_after_short_break_renews_identity_and_stops_at_second_blackout(self):
        with TemporaryDirectory() as directory:
            video,scan,trajectory = self.fixture(directory,"stable")
            result = Predictions({},[f for f,dark in enumerate(scan.quality) if dark])
            continue_stationary(video,result,[(7,trajectory)],scan)
        self.assertEqual(set(result),set(range(94,107)))
        self.assertEqual([row.track_id for row in result[94]],[7])
        self.assertEqual(result[94][0].observation.source,"appearance")
        self.assertIsNone(result[94][0].marker)
        self.assertTrue({90,91,92,93,107,108} <= result.unresolved)

    def test_different_occupant_or_empty_seat_does_not_inherit_identity(self):
        for outcome in ("stranger","empty"):
            with self.subTest(outcome=outcome), TemporaryDirectory() as directory:
                video,scan,trajectory = self.fixture(directory,outcome)
                result = Predictions({})
                continue_stationary(video,result,[(7,trajectory)],scan)
                self.assertFalse(result)
                self.assertIn(94,result.unresolved)

    def test_independent_detector_body_supersedes_appearance_only_location(self):
        with TemporaryDirectory() as directory:
            video,scan,trajectory = self.fixture(directory,"stable")
            detected = Observation(98,trajectory[-1].box,"person",0)
            scan.tracks.append(Track(8,detected.box,np.zeros(2),98,observations=[detected]))
            result = Predictions({})
            continue_stationary(video,result,[(7,trajectory)],scan)
        self.assertEqual(set(result),set(range(94,98)))
        self.assertIn(98,result.unresolved)

    def test_stationary_window_rejects_long_occlusion(self):
        with TemporaryDirectory() as directory:
            _,scan,trajectory = self.fixture(directory,"stable")
            scan.quality[90:104] = [True]*14
            self.assertIsNone(stationary_window(trajectory,scan))

    def test_periodic_background_cannot_provide_a_unique_patch_match(self):
        tile = np.random.default_rng(622).integers(5,220,(7,7),dtype=np.uint8)
        gray = np.tile(tile,(14,14))
        boxes = [(12,16,30,34),(41,15,59,33),(32,41,50,59)]
        patches = [(box,[gray[y0:y1,x0:x1]]) for box in boxes
                   for x0,y0,x1,y1 in (box,)]
        self.assertEqual(list(matched_offset(gray,patches,9)),[])
