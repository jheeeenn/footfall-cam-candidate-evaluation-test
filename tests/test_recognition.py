import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from experiments.evaluate import Reference, metrics
from footfall.detect import detect
from footfall.foreground import ForegroundView, find_prototype, marker_patch
from footfall.marker import Candidate, LinearScorer, MarkerMatcher, MotionRegions


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)

    def test_template_recovers_native_coordinates(self):
        matcher = MarkerMatcher()
        template = next(item for item in matcher.templates
                        if item.width == 20 and item.angle == 225 and item.contrast == .08)
        frame = np.full((90, 140), 20, np.uint8)
        height, width = template.pixels.shape
        frame[26:26 + height, 68:68 + width] = np.uint8(template.pixels * 255)
        candidate, = matcher.candidates(frame, limit=1)
        self.assertEqual((candidate.x, candidate.y), (68 + width//2, 26 + height//2))
        self.assertGreater(candidate.score, .99)

    def test_motion_gate_rejects_uniform_exposure_gain(self):
        gate = MotionRegions()
        scene = np.full((120, 160), 75, np.uint8)
        scene[:60, :80] = 130
        for _ in range(3):
            self.assertEqual(gate.update(scene), [])
        self.assertEqual(gate.update(scene + 28), [])
        moving = scene.copy()
        moving[50:90, 65:100] = 220
        regions = gate.update(moving)
        self.assertTrue(any(x0 <= 80 < x1 and y0 <= 70 < y1 for x0, y0, x1, y1 in regions))

    def test_wrong_location_and_unknown_visibility_have_different_meanings(self):
        refs = {0: Reference(0, "a", "dark", "visible", "present", (10, 10, 12, 7)),
                1: Reference(1, "a", "dark", "unknown", "present", ()),
                2: Reference(2, "b", "", "absent", "absent", ())}
        far = Candidate(70, 60, .9, 12, 7, 0, .08)
        result = metrics(refs, {0: (far, .9), 1: (far, .9), 2: (None, -1)}, .8)
        self.assertEqual(result["visible_frame"]["tp"], 1)
        self.assertEqual(result["localized"]["fp"], 1)
        self.assertEqual(result["localized"]["fn"], 1)
        self.assertEqual(result["presence_as_proxy"]["tp"], 2)

    def test_linear_model_round_trip(self):
        features = np.array([[-1., 2.], [-2., 2.], [-2., 3.], [1., 2.]])
        model = LinearScorer.fit(features, [0, 0, 0, 1])
        scores = model.score(features)
        self.assertGreater(scores[-1], scores[:-1].max())
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            model.save(path)
            np.testing.assert_array_equal(LinearScorer.load(path).score(features), scores)

    def test_prototype_peak_requires_foreground_at_its_center(self):
        template = MarkerMatcher().templates[0].pixels
        patch = np.uint8(template * 255)
        height, width = patch.shape
        frame = np.full((90, 120), 20, np.uint8)
        frame[10:10+height, 10:10+width] = patch
        frame[50:50+height, 70:70+width] = patch
        correct = (70+width//2, 50+height//2)
        mask = np.zeros_like(frame)
        mask[correct[1], correct[0]] = 255
        foreground = ForegroundView(mask, [(0, 0, frame.shape[1], frame.shape[0])])
        result = find_prototype(frame, foreground, [patch])
        self.assertEqual((result.x, result.y), correct)
        self.assertGreater(result.score, .99)
        extracted = marker_patch(frame, (70+3, 50+3, width-6, height-6))
        np.testing.assert_array_equal(extracted, patch)

    def test_blank_video_and_missing_input(self):
        with TemporaryDirectory() as directory:
            video = Path(directory) / "blank.avi"
            output = Path(directory) / "marker.csv"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 80))
            self.assertTrue(writer.isOpened())
            for gray in range(55, 61):
                writer.write(np.full((80, 96, 3), gray, np.uint8))
            writer.release()
            self.assertEqual(detect(video, output, "motion-raw", .8), 6)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["frame_index"] for row in rows], list(map(str, range(6))))
            self.assertTrue(all(row["marker_detected"] == "0" for row in rows))
            with self.assertRaisesRegex(ValueError, "does not exist"):
                detect(video.with_suffix(".mp4"), output, "motion-raw", .8)
            self.assertTrue(output.exists())


if __name__ == "__main__":
    unittest.main()
