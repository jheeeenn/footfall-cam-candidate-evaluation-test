"""Regression coverage for overlay status and bound-aware text placement."""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from footfall.staff_evidence import MarkerHit, Staff
from footfall.tracking import Observation
from footfall.visualization import overlay, text_size


class VisualizationTests(unittest.TestCase):
    def assert_text_inside(self, calls, width, height):
        for call in calls:
            _, text, (x, y), _, scale, _, thickness, _ = call.args
            text_width, text_height, baseline = text_size(text, scale, thickness)
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y - text_height, 0)
            self.assertLessEqual(x + text_width, width)
            self.assertLessEqual(y + baseline, height)

    def test_clock_and_two_labeled_staff_boxes_at_image_edges(self):
        width, height = 359, 251
        image = np.full((height, width, 3), 244, dtype=np.uint8)
        direct = Staff(8, Observation(35, (0, 1, 51, 67), "person", 0),
                       MarkerHit(12, 24, .94, .71))
        inferred = Staff(39, Observation(35, (314, 200, 359, 251), "person", 0), None)
        with patch("footfall.visualization.cv2.putText", wraps=cv2.putText) as put_text:
            overlay(image, [direct, inferred], False, 35, 1.401, unresolved=True)
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn("Frame 35   |   1.401 s", labels)
        self.assertTrue(any("Staff present - direct marker" in label for label in labels))
        self.assertTrue(any("Confirmed tracks 2" in label for label in labels))
        self.assertIn("Additional staff identity unresolved", labels)
        self.assertIn("ID 8   Direct marker", labels)
        self.assertIn("X 25.5   Y 34.0", labels)
        self.assertIn("ID 39   Inferred identity", labels)
        self.assertIn("X 336.5   Y 225.5", labels)
        self.assert_text_inside(put_text.call_args_list, width, height)

    def test_stacked_status_fits_a_narrow_frame(self):
        width, height = 128, 720
        image = np.zeros((height, width, 3), dtype=np.uint8)
        row = Staff(513, Observation(128576, (105, 580, 128, 720), "person", 0), None)
        with patch("footfall.visualization.cv2.putText", wraps=cv2.putText) as put_text:
            overlay(image, [row], True, 128576, 5143.050, unresolved=True)
        self.assert_text_inside(put_text.call_args_list, width, height)

    def test_unresolved_frame_has_no_person_location(self):
        image = np.zeros((72, 96, 3), dtype=np.uint8)
        for weak in (False, True):
            with (patch("footfall.visualization.cv2.putText", wraps=cv2.putText) as text,
                  patch("footfall.visualization.cv2.drawMarker") as center):
                overlay(image, [], weak, 4, .16, unresolved=True)
            self.assertFalse(center.called)
            labels = [call.args[1] for call in text.call_args_list]
            self.assertIn("Staff presence unresolved", labels)
            self.assertIn("Confirmed tracks 0", labels)
            self.assertEqual("Exposure interruption" in labels, weak)

    def test_absent_and_inferred_status_are_distinct(self):
        image = np.zeros((120, 160, 3), dtype=np.uint8)
        row = Staff(12, Observation(5, (4, 4, 38, 60), "person", 0), None)
        for staff, expected in (([], "Staff absent"), ([row], "Staff present - inferred identity")):
            with patch("footfall.visualization.cv2.putText", wraps=cv2.putText) as text:
                overlay(image, staff, False, 5, .2)
            labels = [call.args[1] for call in text.call_args_list]
            self.assertTrue(any(expected in label for label in labels))
