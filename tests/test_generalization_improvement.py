"""Regressions for orientation, sampling and wearer renewal."""

import unittest

import numpy as np

from experiments.persistence_staff import (
    MARKER_FRAMES, ambiguous_epoch, body, departure_and_replacement, injected_scan, measure,
    observation, track, two_wearers_flash, unsupported_shadow,
)
from footfall.marker_scale import small_templates
from footfall.orientation import VIEWS, scout_indices
from footfall.persistence import Predictions
from footfall.staff import identify, input_claims, sample_due
from footfall.staff_evidence import EvidenceConfig, MarkerHit, Staff
from footfall.tracking import Observation


class OrientationTests(unittest.TestCase):
    def test_eight_views_keep_box_edges_and_indexed_pixels_distinct(self):
        w, h = 13, 8
        frame = np.zeros((h, w), np.uint8)
        frame[3, 6] = 255
        box = (5., 2., 10., 5.)
        for name, view in VIEWS.items():
            with self.subTest(view=name):
                transformed = view.image(frame)
                self.assertEqual(transformed.shape[1::-1], view.size((w, h)))
                y, x = np.argwhere(transformed == 255)[0]
                self.assertEqual(view.to_input_pixel(x, y, (w, h)), (6, 3))
                placed = view.from_input_box(box, (w, h))
                self.assertEqual(view.to_input_box(placed, (w, h)), box)
                self.assertEqual(view.from_input_box((6, 3, 7, 4), (w, h)),
                                 (x, y, x + 1, y + 1))

    def test_export_converts_after_association_and_preserves_evidence(self):
        view = VIEWS["mirror270"]
        size = (17, 10)
        body = (4, 2, 8, 7)
        work = view.from_input_box(body, size)
        x0, y0, _, _ = view.from_input_box((5, 4, 6, 5), size)
        staff = Staff(23, Observation(4, work, "foreground", 2), MarkerHit(x0, y0, .91, .61))
        output = input_claims(Predictions({4: [staff]}, {5}), view, size)
        self.assertEqual(output.unresolved, {5})
        claim = output[4][0]
        self.assertEqual((claim.track_id, claim.observation.box), (23, body))
        self.assertEqual(claim.marker, MarkerHit(5, 4, .91, .61))

    def test_scanner_keeps_native_rate_phase_and_samples_slow_inputs_each_frame(self):
        self.assertEqual([i for i in range(12) if sample_due(i, 25., 2, True)], list(range(0, 12, 2)))
        self.assertTrue(all(sample_due(i, 25 / 3, 2, True) for i in range(60)))
        picked = [i for i in range(120) if sample_due(i, 60., 2, True)]
        self.assertEqual(len(picked), 25)
        self.assertTrue(all(4 <= b - a <= 5 for a, b in zip(picked, picked[1:])))
        self.assertEqual(len(set(scout_indices(17, 28))), 17)

    def test_small_templates_are_odd_and_keep_original_bank_immutable(self):
        patch = np.arange(15 * 21, dtype=np.uint16).reshape((15, 21)).astype(np.uint8)
        before = patch.copy()
        bank = small_templates([patch])
        self.assertEqual(len(bank), 3)
        self.assertTrue(all(5 <= min(im.shape) and max(im.shape) <= 21 for im in bank))
        self.assertTrue(all(all(d % 2 for d in im.shape) for im in bank))
        np.testing.assert_array_equal(patch, before)


class CorroboratedContinuityTests(unittest.TestCase):
    def test_motion_support_can_resume_repeated_detector_updates(self):
        truth = [(body("wearer", True, 60 + 2 * f),) for f in range(90)] + [()] * 12
        old = [observation(i, truth[i][0], i in MARKER_FRAMES) for i in range(43)]
        new = [observation(i, truth[i][0]) for i in range(54, 90)]
        moving = [observation(i, truth[i][0], source="foreground") for i in range(76)]
        scan = injected_scan(truth, [track(1, old), track(2, new)])
        scan.motion_tracks = [track(3, moving)]

        control = identify(scan, EvidenceConfig())
        supported = identify(scan, EvidenceConfig(), corroborated=True)
        self.assertFalse(control.get(70))
        self.assertEqual(supported[70][0].track_id, supported[20][0].track_id)
        self.assertEqual(supported[88][0].track_id, supported[20][0].track_id)
        self.assertFalse(any(supported.get(i) for i in range(90, 102)))

        # A co-moving alternative appears at the boundary of the confirmed path.
        rival = [observation(i, body("rival", False, 60 + 2 * i, 118), source="foreground")
                 for i in range(43, 76)]
        scan.motion_tracks.append(track(4, rival))
        ambiguous = identify(scan, EvidenceConfig(), corroborated=True)
        self.assertFalse(ambiguous.get(48))

    def test_no_additional_wrong_person_claims_on_fixed_controls(self):
        for scenario in (departure_and_replacement, unsupported_shadow, ambiguous_epoch,
                         two_wearers_flash):
            with self.subTest(scenario=scenario.__name__):
                scan, truth = scenario()
                baseline = identify(scan, EvidenceConfig())
                candidate = identify(scan, EvidenceConfig(), corroborated=True)
                a = measure(truth, baseline, baseline.unresolved)
                b = measure(truth, candidate, candidate.unresolved)
                for key in ("ordinary_person_claims", "presence_fp", "claims_on_occluded_frames",
                            "staff_id_changes"):
                    self.assertLessEqual(b.get(key, 0), a.get(key, 0))
                self.assertGreaterEqual(b["matched_wearer_rows"], a["matched_wearer_rows"])


if __name__ == "__main__":
    unittest.main()
