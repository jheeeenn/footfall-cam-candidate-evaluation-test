"""Check frame and reference mapping without private fixtures."""

import unittest

import numpy as np

from experiments.generalization_score import confusion, reference_at
from experiments.generalization_video import Case, SpatialMap


class MappingTest(unittest.TestCase):
    def test_quarter_turns_and_reflections_map_indexed_pixels_and_edge_boxes(self):
        image = np.arange(6 * 8, dtype=np.uint8).reshape(6, 8)
        examples = {
            "horizontal": ((5, 1), (4, 1, 7, 3)),
            "vertical": ((2, 4), (1, 3, 4, 5)),
            "rot180": ((5, 4), (4, 3, 7, 5)),
            "rot90": ((4, 2), (3, 1, 5, 4)),
            "rot270": ((1, 5), (1, 4, 3, 7)),
        }
        for turn, (pixel, box) in examples.items():
            with self.subTest(turn=turn):
                spatial = SpatialMap(Case(turn, "test", transform=turn), 8, 6)
                np.testing.assert_array_equal(spatial.point(2, 1, pixel_index=True), pixel)
                self.assertEqual(spatial.image(image)[pixel[1], pixel[0]], image[1, 2])
                np.testing.assert_array_equal(spatial.box((1, 1, 4, 3)), box)
                point = np.r_[spatial.point(2.5, 1.5), 1.]
                np.testing.assert_array_equal(spatial.inverse @ point, (2.5, 1.5, 1.))

    def test_scale_uses_actual_dimensions_and_pixel_center_convention(self):
        spatial = SpatialMap(Case("scale", "test", size_scale=.5), 12, 8)
        np.testing.assert_array_equal(spatial.box((0, 0, 12, 8)), (0, 0, 6, 4))
        np.testing.assert_array_equal(spatial.point(3, 3, pixel_index=True), (1.25, 1.25))

    def test_fps_clips_and_holds_compose(self):
        self.assertEqual(Case("slow", "test", start=1, stop=8, rate="1/3").mapping(8), [1, 4, 7])
        self.assertEqual(Case("fast", "test", start=2, stop=5, rate="2", hold=2).mapping(5),
                         [2, 2, 3, 3, 4, 4, 4, 4])

    def test_crop_retains_partial_body_and_places_second_panel(self):
        case = Case("two", "test", crop=(2, 0, 8, 6), second_offset=4)
        spatial = SpatialMap(case, 8, 6)
        references = ({5: "present", 6: "present"},
                      {5: np.array((0., 1., 6., 5.)), 6: np.array((0., 1., 3., 5.))},
                      {5: dict(visibility="visible", x=3, y=2, w=2, h=2)})
        status, box, visibility, tag = reference_at(case, spatial, 5, 1, references)
        self.assertEqual((status, visibility), ("present", "visible"))
        np.testing.assert_array_equal(box, (6, 1, 10, 5))
        np.testing.assert_array_equal(tag, (7, 2, 9, 4))
        self.assertEqual(reference_at(case, spatial, 6, 1, references)[:2], ("unknown", None))

    def test_unknown_reference_never_counts_as_negative(self):
        counts = confusion([True, False, True, False, True, False],
                           ["unknown", "unknown", "present", "present", "absent", "absent"])
        self.assertEqual(counts, dict(unknown_claimed=1, unknown_unclaimed=1, tp=1, fn=1, fp=1, tn=1))


if __name__ == "__main__":
    unittest.main()
