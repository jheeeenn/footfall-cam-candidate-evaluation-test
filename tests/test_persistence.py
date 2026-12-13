import unittest

import numpy as np

from footfall.persistence import Predictions, continue_detectors
from footfall.staff_evidence import EvidenceConfig, MarkerHit, Staff
from footfall.tracking import Observation, Track


def observed(track_id, frames, box, second_epoch_at=None):
    rows = [Observation(frame,box,"person",
                        int(second_epoch_at is not None and frame >= second_epoch_at))
            for frame in frames]
    return Track(track_id,box,np.zeros(2),frames[-1],rows)


class PersistenceTests(unittest.TestCase):
    def test_repeated_detector_support_fills_interior_and_tail_without_new_markers(self):
        box = (40,25,90,115)
        track = observed(1,list(range(0,200,2)),box)
        direct = MarkerHit(66,60,.95,.65)
        rows = {body.frame:[Staff(71,body,direct if body.frame in (0,150) else None)]
                for body in track.observations if body.frame in (0,2,150,152)}
        rows[1] = [Staff(71,Observation(1,box,"interpolated",0),None)]
        result = Predictions(rows)
        continue_detectors(result,[track],25,[False]*200,EvidenceConfig())
        self.assertEqual(set(result),set(range(199)))
        self.assertEqual(result[3][0].observation.source,"interpolated")
        self.assertIsNone(result[198][0].marker)
        self.assertEqual(result[198][0].track_id,71)

    def test_exposure_can_keep_identity_without_coordinates_on_hidden_frames(self):
        box = (40,25,90,115)
        track = observed(1,[0,2,6,8,10],box)
        rows = {0:[Staff(7,track.observations[0],MarkerHit(66,60,.95,.65))],
                2:[Staff(7,track.observations[1],None)]}
        result = Predictions(rows,unresolved={3,4,5})
        quality = [frame in result.unresolved for frame in range(12)]
        continue_detectors(result,[track],25,quality,EvidenceConfig())
        self.assertFalse(any(frame in result for frame in (3,4,5)))
        self.assertEqual(result[6][0].track_id,7)
        self.assertEqual(result[10][0].observation.source,"person")

    def test_epoch_change_or_competing_body_blocks_identity_transfer(self):
        box = (40,25,90,115)
        for new_epoch in (True,False):
            with self.subTest(new_epoch=new_epoch):
                track = observed(1,list(range(0,20,2)),box,second_epoch_at=4 if new_epoch else None)
                others = [] if new_epoch else [observed(2,[4,6,8],(45,28,95,118))]
                result = Predictions({
                    0:[Staff(7,track.observations[0],MarkerHit(66,60,.95,.65))],
                    2:[Staff(7,track.observations[1],None)],
                })
                continue_detectors(result,[track,*others],25,[False]*20,EvidenceConfig())
                self.assertEqual(set(result),{0,2})
                self.assertIn(4,result.unresolved)

    def test_known_ambiguous_epoch_reports_uncertainty_without_location(self):
        box = (40,25,90,115)
        track = observed(1,[0,2,18,20],box,second_epoch_at=18)
        result = Predictions({
            0:[Staff(7,track.observations[0],MarkerHit(66,60,.95,.65))],
            2:[Staff(7,track.observations[1],None)],
        })
        continue_detectors(result,[track],25,[False]*22,EvidenceConfig())
        self.assertEqual(set(result),{0,2})
        self.assertEqual(result.unresolved,set(range(3,19)))
