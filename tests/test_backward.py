"""Tests for the measured, offline reverse approach check."""

from collections import defaultdict
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from footfall.backward import backward_shift, reverse_route
from footfall.staff_evidence import Staff
from footfall.tracking import Observation


def body(frame):
    left = 15+5*frame
    return (left, 12, left+40, 75)


class BackwardTests(unittest.TestCase):
    def setUp(self):
        data = np.zeros((100,120),dtype=np.uint8)
        self.samples = {frame:(data,data) for frame in range(12)}
        self.seed = Staff(6,Observation(11,body(11),"person",0),None,8)
        self.observed = defaultdict(list)
        self.observed[11] = [((6,0),self.seed.observation)]
        for frame in (2,4,6):
            self.observed[frame] = [((3,1),Observation(frame,body(frame),"person",1))]

    def route(self, other_claims=None):
        with patch("footfall.backward.backward_shift",return_value=np.array((-5.,0.))):
            return reverse_route(self.samples,self.observed,8,self.seed,25,(120,100),
                                 other_claims or {})

    def test_recovers_between_independently_measured_body_fragments(self):
        recovered = self.route()
        self.assertEqual([obs.frame for obs in recovered],list(range(7,1,-1)))
        self.assertEqual([obs.frame for obs in recovered if obs.source == "person"],[6,4,2])

    def test_does_not_cross_missing_or_exposure_sample(self):
        del self.samples[7]
        self.assertEqual(self.route(),[])

    def test_does_not_resolve_a_tied_or_already_owned_body(self):
        rival = Staff(17,Observation(7,body(7),"person",0),None,0)
        self.assertEqual(self.route({7:[rival]}),[])
        self.observed[6].append(((17,0),Observation(6,body(6),"person",0)))
        self.assertEqual(self.route(),[])

    def test_requires_repeatable_round_trip_motion(self):
        rng = np.random.default_rng(971)
        previous = np.zeros((100,120),dtype=np.uint8)
        previous[25:60,42:73] = rng.integers(30,225,(35,31),dtype=np.uint8)
        mask = np.uint8(previous > 0)*255
        transform = np.float32([[1,0,-6],[0,1,3]])
        current = cv2.warpAffine(previous,transform,(120,100))
        shift = backward_shift(previous,current,mask,(29,13,86,74),np.array((-6,3)))
        np.testing.assert_allclose(shift,(-6,3),atol=.15)
        self.assertIsNone(backward_shift(previous,previous,mask,(29,13,86,74),np.zeros(2)))


if __name__ == "__main__":
    unittest.main()
