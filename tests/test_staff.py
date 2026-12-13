import csv
import json
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from unittest.mock import patch

import cv2
import numpy as np

from footfall.association import bridge_short_gaps, join_fragments, reconcile_motion
from footfall.foreground import save_prototypes
from footfall.fusion import detach_merged_tails, merge_branches, stationary_bridges, stationary_preroll
from footfall.people import Person, transform_box
from footfall.staff import ExposureGuard, ScanConfig, check_assets, intervals, main, run
from footfall.staff_evidence import EvidenceConfig, MarkerHit, MarkerSearch, Staff, classify
from footfall.tracking import BodyTracker, Observation, Track
from footfall.video import decoded_frames, open_video


def track_with_hits(epoch_at=None, stationary=False):
    track = Track(1, (0,20,40,80), np.zeros(2), 0)
    for frame in range(28):
        shift = 0 if stationary else frame*2
        obs = Observation(frame, (shift,20,shift+40,80), "person", int(
            epoch_at is not None and frame >= epoch_at))
        if frame in (10,12,14):
            obs.candidates.append(MarkerHit(shift+20, 48, .91, .7))
        track.observations.append(obs)
    return track


class StaffPipelineTests(unittest.TestCase):
    def test_flip_undoes_source_rotation(self):
        self.assertEqual(transform_box((20,30,80,90), 2, 300, 200), (220,110,280,170))
        self.assertEqual(transform_box((20,30,80,90), 1, 300, 200), (210,20,270,80))
        self.assertEqual(transform_box((20,30,80,90), 3, 300, 200), (30,120,90,180))

    def test_confirmation_and_retrospective_presence(self):
        cfg = EvidenceConfig()
        track = track_with_hits()
        offline = classify([track], 25, cfg)
        causal = classify([track], 25, cfg, "causal")
        self.assertIn(0, offline)
        self.assertNotIn(13, causal)
        self.assertIsNotNone(causal[14][0].marker)
        self.assertIsNone(offline[16][0].marker)
        self.assertFalse(classify([track_with_hits(epoch_at=13)], 25, cfg))
        self.assertFalse(classify([track_with_hits(stationary=True)], 25, cfg))

    def test_two_staff_do_not_share_confirmation(self):
        one = track_with_hits()
        other = track_with_hits(epoch_at=13)
        other.id = 2
        self.assertEqual([staff.track_id for staff in classify([one,other],25,EvidenceConfig())[14]],
                         [1])
        other = track_with_hits()
        other.id = 3
        self.assertEqual(len(classify([one,other],25,EvidenceConfig())[14]),2)

    def test_near_tie_leaves_association_unresolved(self):
        guesses = [(0.,20.,60.,100.),(10.,20.,70.,100.)]
        detections = [Person((5.,20.,65.,100.), .9)]
        pairs, ambiguous, consumed = BodyTracker.assign(guesses,detections)
        self.assertEqual(pairs,{})
        self.assertEqual(ambiguous,{0,1})
        self.assertEqual(consumed,{0})

    def test_branch_fusion_keeps_unrelated_people_distinct(self):
        first = Observation(3, (20,20,72,115), "person", 0)
        overlapping = Observation(3, (22,22,69,114), "foreground", 0)
        other = Observation(3, (140,30,174,121), "foreground", 0)
        marker = MarkerHit(46,58,.96,.74)
        fused = merge_branches({3:[Staff(1, first, None)]},
                               {3:[Staff(5, overlapping, marker), Staff(6, other, None)]},
                               [],25,EvidenceConfig(),offline=False)[3]
        self.assertEqual([staff.track_id for staff in fused], [1,6])
        self.assertEqual(fused[0].observation.source, "person")
        self.assertEqual(fused[0].marker, marker)

    def test_shared_correlations_preserve_body_peaks_at_edges(self):
        rng = np.random.default_rng(928)
        image = rng.integers(0,256,(100,120),dtype=np.uint8)
        marker = rng.integers(0,256,(13,17),dtype=np.uint8)
        image[1:14,3:20] = marker
        image[42:55,70:87] = marker
        boxes = [(0,0,65,85),(1,2,63,90),(61,15,120,93)]
        search = MarkerSearch([marker])
        shared = search.search_many(image,boxes)
        isolated = [search.search_many(image,[box])[0] for box in boxes]
        self.assertLess(len(search.crops(boxes,120,100)),len(boxes))
        for actual, expected in zip(shared,isolated):
            self.assertTrue(actual)
            self.assertEqual([(hit.x,hit.y) for hit in actual],[(hit.x,hit.y) for hit in expected])
            np.testing.assert_allclose([hit.correlation for hit in actual],
                                       [hit.correlation for hit in expected],atol=1e-5)

    def test_disagreeing_merged_tail_needs_fresh_evidence(self):
        true_box = (25,25,90,160)
        merged_box = (105,20,250,240)

        def row(track, frame, box, source, hit=None):
            return Staff(track,Observation(frame,box,source,0),hit,1)

        primary = {1:[row(3,1,true_box,"person")]}
        foreground = {
            0:[row(12,0,true_box,"foreground")],
            1:[row(12,1,merged_box,"foreground")],
            2:[row(12,2,merged_box,"flow")],
            3:[row(12,3,merged_box,"foreground",MarkerHit(161,140,.96,.71))],
        }
        result = detach_merged_tails(primary,foreground,{(12,0):(3,0)},25)
        self.assertEqual(set(result),{0,3})

    def test_previously_linked_fragments_cannot_merge_distinct_strong_marks(self):
        box = (10,10,80,100)
        first, second = {}, {}
        for frame in range(14):
            a = MarkerHit(36,53,.96,.73)
            b = a if frame < 12 else MarkerHit(57,61,.95,.69)
            first[frame] = [Staff(1,Observation(frame,box,"person",0),a,0)]
            second[frame] = [Staff(2,Observation(frame,box,"foreground",0),b,0)]
        merged = merge_branches(first,second,[],25,EvidenceConfig())
        self.assertEqual(len(merged[11]),1)
        self.assertEqual(len(merged[12]),2)

    def test_stationary_bridge_requires_unique_continuous_body_path(self):
        box = (30,30,80,105)
        observations = [Observation(i,box,"person",0) for i in range(28)]
        events = {i:[Staff(1,observations[i],None)] for i in (*range(5),*range(23,28))}
        track = Track(1,box,np.zeros(2),27,observations)
        another = Track(2,box,np.zeros(2),27,observations)
        stationary_bridges(events,[track,another],25,EvidenceConfig())
        self.assertNotIn(10,events)
        stationary_bridges(events,[track],25,EvidenceConfig())
        self.assertIn(10,events)
        self.assertIsNone(events[10][0].marker)

    def test_stationary_preroll_never_crosses_identity_epoch(self):
        box = (35,40,98,135)
        observations = [Observation(i,box,"person",int(i >= 9)) for i in range(32)]
        person = {i:[Staff(1,observations[i],None)] for i in range(26,32)}
        inferred = dict(person)
        track = Track(1,box,np.zeros(2),31,observations)
        stationary_preroll(inferred,person,[track],25,EvidenceConfig())
        self.assertIn(9,inferred)
        self.assertNotIn(8,inferred)
        self.assertIsNone(inferred[9][0].marker)

    def test_track_expires_after_missing_observations(self):
        tracker = BodyTracker(25, use_flow=False)
        gray = np.zeros((150,150), np.uint8)
        tracker.update(0, gray, [Person((40,30,100,128), .9)], [])
        for index in range(1, 15):
            self.assertFalse(tracker.update(index, gray, [], []))
        continued = tracker.update(15, gray, [Person((40,30,100,128), .9)], [])
        self.assertEqual(len(continued),1)
        self.assertEqual([track.id for track in tracker.tracks()],[1,2])

    def test_cross_body_motion_evidence_requires_new_marker_chain(self):
        first_box = (30,10,90,100)
        other_box = (125,20,185,115)
        motion_box = (30,10,185,140)
        primary, motion = {}, {}
        bodies = [Track(2,other_box,np.zeros(2),6,[
            Observation(f,other_box,"person",0) for f in (4,6)
        ])]
        hits = {
            4:MarkerHit(150,55,.87,.40),
            6:MarkerHit(151,55,.87,.40),
            8:MarkerHit(55,59,.93,.65),
            10:MarkerHit(55,73,.93,.65),
            12:MarkerHit(55,87,.87,.40),
        }
        observations = [Observation(f,motion_box,"foreground",0,[hit])
                        for f,hit in hits.items()]
        component = Track(3,motion_box,np.zeros(2),12,observations)
        for f, y in ((4,33),(6,45)):
            primary[f] = [Staff(1,Observation(f,first_box,"person",0),
                                MarkerHit(55,y,.95,.73),0)]
        for observation in observations:
            motion[observation.frame] = [Staff(3,observation,observation.candidates[0],0)]
        corrected, transfers = reconcile_motion(primary,motion,bodies,[component],25,EvidenceConfig())
        self.assertEqual(set(corrected),{8,10,12})
        self.assertEqual([(claim.motion_id,claim.prior_id) for claim in transfers],[(3,1)])

        # Candidate observations from a subsequent ambiguous epoch cannot complete the chain.
        observations[-1].epoch = 1
        same, rejected = reconcile_motion(primary,motion,bodies,[component],25,EvidenceConfig())
        self.assertEqual(same,motion)
        self.assertFalse(rejected)
        observations[-1].epoch = 0

        # Preserve a second wearer that has independent person-track confirmation.
        primary[6].append(Staff(2,bodies[0].observations[1],None,2))
        corrected, transfers = reconcile_motion(primary,motion,bodies,[component],25,EvidenceConfig())
        self.assertEqual(corrected,motion)
        self.assertFalse(transfers)

    def test_gap_uses_consistent_opposing_tracks_and_respects_exposure(self):
        def staff(track,frame):
            x = 20+7*frame
            return Staff(track,Observation(frame,(x,20,x+50,100),"person",0),None,6)

        detections = {f:[staff(1 if f <= 5 else 2,f)] for f in (1,3,5,8,10,12)}
        exposed = [f==6 for f in range(14)]
        self.assertFalse(bridge_short_gaps(detections,[],[],{},25,EvidenceConfig(),exposed))
        self.assertNotIn(6,detections)
        joins = bridge_short_gaps(detections,[],[],{},25,EvidenceConfig(),[False]*14)
        self.assertEqual(joins,[(1,2)])
        self.assertEqual(detections[6][0].observation.box,staff(1,6).observation.box)
        self.assertEqual(detections[6][0].observation.source,"interpolated")
        self.assertIsNone(detections[6][0].marker)
        join_fragments(detections,joins)
        self.assertEqual(detections[10][0].track_id,1)

    def test_fragment_links_cannot_merge_coexisting_staff(self):
        box = (30,30,80,105)
        result = {0:[Staff(1,Observation(0,box,"person",0),None)],
                  1:[Staff(2,Observation(1,box,"person",0),None)],
                  2:[Staff(1,Observation(2,box,"person",0),None),
                     Staff(3,Observation(2,box,"person",0),None)]}
        join_fragments(result,[(2,3),(1,2)])
        self.assertEqual([row.track_id for row in result[2]],[1,3])

    def test_exposure_guard_and_inclusive_spans(self):
        guard = ExposureGuard()
        gray = np.full((100,100), 122, np.uint8)
        self.assertFalse(guard.update(gray))
        self.assertTrue(guard.update(gray//10))
        self.assertFalse(guard.update(gray))
        self.assertEqual(list(intervals([False,True,True,False,True])),[(1,2),(4,4)])

    def test_empty_scene_produces_complete_working_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "empty.avi"
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),20,(96,72))
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.full((72,96,3), 80, np.uint8))
            writer.release()
            model = root / "prototype.npz"
            save_prototypes(model,[np.arange(81,dtype=np.uint8).reshape(9,9)])
            output = root / "run"
            result = run(video, output, model, None, ScanConfig(foreground_only=True),
                         EvidenceConfig(), "offline", True)
            self.assertEqual(result["staff_present_frames"],0)
            with (output/"frames.csv").open(newline="") as file:
                frames = list(csv.DictReader(file))
            self.assertEqual(len(frames),12)
            self.assertTrue(all(r["staff_count"] == "0" for r in frames))
            with open_video(output/"annotated.mp4") as capture:
                self.assertEqual(sum(1 for _ in decoded_frames(capture)),12)
            self.assertEqual(json.loads((output/"summary.json").read_text())["frame_count"],12)
            with self.assertRaisesRegex(ValueError,"already exists"):
                run(video,output,model,None,ScanConfig(foreground_only=True),
                    EvidenceConfig(),"offline",True)
            with self.assertRaisesRegex(ValueError,"does not exist"):
                run(root/"missing.mp4",root/"missing-out",model,None,
                    ScanConfig(foreground_only=True),EvidenceConfig(),"offline",False)
            self.assertFalse((root/"missing-out").exists())

    def test_cli_progress_stays_on_stderr_and_can_be_disabled(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "empty.avi"
            writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"MJPG"),20,(96,72))
            self.assertTrue(writer.isOpened())
            writer.write(np.full((72,96,3),80,np.uint8))
            writer.release()
            model = root / "prototype.npz"
            save_prototypes(model,[np.arange(81,dtype=np.uint8).reshape(9,9)])
            for quiet in (False,True):
                args = ["footfall.staff",str(video),"--out",str(root/f"run-{quiet}"),
                        "--foreground-only","--marker-model",str(model)]
                if quiet:
                    args.append("--quiet")
                stdout,stderr = StringIO(),StringIO()
                with (patch("sys.argv",args),redirect_stdout(stdout),redirect_stderr(stderr)):
                    main()
                self.assertEqual(json.loads(stdout.getvalue())["frame_count"],1)
                if quiet:
                    self.assertEqual(stderr.getvalue(),"")
                else:
                    for stage in ("Loading marker", "Video 96", "Processed 1/1 frames",
                                  "Classifying staff tracks", "Rendered 1/1 frames", "FPS"):
                        self.assertIn(stage,stderr.getvalue())

    def test_missing_asset_fails_before_opening_a_video(self):
        with TemporaryDirectory() as directory:
            model = Path(directory)/"missing.npz"
            with self.assertRaisesRegex(ValueError,"Missing marker model"):
                check_assets(model)

    def test_invalid_marker_archive_is_reported(self):
        with TemporaryDirectory() as directory:
            model = Path(directory)/"invalid.npz"
            save_prototypes(model,[np.empty((0,13),dtype=np.uint8)])
            with self.assertRaisesRegex(ValueError,"Unreadable marker prototypes"):
                check_assets(model)

    def test_interrupted_decode_does_not_publish_partial_outputs(self):
        class Interrupted:
            count = 0

            def get(self, key):
                if key == cv2.CAP_PROP_FPS:
                    return 20
                if key == cv2.CAP_PROP_FRAME_COUNT:
                    return 9
                return self.count*50

            def read(self):
                if self.count == 4:
                    return False,None
                self.count += 1
                return True,np.zeros((72,96,3),np.uint8)

        @contextmanager
        def short_video(_):
            yield Interrupted()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            model = root/"marker.npz"
            save_prototypes(model,[np.arange(81,dtype=np.uint8).reshape(9,9)])
            out = root/"interrupted"
            with patch("footfall.staff.open_video",short_video):
                with self.assertRaisesRegex(ValueError,"Decode stopped after 4 frames"):
                    run(root/"short.mp4",out,model,None,ScanConfig(foreground_only=True),
                        EvidenceConfig(),"offline",True)
            self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
