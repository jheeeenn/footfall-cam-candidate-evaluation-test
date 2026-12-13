"""Integration checks for local jobs, assets and published result rendering."""

from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import tomllib
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from local_demo import jobs
from local_demo.assets import ASSET_CHECKSUMS, Asset, install_stream, inspect_assets
from local_demo.media import Selection, VideoInfo, probe_video, stage_upload


PROJECT = Path(__file__).resolve().parents[1]
AVAILABLE_UI = find_spec("streamlit") is not None


class InputsAndAssetsTest(unittest.TestCase):
    def test_uploaded_leaf_name_and_metadata(self):
        with TemporaryDirectory() as scratch:
            source = Path(scratch) / "fixture.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(3):
                    writer.write(np.zeros((24, 32, 3), dtype=np.uint8))
            finally:
                writer.release()
            picked = stage_upload(BytesIO(source.read_bytes()), "C:\\Test\\Overhead 影片.avi")
            try:
                self.assertEqual(picked.name, "Overhead 影片.avi")
                self.assertEqual(picked.path.name, picked.name)
                self.assertEqual(picked.info, VideoInfo(32, 24, 10, 3))
                self.assertAlmostEqual(picked.info.duration, .3)
            finally:
                picked.temporary.cleanup()
            self.assertFalse(picked.path.exists())

    def test_invalid_video_raises_readable_error(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "broken.mp4"
            path.write_bytes(b"not an MP4")
            with self.assertRaisesRegex(ValueError, "[Vv]ideo|decoder"):
                probe_video(path)

    def test_missing_invalid_and_atomic_install(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            self.assertEqual([status.state for status in inspect_assets(root)], ["missing", "missing"])
            marker = root / "staff_marker_prototypes.npz"
            data = b"stand-in only for integrity checking"
            with patch.dict(ASSET_CHECKSUMS, marker=sha256(data).hexdigest()):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    install_stream("marker", BytesIO(b"damaged"), marker)
                self.assertFalse(marker.exists())
                install_stream("marker", BytesIO(data), marker)
                self.assertEqual(marker.read_bytes(), data)
            self.assertEqual(inspect_assets(root)[1].state, "invalid")


class JobLifecycleTest(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.manager = jobs.JobManager(self.root / "runs", self.root / "models")
        self.addCleanup(self.manager.close)
        self.selection = Selection(self.root / "Overhead 影片 sample.mp4", "Overhead 影片 sample.mp4",
                                   VideoInfo(32, 24, 10, 3))

    def test_progress_preserves_measured_stages_and_unknown_totals(self):
        status = jobs.progress_update(jobs.Status(), "Checking camera orientation on a sparse sample")
        self.assertEqual(status.stage, "Checking orientation")
        self.assertIsNone(status.total)
        status = jobs.progress_update(status, "Processed 31/94 frames · 6.5 FPS")
        self.assertEqual((status.stage, status.frames, status.total, status.fps),
                         ("Analyzing video", 31, 94, 6.5))
        status = jobs.progress_update(status, "Classifying staff tracks (offline)")
        self.assertEqual(status.stage, "Associating staff tracks")
        self.assertIsNone(status.frames)
        status = jobs.progress_update(status, "Rendered 31 frames · 86.4 FPS")
        self.assertEqual((status.stage, status.frames, status.total),
                         ("Rendering annotated video", 31, None))

    def test_engine_argv_preserves_paths_and_manual_correction(self):
        root = self.root / "Model files"
        target = self.root / "Output files"
        settings = jobs.Settings("baseline", "mirror90")
        command = jobs.engine_command(self.selection.path, target, settings, root)
        self.assertEqual(command[1:8], ["-m", "footfall.staff", str(self.selection.path),
                                        "--out", str(target), "--profile", "baseline"])
        self.assertEqual(command[-2:], ["--orientation", "mirror90"])
        self.assertIn(str(root / "staff_marker_prototypes.npz"), command)

    def test_duplicate_job_is_blocked_then_failure_can_recover(self):
        failing = [sys.executable, "-c", "import time; time.sleep(.3); raise SystemExit(4)"]
        with patch("local_demo.jobs.engine_command", return_value=failing):
            first = self.manager.start(self.selection, jobs.Settings())
            with self.assertRaisesRegex(RuntimeError, "occupies"):
                self.manager.start(self.selection, jobs.Settings())
            self.assertTrue(first.done.wait(5))
        self.assertEqual(first.snapshot().state, "failed")
        self.assertIn("status 4", first.snapshot().error)

        def succeeding(source, target, settings, models):
            code = (
                "from pathlib import Path\n"
                "import sys\n"
                "target = Path(sys.argv[1]); target.mkdir()\n"
                "for name in sys.argv[2:]: (target / name).write_bytes(b'original')\n"
            )
            return [sys.executable, "-c", code, str(target), *jobs.OUTPUTS]

        def viewing(source, target):
            code = "from pathlib import Path; import sys; Path(sys.argv[1]).write_bytes(b'viewing')"
            return [sys.executable, "-c", code, str(target)]

        with patch("local_demo.jobs.engine_command", side_effect=succeeding), (
            patch("local_demo.jobs.playback_command", side_effect=viewing)
        ):
            second = self.manager.start(self.selection, jobs.Settings(profile="baseline", orientation="rot90"))
            self.assertTrue(second.done.wait(5))
        self.assertEqual(second.snapshot().state, "complete")
        self.assertNotEqual(first.directory, second.directory)
        self.assertEqual((second.result / "annotated.mp4").read_bytes(), b"original")
        self.assertEqual((second.result / "viewing.mp4").read_bytes(), b"viewing")
        request = json.loads((second.directory / "request.json").read_text())
        self.assertEqual(request["filename"], self.selection.name)

    @unittest.skipUnless(os.name == "posix", "Checks POSIX process-group cancellation")
    def test_cancel_stops_process_and_child(self):
        heartbeat = self.root / "heartbeat"
        child = (
            "from pathlib import Path; import signal,time,sys\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "p=Path(sys.argv[1])\n"
            "while True:\n p.write_text(str(time.monotonic())); time.sleep(.03)\n"
        )
        parent = (
            "import subprocess,sys\n"
            "subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]).wait()\n"
        )
        command = [sys.executable, "-c", parent, child, str(heartbeat)]
        with patch("local_demo.jobs.engine_command", return_value=command):
            job = self.manager.start(self.selection, jobs.Settings())
            deadline = monotonic() + 4
            while not heartbeat.exists() and monotonic() < deadline:
                sleep(.02)
            self.assertTrue(heartbeat.exists())
            self.assertTrue(job.cancel())
            self.assertTrue(job.done.wait(5))
        self.assertEqual(job.snapshot().state, "cancelled")
        self.assertFalse(job.result.exists())
        before = heartbeat.stat().st_mtime_ns
        sleep(.15)
        self.assertEqual(heartbeat.stat().st_mtime_ns, before)

    def test_playback_failure_keeps_engine_outputs(self):
        def execution(job, command, stem, **kwargs):
            if stem == "playback":
                return 2
            job.result.mkdir()
            for name in jobs.OUTPUTS:
                (job.result / name).write_bytes(b"engine output")
            return 0

        with patch.object(jobs.AnalysisJob, "_execute", execution):
            job = self.manager.start(self.selection, jobs.Settings())
            self.assertTrue(job.done.wait(5))
        self.assertEqual(job.snapshot().state, "complete")
        self.assertTrue(job.snapshot().playback_warning)
        self.assertTrue((job.result / "annotated.mp4").is_file())
        self.assertFalse((job.result / "viewing.mp4").exists())


@unittest.skipUnless(AVAILABLE_UI, "Install requirements-ui.txt for the Streamlit integration checks")
class InterfaceTest(unittest.TestCase):
    def test_project_launch_settings_are_local_and_skip_email_prompt(self):
        with (PROJECT / ".streamlit/config.toml").open("rb") as config_file:
            config = tomllib.load(config_file)
        self.assertEqual(config["server"]["address"], "127.0.0.1")
        self.assertEqual(config["server"]["maxUploadSize"], 500)
        self.assertIs(config["server"]["showEmailPrompt"], False)
        self.assertIs(config["browser"]["gatherUsageStats"], False)

    def test_profiles_and_orientation_controls_send_expected_cli_options(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            selection = Selection(root / "source.avi", "source.avi", VideoInfo(32, 24, 10, 3))
            assets = [Asset(kind, root, "verified", "Verified fixture") for kind in ("person", "marker")]
            with (
                patch.dict(os.environ, FOOTFALL_MODELS_DIR=str(root), FOOTFALL_OUTPUT_DIR=str(root / "runs")),
                patch("local_demo.assets.inspect_assets", return_value=assets),
                patch("local_demo.media.select_path", return_value=selection),
                patch.object(jobs.JobManager, "start", side_effect=RuntimeError("Record settings only")) as start,
            ):
                app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=15).run()
                next(radio for radio in app.radio if radio.label == "Video source").set_value("Local path").run()
                app.text_input[0].set_value(str(selection.path)).run()

                def control(widgets, label):
                    return next(widget for widget in widgets if widget.label == label)

                def verify_launch(profile, orientation):
                    control(app.button, "Run analysis").click().run()
                    self.assertFalse(app.exception)
                    self.assertEqual(start.call_args.args, (selection, jobs.Settings(profile, orientation)))
                    command = jobs.engine_command(selection.path, root / "result", start.call_args.args[1], root)
                    self.assertEqual(command[command.index("--profile") + 1], profile)
                    self.assertEqual(command[-2:], ["--orientation", orientation])

                self.assertEqual(control(app.selectbox, "Detection profile").value, "Recommended")
                self.assertEqual(control(app.radio, "Orientation").value, "Automatic (recommended)")
                self.assertEqual(control(app.radio, "Orientation").options,
                                 ["Automatic (recommended)", "As recorded"])
                self.assertEqual([widget.label for widget in app.selectbox], ["Detection profile"])
                verify_launch("interview", "auto")
                control(app.radio, "Orientation").set_value("As recorded").run()
                verify_launch("interview", "native")

                control(app.selectbox, "Detection profile").select("Standard").run()
                self.assertEqual(control(app.radio, "Orientation").value, "As recorded")
                verify_launch("baseline", "native")
                control(app.radio, "Orientation").set_value("Automatic (recommended)").run()
                verify_launch("baseline", "auto")

    def test_application_explains_missing_and_invalid_assets(self):
        from streamlit.testing.v1 import AppTest

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            (root / "staff_marker_prototypes.npz").write_bytes(b"invalid")
            with patch.dict(os.environ, FOOTFALL_MODELS_DIR=str(root)):
                app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=15).run()
        self.assertFalse(app.exception)
        self.assertTrue(next(b for b in app.button if b.label == "Run analysis").disabled)
        self.assertTrue(any(x.label == "Set up model assets" for x in app.expander))
        self.assertTrue(any("differs from the validated G2 asset" in x.value for x in app.caption))
        self.assertTrue(any("File is missing" in x.value for x in app.caption))

    def test_result_metrics_and_timeline_read_the_published_files(self):
        from local_demo.results import read_report

        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            summary = {"frame_count": 4, "staff_present_frames": 2, "direct_staff_rows": 1,
                       "confirmed_track_ids": 1, "staff_intervals": 1, "nominal_fps": 10}
            (root / "summary.json").write_text(json.dumps(summary))
            (root / "frames.csv").write_text(
                "frame_index,timestamp_s,staff_present,evidence\n"
                "0,0.0,0,none\n1,0.1,1,marker\n2,0.2,1,inferred\n3,0.3,0,unresolved\n"
            )
            (root / "staff.csv").write_text("frame_index,track_id,evidence\n1,7,marker\n2,7,inferred\n")
            (root / "intervals.csv").write_text("start_frame,end_frame\n1,2\n")
            report = read_report(root)
            segments = report.timeline()
            self.assertEqual((report.staff_frames, report.direct_frames, report.track_ids), (2, 1, 1))
            self.assertEqual([segment["Evidence"] for segment in segments],
                             ["No staff claim", "Direct marker", "Inferred presence", "Unresolved"])
            self.assertAlmostEqual(segments[-1]["End"], .4)


if __name__ == "__main__":
    unittest.main()
