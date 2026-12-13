"""Run the unmodified G2 CLI in one supervised local process group at a time."""

from dataclasses import asdict, dataclass, replace
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from tempfile import mkdtemp
from threading import Event, Lock, Thread
from time import monotonic
import traceback

from footfall.orientation import VIEWS

from .assets import ASSET_FILES, ROOT
from .media import Selection, playback_command


PROGRESS = re.compile(r"^(Processed|Rendered) (\d+)(?:/(\d+))? frames · ([\d.]+) FPS$")
STAGES = (
    ("Loading ", "Loading model assets"),
    ("Checking camera orientation", "Checking orientation"),
    ("Video ", "Analyzing video"),
    ("Classifying staff tracks", "Associating staff tracks"),
    ("Writing prediction tables", "Writing result tables"),
    ("Rendering annotated video", "Rendering annotated video"),
)
OUTPUTS = ("summary.json", "frames.csv", "staff.csv", "intervals.csv", "annotated.mp4")


@dataclass(frozen=True)
class Settings:
    profile: str = "interview"
    orientation: str | None = None

    def __post_init__(self):
        if self.profile not in ("interview", "baseline"):
            raise ValueError("Choose the interview or baseline profile.")
        if self.orientation is not None and self.orientation not in ("auto", *VIEWS):
            raise ValueError("Choose an available orientation correction.")


@dataclass(frozen=True)
class Status:
    state: str = "running"
    stage: str = "Starting analysis"
    frames: int | None = None
    total: int | None = None
    fps: float | None = None
    orientation: str | None = None
    elapsed: float = 0.
    error: str | None = None
    playback_warning: str | None = None

    @property
    def active(self):
        return self.state in ("running", "stopping")


def progress_update(status, line):
    if match := PROGRESS.fullmatch(line):
        verb, frames, total, fps = match.groups()
        return replace(status, stage="Analyzing video" if verb == "Processed" else "Rendering annotated video",
                       frames=int(frames), total=int(total) if total else None, fps=float(fps))
    if line.startswith("Working orientation: "):
        return replace(status, orientation=line.removeprefix("Working orientation: "))
    for prefix, stage in STAGES:
        if line.startswith(prefix):
            return replace(status, stage=stage, frames=None, total=None, fps=None)
    return status


def engine_command(source, destination, settings, models):
    command = [
        sys.executable, "-m", "footfall.staff", str(source), "--out", str(destination),
        "--profile", settings.profile, "--marker-model", str(models / ASSET_FILES["marker"]),
        "--person-model", str(models / ASSET_FILES["person"]),
    ]
    if settings.orientation is not None:
        command += ["--orientation", settings.orientation]
    return command


def signal_group(process, sig):
    try:
        if os.name == "posix":
            os.killpg(process.pid, sig)
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
    except ProcessLookupError:
        pass


def stop_process(process):
    signal_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    # Also reap a group member that outlived its leader or ignored SIGTERM.
    if os.name == "posix" or process.poll() is None:
        signal_group(process, signal.SIGKILL)
    process.wait()


class AnalysisJob:
    def __init__(self, directory, selection, settings):
        self.directory = directory
        self.result = directory / "result"
        self.source = selection.path
        self.filename = selection.name
        self.settings = settings
        self._selection = selection
        self._status = Status()
        self._lock = Lock()
        self._process = None
        self._started = monotonic()
        self._finished = None
        self._cancel = Event()
        self.done = Event()

    def snapshot(self):
        with self._lock:
            elapsed = (self._finished if self._finished is not None else monotonic()) - self._started
            return replace(self._status, elapsed=elapsed)

    def cancel(self):
        with self._lock:
            if self._status.state != "running":
                return False
            self._cancel.set()
            self._status = replace(self._status, state="stopping", stage="Stopping analysis")
            process = self._process
        if process is not None:
            Thread(target=stop_process, args=(process,), daemon=True).start()
        return True

    def _set_stage(self, stage):
        with self._lock:
            if not self._cancel.is_set():
                self._status = replace(self._status, stage=stage, frames=None, total=None, fps=None)

    def _execute(self, command, stem, *, track_progress=False):
        logfile = self.directory / f"{stem}.log"
        stdout = self.directory / f"{stem}.stdout"
        with logfile.open("w", encoding="utf-8") as log, stdout.open("w", encoding="utf-8") as output:
            if self._cancel.is_set():
                return 1
            process = subprocess.Popen(
                command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", start_new_session=os.name == "posix",
            )
            with self._lock:
                self._process = process
                cancelled = self._cancel.is_set()
            try:
                if cancelled:
                    stop_process(process)
                with process.stderr:
                    for raw in process.stderr:
                        log.write(raw)
                        log.flush()
                        if track_progress:
                            with self._lock:
                                if not self._cancel.is_set():
                                    self._status = progress_update(self._status, raw.strip())
                return process.wait()
            finally:
                if process.poll() is None:
                    stop_process(process)
                with self._lock:
                    self._process = None

    def run(self, models):
        failure = None
        viewing_warning = None
        pending = self.result / ".viewing.part.mp4"
        try:
            code = self._execute(engine_command(self.source, self.result, self.settings, models),
                                 "engine", track_progress=True)
            if not self._cancel.is_set():
                if code != 0:
                    raise RuntimeError(f"The detection engine exited with status {code}.")
                if any(not (self.result / name).is_file() for name in OUTPUTS):
                    raise RuntimeError("The engine did not write every expected result file.")
                self._set_stage("Preparing browser playback")
                try:
                    converted = self._execute(playback_command(self.result / "annotated.mp4", pending),
                                              "playback")
                    if not self._cancel.is_set():
                        if converted or not pending.is_file():
                            raise RuntimeError("FFmpeg did not finish the viewing copy.")
                        pending.replace(self.result / "viewing.mp4")
                except (OSError, ValueError, RuntimeError, ImportError) as error:
                    viewing_warning = str(error)
        except Exception as error:
            failure = str(error) or type(error).__name__
            try:
                (self.directory / "supervisor.log").write_text(traceback.format_exc(), encoding="utf-8")
            except OSError:
                pass
        finally:
            try:
                pending.unlink(missing_ok=True)
                # G2 builds unpublished results in a temporary sibling directory.
                for abandoned in self.directory.glob(".staff-*"):
                    if abandoned.is_dir() and not abandoned.is_symlink():
                        shutil.rmtree(abandoned, ignore_errors=True)
            except OSError:
                pass
            finally:
                with self._lock:
                    state = "cancelled" if self._cancel.is_set() else "failed" if failure else "complete"
                    stage = {"cancelled": "Analysis cancelled", "failed": "Analysis failed",
                             "complete": "Results ready"}[state]
                    self._finished = monotonic()
                    self._status = replace(self._status, state=state, stage=stage, error=failure,
                                           playback_warning=viewing_warning)
                    self._selection = None
                    self.done.set()


class JobManager:
    """A single job slot shared by all sessions served by the local app."""

    def __init__(self, output_root, models):
        self.output_root = output_root
        self.models = models
        self._lock = Lock()
        self._latest = None

    @property
    def latest(self):
        with self._lock:
            return self._latest

    def start(self, selection, settings):
        with self._lock:
            if self._latest and self._latest.snapshot().active:
                raise RuntimeError("An analysis already occupies the job slot.")
            self.output_root.mkdir(parents=True, exist_ok=True)
            directory = Path(mkdtemp(prefix="analysis-", dir=self.output_root))
            job = AnalysisJob(directory, selection, settings)
            (directory / "request.json").write_text(
                json.dumps({"filename": job.filename, **asdict(settings)}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            Thread(target=job.run, args=(self.models,), daemon=True, name="footfall-analysis").start()
            self._latest = job
        return job

    def close(self):
        job = self.latest
        if job and job.snapshot().active:
            job.cancel()
            job.done.wait(timeout=5)
