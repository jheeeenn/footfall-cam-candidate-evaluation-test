"""Probe local inputs and prepare browser playback without touching the original."""

from dataclasses import dataclass
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2

from footfall.video import open_video


VIDEO_TYPES = ("mp4", "mov", "m4v", "avi", "mkv", "webm", "mpeg", "mpg", "mts", "ts", "wmv")


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int | None

    @property
    def duration(self):
        return self.frames / self.fps if self.frames else None


@dataclass(frozen=True)
class Selection:
    path: Path
    name: str
    info: VideoInfo
    temporary: TemporaryDirectory | None = None


def probe_video(path):
    try:
        with open_video(path) as capture:
            ok, image = capture.read()
            if not ok or image is None:
                raise ValueError("The decoder could not read an image from this file.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("The video reports no usable nominal frame rate.")
    except cv2.error as error:
        raise ValueError("OpenCV could not read this video.") from error
    return VideoInfo(image.shape[1], image.shape[0], fps, int(count) if math.isfinite(count) and count >= 1 else None)


def select_path(raw_path):
    path = Path(raw_path).expanduser().absolute()
    if not path.is_file():
        raise ValueError("Choose an existing local video file.")
    return Selection(path, path.name, probe_video(path))


def stage_upload(upload, name):
    """Spool browser bytes to a private temporary file using a leaf filename."""
    leaf = name.replace("\\", "/").rsplit("/", 1)[-1]
    if not leaf or leaf in (".", ".."):
        raise ValueError("The uploaded video has no usable filename.")
    temporary = TemporaryDirectory(prefix="footfall-upload-")
    try:
        path = Path(temporary.name) / leaf
        upload.seek(0)
        with path.open("xb") as file:
            shutil.copyfileobj(upload, file, length=1024 * 1024)
        return Selection(path, leaf, probe_video(path), temporary)
    except BaseException:
        temporary.cleanup()
        raise


def playback_command(source, destination):
    from imageio_ffmpeg import get_ffmpeg_exe

    return [
        get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
        "-i", str(source), "-map", "0:v:0", "-an", "-c:v", "libx264", "-preset", "veryfast",
        "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(destination),
    ]
