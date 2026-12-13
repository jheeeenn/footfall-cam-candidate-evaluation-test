"""Install and verify the exact local assessment assets."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import os
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

import cv2

from footfall.foreground import load_prototypes
from footfall.staff import ASSET_CHECKSUMS, MARKER_MODEL, PERSON_MODEL


ROOT = Path(__file__).resolve().parents[1]
ASSET_FILES = {"person": PERSON_MODEL.name, "marker": MARKER_MODEL.name}
ASSET_NAMES = {"person": "YOLOX-S person model", "marker": "Staff marker prototype bank"}
MODEL_DIRECTORY = "models/object_detection_yolox"
PERSON_SOURCES = (
    f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/{MODEL_DIRECTORY}/{PERSON_MODEL.name}",
    f"https://huggingface.co/opencv/opencv_zoo/resolve/main/{MODEL_DIRECTORY}/{PERSON_MODEL.name}",
)


@dataclass(frozen=True)
class Asset:
    kind: str
    path: Path
    state: str
    detail: str

    @property
    def ready(self):
        return self.state == "verified"


def models_directory():
    return Path(os.environ.get("FOOTFALL_MODELS_DIR", ROOT / "models")).expanduser().resolve()


def checksum(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_asset(kind, path):
    if not path.is_file():
        return Asset(kind, path, "missing", "File is missing.")
    try:
        if checksum(path) != ASSET_CHECKSUMS[kind]:
            return Asset(kind, path, "invalid", "SHA-256 differs from the validated G2 asset.")
        if kind == "person":
            cv2.dnn.readNetFromONNX(str(path))
        else:
            load_prototypes(path)
    except (OSError, ValueError, cv2.error) as error:
        return Asset(kind, path, "invalid", f"OpenCV could not load the asset. {error}")
    return Asset(kind, path, "verified", "SHA-256 and loading verified.")


def inspect_assets(directory):
    return [verify_asset(kind, directory / filename) for kind, filename in ASSET_FILES.items()]


def asset_stamps(directory):
    """Include file identity and modification data in the UI readiness cache key."""
    records = []
    for name in ASSET_FILES.values():
        try:
            stat = (directory / name).stat()
            records.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError:
            records.append(None)
    return tuple(records)


def install_stream(kind, source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix=".asset-", delete=False) as file:
            temporary = Path(file.name)
            shutil.copyfileobj(source, file, length=1024 * 1024)
        if checksum(temporary) != ASSET_CHECKSUMS[kind]:
            raise ValueError("SHA-256 differs from the validated G2 asset")
        # Publish only the verified bytes, without replacing a concurrent install.
        os.link(temporary, destination)
    except FileExistsError:
        if checksum(destination) != ASSET_CHECKSUMS[kind]:
            raise ValueError(f"Move the unverified file aside before retrying: {destination}") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def ensure_person(destination):
    current = verify_asset("person", destination)
    if current.ready:
        return
    if destination.exists():
        raise ValueError(f"Move the unverified file aside before retrying: {destination}")
    errors = []
    for url in PERSON_SOURCES:
        print(f"Downloading the OpenCV Zoo model from {url}", file=sys.stderr, flush=True)
        try:
            with urlopen(url, timeout=45) as response:
                install_stream("person", response, destination)
        except (OSError, URLError, ValueError) as error:
            errors.append(str(error))
        else:
            return
    raise ValueError("The official model sources failed verification or could not be reached. "
                     "Download the exact file from OpenCV Zoo and place it in the model folder. "
                     + " / ".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=models_directory())
    parser.add_argument("--download-person", action="store_true", help="Fetch from official OpenCV Zoo mirrors")
    parser.add_argument("--marker-bank", type=Path, help="Copy an authorized private marker bank")
    args = parser.parse_args()
    try:
        if args.download_person:
            ensure_person(args.models / PERSON_MODEL.name)
        if args.marker_bank:
            with args.marker_bank.expanduser().open("rb") as file:
                install_stream("marker", file, args.models / MARKER_MODEL.name)
        statuses = inspect_assets(args.models)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    for asset in statuses:
        print(f"{ASSET_NAMES[asset.kind]} · {asset.state} · {asset.path}\n  {asset.detail}")
    if not all(asset.ready for asset in statuses):
        print("Fetch the person model with --download-person and install the private NPZ with --marker-bank.",
              file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
