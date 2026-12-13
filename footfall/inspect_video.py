"""Decode a video, emit metadata and optionally create local contact sheets."""

import argparse
import json
from pathlib import Path

import cv2

from .video import contact_sheet, decoded_frames, open_video, write_image


def inspect(path, directory, every, preview_width, native):
    directory.mkdir(parents=True, exist_ok=True)
    tiles = []
    last_preview = None
    with open_video(path) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = bytes((fourcc >> shift) & 255 for shift in range(0, 32, 8)).decode(
            "ascii", errors="replace"
        ).strip("\0")
        metadata = {
            "backend": capture.getBackendName(), "fps": fps, "header_frames": declared,
            "fourcc": codec,
        }
        sizes = set()
        for index, frame in decoded_frames(capture):
            height, width = frame.shape[:2]
            sizes.add((width, height))
            if not every or index % every:
                continue
            if native:
                write_image(directory / f"frame-{index:06d}.png", frame)
            preview = cv2.resize(frame, (preview_width, round(height * preview_width / width)),
                                 interpolation=cv2.INTER_AREA)
            tiles.append((str(index), preview))
            last_preview = index
            if len(tiles) == 12:
                contact_sheet(directory / f"through-{index:06d}.jpg", tiles)
                tiles.clear()
        if tiles:
            contact_sheet(directory / f"through-{last_preview:06d}.jpg", tiles)
    metadata.update(decoded_frames=index + 1, decoded_sizes=sorted(sizes),
                    duration_s=(index + 1) / fps if fps > 0 else None)
    report = json.dumps(metadata, indent=2) + "\n"
    (directory / "metadata.json").write_text(report)
    print(report, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=0)
    parser.add_argument("--preview-width", type=int, default=320)
    parser.add_argument("--native", action="store_true")
    args = parser.parse_args()
    if args.every < 0 or args.preview_width < 40:
        parser.error("--every must be nonnegative and --preview-width at least 40")
    try:
        inspect(args.video, args.out, args.every, args.preview_width, args.native)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
