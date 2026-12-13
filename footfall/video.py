"""Sequential decoding and review images in original video coordinates."""

from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np


@contextmanager
def open_video(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Video file does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        yield capture
    finally:
        capture.release()


def decoded_frames(capture, orientation=None):
    """Read in presentation order and detect empty or incomplete decodes."""
    declared = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    count = 0
    while True:
        decoded, frame = capture.read()
        if not decoded:
            break
        yield count, orientation.image(frame) if orientation is not None else frame
        count += 1
    if not count:
        raise ValueError("Video contains no decodable frames")
    if declared > 0 and count < declared:
        raise ValueError(f"Decode stopped after {count} frames (header reports {declared})")


def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write review image: {path}")


def contact_sheet(path, tiles, columns=4):
    """Render same-sized image tiles with captions."""
    height, width = tiles[0][1].shape[:2]
    columns = min(columns, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    sheet = np.full((rows * (height + 24), columns * width, 3), 24, np.uint8)
    for index, (label, tile) in enumerate(tiles):
        row, col = divmod(index, columns)
        x, y = col * width, row * (height + 24)
        cv2.putText(sheet, label, (x + 5, y + 17), cv2.FONT_HERSHEY_SIMPLEX, .46,
                    (245, 245, 245), 1, cv2.LINE_AA)
        sheet[y + 24:y + 24 + height, x:x + width] = tile
    write_image(path, sheet)
