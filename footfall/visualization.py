"""Readable evidence overlays rendered in the source image coordinate system."""

import cv2

from .people import center

FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL = (23, 22, 18)
TEXT = (239, 244, 247)
DIRECT = (110, 240, 103)
INFERRED = (255, 197, 82)
UNRESOLVED = (67, 194, 255)


def text_size(text, scale, thickness):
    (width, height), baseline = cv2.getTextSize(text, FONT, scale, thickness)
    return width, height, baseline


def panel_layout(lines, image_size, scale):
    width, height = image_size
    padding = min(8, max(2, round(9 * scale)))
    thickness = 1 if scale < .75 else 2
    sizes = [text_size(text, scale, thickness) for text, _ in lines]
    for _ in range(2):
        text_width = max(size[0] for size in sizes)
        text_height = sum(size[1] + size[2] for size in sizes)
        fit = min(1., max(1, width - 2 * padding) / max(1, text_width),
                  max(1, height - 2 * padding) / max(1, text_height))
        if fit == 1:
            break
        # Leave space for integer raster rounding in OpenCV's glyph extents.
        scale *= .96 * fit
        thickness = 1
        sizes = [text_size(text, scale, thickness) for text, _ in lines]
    return (min(width, max(size[0] for size in sizes) + 2 * padding),
            min(height, sum(size[1] + size[2] for size in sizes) + 2 * padding),
            scale, thickness, padding, sizes)


def draw_panel(image, lines, origin, layout):
    x, y = origin
    width, height, scale, thickness, padding, sizes = layout
    cv2.rectangle(image, (x, y), (x + width - 1, y + height - 1), PANEL, -1)
    baseline_y = y + padding
    for (label, color), (_, text_height, descent) in zip(lines, sizes):
        baseline_y += text_height
        cv2.putText(image, label, (x + padding, baseline_y), FONT, scale, color,
                    thickness, cv2.LINE_AA)
        baseline_y += descent
    return x, y, x + width, y + height


def overlap(left, right):
    ax, ay, bx, by = left
    cx, cy, dx, dy = right
    return max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))


def label_origin(box, panel_size, image_size, occupied):
    x0, y0, x1, y1 = box
    width, height = panel_size
    gap = 4
    positions = ((x0, y0 - height - gap), (x0, y1 + gap), (x1 + gap, y0),
                 (x0 - width - gap, y0), (x0, y0))
    choices = []
    for order, (x, y) in enumerate(positions):
        x = min(max(x, 0), image_size[0] - width)
        y = min(max(y, 0), image_size[1] - height)
        panel = x, y, x + width, y + height
        choices.append((sum(overlap(panel, other) for other in occupied),
                        overlap(panel, box), order, (x, y)))
    return min(choices)[-1]


def overlay(image, staff, weak, frame=0, timestamp=0.0, *, unresolved=False):
    """Show frame status and put each confirmed track's evidence next to its box."""
    height, width = image.shape[:2]
    image_size = width, height
    scale = min(.92, max(.38, min(width / 1350, height / 950)))
    margin = min(12, max(3, round(scale * 14)))
    panel_size = max(1, width - 2 * margin), max(1, height - 2 * margin)

    if staff:
        direct = any(person.marker is not None for person in staff)
        status = ("Staff present - direct marker", DIRECT) if direct else (
            "Staff present - inferred identity", INFERRED)
    elif weak or unresolved:
        status = "Staff presence unresolved", UNRESOLVED
    else:
        status = "Staff absent", TEXT

    lines = [(f"Frame {frame}   |   {timestamp:.3f} s", TEXT)]
    count = f"Confirmed tracks {len(staff)}"
    combined = f"{status[0]}   |   {count}"
    if text_size(combined, scale, 1)[0] + 2 * margin <= panel_size[0]:
        lines.append((combined, status[1]))
    else:
        lines.extend((status, (count, TEXT)))
    if staff and unresolved:
        lines.append(("Additional staff identity unresolved", UNRESOLVED))
    if weak:
        lines.append(("Exposure interruption", UNRESOLVED))

    # Draw geometry first so every text plate stays readable at a video edge.
    labels = []
    for person in sorted(staff, key=lambda item: item.track_id):
        box = person.observation.box
        x0, y0, x1, y1 = map(round, box)
        direct = person.marker is not None
        color = DIRECT if direct else INFERRED
        cv2.rectangle(image, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), color, 2)
        x, y = center(box)
        cv2.drawMarker(image, (round(x), round(y)), color, cv2.MARKER_CROSS, 14, 2)
        if direct:
            cv2.circle(image, (person.marker.x, person.marker.y), 5, UNRESOLVED, 1)
        evidence = "Direct marker" if direct else "Inferred identity"
        labels.append(((x0, y0, x1, y1), [
            (f"ID {person.track_id}   {evidence}", color), (f"X {x:.1f}   Y {y:.1f}", TEXT),
        ]))

    header_layout = panel_layout(lines, panel_size, scale)
    occupied = [(margin, margin, margin + header_layout[0], margin + header_layout[1])]
    for box, lines_for_track in labels:
        layout = panel_layout(lines_for_track, image_size, max(.33, scale * .86))
        origin = label_origin(box, layout[:2], image_size, occupied)
        occupied.append(draw_panel(image, lines_for_track, origin, layout))
    draw_panel(image, lines, (margin, margin), header_layout)
