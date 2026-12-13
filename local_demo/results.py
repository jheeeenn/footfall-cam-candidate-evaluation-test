"""Read published engine results and derive the presentation data."""

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd

from footfall.visualization import DIRECT, INFERRED


EVIDENCE_NAMES = {
    "marker": "Direct marker",
    "inferred": "Inferred presence",
    "unresolved": "Unresolved",
    "none": "No staff claim",
}
EVIDENCE_COLORS = {
    # OpenCV stores overlay colors in BGR order.
    "Direct marker": "#" + bytes(DIRECT[::-1]).hex(),
    "Inferred presence": "#" + bytes(INFERRED[::-1]).hex(),
    "Unresolved": "#ffc77c",
    "No staff claim": "#465763",
}
ORIENTATION_NAMES = {
    "native": "As recorded", "rot90": "90° clockwise", "rot180": "180°",
    "rot270": "270° clockwise", "mirror": "Horizontal reflection",
    "mirror90": "Horizontal reflection, then 90° clockwise",
    "mirror180": "Vertical reflection",
    "mirror270": "Horizontal reflection, then 270° clockwise",
}


@dataclass(frozen=True)
class Report:
    summary: dict
    frames: pd.DataFrame
    staff: pd.DataFrame
    intervals: pd.DataFrame

    @property
    def staff_frames(self):
        return int(self.frames["staff_present"].sum())

    @property
    def direct_frames(self):
        return int(self.frames["evidence"].eq("marker").sum())

    @property
    def direct_rows(self):
        return int(self.staff["evidence"].eq("marker").sum())

    @property
    def unresolved_frames(self):
        return int(self.frames["evidence"].eq("unresolved").sum())

    @property
    def track_ids(self):
        return int(self.staff["track_id"].nunique())

    @property
    def orientation(self):
        return self.summary["orientation"]

    def timeline(self):
        """Collapse successive frame statuses, preserving their decoded timestamps."""
        frames = self.frames
        groups = frames["evidence"].ne(frames["evidence"].shift())
        starts = frames[groups]["frame_index"].tolist()
        stops = [*starts[1:], len(frames)]
        times = frames["timestamp_s"].tolist()
        end = times[-1] + 1 / self.summary["nominal_fps"]
        return [
            {"Start": times[first], "End": times[stop] if stop < len(times) else end,
             "Evidence": EVIDENCE_NAMES[frames.iloc[first]["evidence"]],
             "First frame": first, "Last frame": stop - 1}
            for first, stop in zip(starts, stops, strict=True)
        ]


def read_report(directory: Path):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    frames = pd.read_csv(directory / "frames.csv")
    staff = pd.read_csv(directory / "staff.csv")
    intervals = pd.read_csv(directory / "intervals.csv")
    report = Report(summary, frames, staff, intervals)
    if (frames.empty or len(frames) != summary["frame_count"]
            or not pd.Index(frames["frame_index"]).equals(pd.RangeIndex(len(frames)))
            or not set(frames["evidence"]).issubset(EVIDENCE_NAMES)
            or report.staff_frames != summary["staff_present_frames"]
            or report.direct_rows != summary["direct_staff_rows"]
            or report.track_ids != summary["confirmed_track_ids"]
            or len(intervals) != summary["staff_intervals"]):
        raise ValueError("The published result tables disagree with the engine summary.")
    return report
