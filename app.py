"""Local video analysis and review using the frozen detection CLI."""

import atexit
import os
from pathlib import Path
import shlex
import subprocess
import sys

import altair as alt
import streamlit as st

from local_demo.assets import ASSET_NAMES, ROOT, asset_stamps, inspect_assets, models_directory
from local_demo.jobs import JobManager, Settings
from local_demo.media import VIDEO_TYPES, select_path, stage_upload
from local_demo.results import EVIDENCE_COLORS, ORIENTATION_NAMES, read_report


st.set_page_config(page_title="Staff Presence Analysis", layout="wide")
st.html("<style>" + (ROOT / "local_demo/style.css").read_text(encoding="utf-8") + "</style>")

PROFILES = {"Recommended": "interview", "Standard": "baseline"}
AUTOMATIC = "Automatic (recommended)"
AS_RECORDED = "As recorded"


@st.cache_data(show_spinner=False, max_entries=6)
def readiness(model_root, stamps):
    return inspect_assets(model_root)


@st.cache_resource(show_spinner=False)
def manager_for(root, model_root):
    manager = JobManager(root, model_root)
    atexit.register(manager.close)
    return manager


def clock_label(seconds):
    minutes, seconds = divmod(max(0, round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"


def asset_panel(statuses, model_root):
    needs_setup = not all(asset.ready for asset in statuses)
    with st.expander("Model details" if not needs_setup else "Set up model assets", expanded=needs_setup):
        for asset in statuses:
            st.markdown(f"**{ASSET_NAMES[asset.kind]}** · {asset.state.capitalize()}")
            st.caption(asset.detail)
        if needs_setup:
            st.code(f"./.venv/bin/python -m local_demo.assets --models {shlex.quote(str(model_root))}",
                    language="bash")
            st.caption("Restore the two bundled model files from the checkout, then check again.")
            st.button("Check assets again", on_click=readiness.clear)


def choose_video(disabled):
    st.subheader("Select a video")
    upload_limit = st.get_option("server.maxUploadSize")
    st.caption(f"Browser uploads are limited to {upload_limit:,} MB. For larger recordings, use Local path "
               "to read the file directly without uploading or copying it.")
    mode = st.radio("Video source", ("Browse or drop", "Local path"), horizontal=True,
                    label_visibility="collapsed", disabled=disabled)
    serial = st.session_state.get("input_serial", 0)
    selected_path = ""
    upload = None
    if mode == "Browse or drop":
        upload = st.file_uploader("Video file", type=VIDEO_TYPES, key=f"upload-{serial}",
                                  label_visibility="collapsed", disabled=disabled)
        signature = (mode, upload.file_id, upload.name) if upload else None
    else:
        selected_path = st.text_input("Video path", placeholder="/path/to/Video clip.mp4",
                                      key=f"local-path-{serial}", disabled=disabled).strip()
        signature = (mode, selected_path) if selected_path else None
    if signature != st.session_state.get("selection_signature"):
        st.session_state.update(selection_signature=signature, selection=None, input_error=None)
        if signature:
            try:
                with st.spinner("Reading video metadata…"):
                    st.session_state.selection = (
                        stage_upload(upload, upload.name) if upload else select_path(selected_path)
                    )
            except (ValueError, OSError) as error:
                st.session_state.input_error = str(error)

    if error := st.session_state.get("input_error"):
        st.error(f"Video unavailable. {error}")
    selection = st.session_state.get("selection")
    if selection:
        st.text(selection.name)
        info = selection.info
        fields = (
            ("Resolution", f"{info.width:,} × {info.height:,}"),
            ("Est. duration", f"{info.duration:.2f} s" if info.duration else "—"),
            ("Reported frames", f"{info.frames:,}" if info.frames else "—"),
            ("Nominal FPS", f"{info.fps:g}"),
        )
        for column, (name, value) in zip(st.columns(4), fields, strict=True):
            column.metric(name, value)
    return selection


def configuration(active):
    st.subheader("Configure analysis")
    label = st.selectbox("Detection profile", tuple(PROFILES), disabled=active)
    profile = PROFILES[label]
    mode = st.radio("Orientation", (AUTOMATIC, AS_RECORDED),
                    index=0 if profile == "interview" else 1,
                    key=f"orientation-mode-{profile}", disabled=active)
    st.caption("Video exports and XY coordinates keep the input orientation.")
    return Settings(profile, "auto" if mode == AUTOMATIC else "native")


def show_location(job, *, published=False):
    path = job.result if published else job.directory
    st.code(str(path), language=None)
    if sys.platform == "darwin" and st.button("Open result folder", key=f"open-{job.directory.name}"):
        try:
            subprocess.run(["/usr/bin/open", str(path)], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            st.info("Open the displayed path in Finder.")


def reset_selection():
    st.session_state.update(
        selected_job=None, selection_signature=None,
        selection=None, input_error=None, input_serial=st.session_state.get("input_serial", 0) + 1,
    )
    st.rerun()


@st.fragment(run_every=.7)
def show_progress(job):
    status = job.snapshot()
    if not status.active:
        st.rerun()
    with st.container(border=True):
        st.subheader(status.stage)
        st.text(job.filename)
        fields = [f"Elapsed {clock_label(status.elapsed)}"]
        if status.frames is not None:
            count = f"{status.frames:,}"
            if status.total is not None:
                count += f" / {status.total:,}"
            fields.append(f"{count} frames")
        if status.fps is not None:
            fields.append(f"{status.fps:.1f} processing FPS")
        if status.orientation is not None:
            fields.append(ORIENTATION_NAMES.get(status.orientation, status.orientation))
        st.caption("  ·  ".join(fields))
        if status.frames is not None and status.total and status.frames <= status.total:
            st.progress(status.frames / status.total)
        if st.button("Cancel analysis", disabled=status.state == "stopping"):
            job.cancel()


def show_timeline(report):
    st.subheader("Staff-presence timeline")
    chart = (
        alt.Chart(alt.Data(values=report.timeline()))
        .mark_bar(size=23)
        .encode(
            x=alt.X("Start:Q", title=None),
            x2="End:Q",
            color=alt.Color("Evidence:N", scale=alt.Scale(domain=list(EVIDENCE_COLORS),
                                                         range=list(EVIDENCE_COLORS.values())),
                            legend=None),
            tooltip=["Evidence:N", "First frame:Q", "Last frame:Q",
                     alt.Tooltip("Start:Q", format=".2f"), alt.Tooltip("End:Q", format=".2f")],
        )
        .properties(height=42)
    )
    st.altair_chart(chart, width="stretch", theme="streamlit")
    key = "".join(
        f'<span style="color:{color if label in ("Direct marker", "Inferred presence") else "inherit"}">'
        f'<i style="background:{color}"></i>{label}</span>'
        for label, color in EVIDENCE_COLORS.items()
    )
    st.html(f'<div class="timeline-key"><span>Video time (s)</span>{key}</div>')


def show_tables(report):
    intervals, people = st.tabs(["Detected intervals", "Person locations"])
    with intervals:
        if report.intervals.empty:
            st.info("No staff presence intervals were reported.")
        else:
            st.caption("Frame numbers start at zero. Interval endpoints are inclusive.")
            st.dataframe(report.intervals.rename(columns={
                "start_frame": "Start frame", "end_frame": "End frame", "start_s": "Start (s)",
                "end_s": "End (s)", "frame_count": "Frames",
            }), hide_index=True, width="stretch")
    with people:
        if report.staff.empty:
            st.info("No confirmed staff locations were reported.")
        else:
            st.caption("XY is the person-box center in input pixels, measured from the top-left corner.")
            table = report.staff
            if report.track_ids > 1:
                track = st.selectbox("Track filter", ("All tracks", *sorted(table["track_id"].unique())))
                if track != "All tracks":
                    table = table[table["track_id"].eq(track)]
            columns = {
                "frame_index": "Frame", "timestamp_s": "Time (s)", "track_id": "Track ID",
                "x": "X", "y": "Y", "evidence": "Evidence", "location_source": "Location source",
                "tag_x": "Marker X", "tag_y": "Marker Y",
            }
            st.dataframe(table[list(columns)].rename(columns=columns), hide_index=True, width="stretch")


def download(path, label, mime):
    st.download_button(label, data=path.read_bytes, file_name=path.name, mime=mime, on_click="ignore")


def show_completed(job):
    header, action = st.columns([3, 1], vertical_alignment="center")
    header.header("Review results")
    if action.button("Analyze another video", width="stretch"):
        reset_selection()
    try:
        report = read_report(job.result)
    except (OSError, ValueError, KeyError, TypeError) as error:
        st.error(f"Result files could not be opened. {error}")
        show_location(job)
        return
    st.text(job.filename)
    summary = report.summary
    total = len(report.frames)
    viewer, stats = st.columns([1.65, 1], gap="large")
    with viewer:
        st.subheader("Annotated video")
        playback = job.result / "viewing.mp4"
        if playback.is_file():
            st.video(playback)
            st.caption("Green boxes carry direct marker evidence. Blue boxes show inferred identity.")
        else:
            st.warning("The browser viewing copy is unavailable. Download the original annotated video.")
            if warning := job.snapshot().playback_warning:
                st.caption(warning)
    with stats:
        rows = (
            (("Decoded frames", f"{total:,}"), ("Staff-present frames", f"{report.staff_frames:,}")),
            (("Staff presence", f"{report.staff_frames / total:.1%}"),
             ("Confirmed track IDs", f"{report.track_ids:,}")),
            (("Direct marker frames", f"{report.direct_frames:,}"),
             ("Unresolved frames", f"{report.unresolved_frames:,}")),
        )
        for row in rows:
            for column, (label, value) in zip(st.columns(2), row, strict=True):
                column.metric(label, value)
        st.caption(f"{report.direct_rows:,} direct marker rows. Track IDs may include fragments of the same person.")
        orientation = report.orientation
        mode = (orientation.get("scout") or {}).get("decision")
        labels = {"ambiguous": "Automatic decision ambiguous", "marker-vote": "Automatic marker vote",
                  "no-frame-count": "Automatic scout unavailable"}
        detail = labels.get(mode, "Fixed orientation")
        st.write(f"**Applied correction** · {ORIENTATION_NAMES[orientation['applied']]}")
        st.caption(detail)
        st.caption(f"Engine time {clock_label(summary['wall_seconds'])} · "
                   f"{summary['processing_fps']:.2f} processing FPS")
    show_timeline(report)
    show_tables(report)
    st.subheader("Export results")
    columns = st.columns(4)
    with columns[0]:
        download(job.result / "annotated.mp4", "Annotated video", "video/mp4")
        if playback.is_file():
            download(playback, "Browser viewing copy", "video/mp4")
    for column, filename, label in zip(columns[1:], ("frames.csv", "intervals.csv", "staff.csv"),
                                       ("Frame CSV", "Intervals CSV", "Locations CSV"), strict=True):
        with column:
            download(job.result / filename, label, "text/csv")
    with st.expander("Result folder"):
        show_location(job, published=True)


def main():
    model_root = models_directory()
    output_root = Path(os.environ.get("FOOTFALL_OUTPUT_DIR", ROOT / "outputs/ui/runs")).expanduser().resolve()
    manager = manager_for(output_root, model_root)
    latest = manager.latest
    busy = latest is not None and latest.snapshot().active
    if busy or ("selected_job" not in st.session_state and latest):
        st.session_state.selected_job = latest
    job = st.session_state.get("selected_job")
    statuses = readiness(model_root, asset_stamps(model_root))
    ready = all(asset.ready for asset in statuses)

    top, badge = st.columns([3, 1], vertical_alignment="center")
    with top:
        st.html(
            '<div class="handoff-header">'
            '<h1>Staff Presence Analysis</h1><p>Local analysis for overhead video.</p></div>'
        )
    with badge:
        st.html('<span class="asset-chip">Models verified</span>' if ready else
                '<span class="asset-chip attention">Model setup needed</span>')
    st.divider()

    if job and job.snapshot().state == "complete":
        show_completed(job)
        return

    source, options = st.columns([1.4, 1], gap="large")
    with source:
        with st.container(border=True):
            selection = choose_video(busy)
    with options:
        with st.container(border=True):
            settings = configuration(busy)
            if st.button("Run analysis", type="primary", width="stretch",
                         disabled=busy or not ready or selection is None):
                try:
                    st.session_state.selected_job = manager.start(selection, settings)
                    st.rerun()
                except (OSError, RuntimeError) as error:
                    st.error(str(error))
        asset_panel(statuses, model_root)

    if job is None:
        return
    st.divider()
    status = job.snapshot()
    if status.active or status.state == "complete":
        show_progress(job)
    else:
        if status.state == "failed":
            st.error(f"{status.stage}. {status.error or 'The engine did not finish.'}")
            path = job.directory / "engine.log"
            if path.is_file():
                with st.expander("Engine log"):
                    st.code("\n".join(path.read_text(encoding="utf-8").splitlines()[-14:]), language=None)
        else:
            st.info("Analysis cancelled. You can run again or choose another video.")
        with st.expander("Run folder"):
            show_location(job)


main()
st.html(
    '<footer class="app-footer" role="contentinfo">'
    'Developed by: JXuan (Yap Jun Heen) <span>junheen04@icloud.com</span>'
    '</footer>'
)
