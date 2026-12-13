# Staff Presence Analysis

Analyze overhead video for the designated staff marker. The application
associates marker evidence with anonymous person tracks and exports predicted
presence, track locations and an annotated video. Processing runs locally.

## Install and launch

Use Python 3.11. From the repository root on macOS or Linux:

```sh
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements-ui.txt
./.venv/bin/python -m local_demo.assets
./.venv/bin/python -m streamlit run app.py
```

The checkout includes both verified models. The verification command checks
their SHA-256 fingerprints and loads them before launch.
[Model provenance and licenses](NOTICE.md)

In VS Code, open this folder and use the Python extension. The workspace
defaults to `.venv`. If an interpreter is already selected, use
**Python: Select Interpreter** and select `.venv/bin/python`.
The **Staff Presence Analysis** launch configuration uses that interpreter
and the Python Debugger extension.

The local app opens at [127.0.0.1:8501](http://127.0.0.1:8501).
Select a video, choose **Recommended** with **Automatic (recommended)**
orientation and select **Run analysis**. Use **Local path** for recordings
over the 500 MB browser upload limit. **As recorded** uses the input view
during detection. Results show the applied orientation. Exported footage
and XY use the input view. Runs are stored in `outputs/ui/runs/`.

If a model is missing or fails verification, restore the bundled files in
`models/` from the checkout and rerun the asset check. If the default port
is busy, add `--server.port 8502` to the launch command, then open the URL that
Streamlit prints.

## Command line

Use a fresh output directory for each run. Quote paths that contain spaces.

```sh
./.venv/bin/python -m footfall.staff "/path/to/overhead clip.mp4" \
  --profile interview --out outputs/first-run
```

The CLI supports explicit orientation corrections such as
`--orientation rot180` and `--orientation mirror`. Use `--help` for the full
list and `--no-video` for a CSV-only run.

| Output | Contents |
| --- | --- |
| `frames.csv` | Zero-based frame index, timing, predicted presence and evidence |
| `staff.csv` | Anonymous track IDs, source-image boxes, person-center XY and marker coordinates |
| `intervals.csv` | Inclusive spans with predicted staff presence |
| `summary.json` | Frame counts, applied settings and processing time |
| `annotated.mp4` | Annotated source orientation with staff IDs and XY |
| `viewing.mp4` | Browser-compatible H.264 copy created by the web app |

XY is measured in original-image pixels from the top-left corner. Green
annotations indicate direct marker evidence. Blue annotations indicate an
inferred identity. A fragmented track can produce more than one ID for a
person. Source footage and generated outputs should stay local.

## Verify and evaluate

```sh
shasum -a 256 -c models/SHA256SUMS
./.venv/bin/python -m pip check
./.venv/bin/python -m unittest discover -s tests -v
./.venv/bin/python -m experiments.robustness_staff --out outputs/controlled-check
./.venv/bin/python -m experiments.persistence_staff --out outputs/continuity-check
```

The two controlled checks generate synthetic fixtures locally. The
`experiments` folder also includes video-property inspection, geometry
transforms, person proposals and scoring utilities for separately supplied
video and references. The package contains the model assets needed for
inference. Provide your own authorized footage to evaluate real performance.
