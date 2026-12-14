# Staff Presence Analysis

A local computer vision application for identifying staff in overhead video using a designated black-and-white name tag. It combines a pretrained person detector, classical image processing and temporal tracking to report **which frames contain staff and where they are located**, including periods of temporary marker concealment.

[Quick start](#quick-start) · [Methodology](#technical-methodology) · [Evaluation](#evaluation) · [Assumptions and limitations](#assumptions-and-limitations)

## Quick start

Install Python 3.11 and Git. Choose the commands for your operating system.

### Windows (PowerShell)

```powershell
git clone https://github.com/jheeeenn/footfall-cam-candidate-evaluation-test.git
cd footfall-cam-candidate-evaluation-test
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe -m local_demo.assets
.\.venv\Scripts\python.exe -m streamlit run app.py
```

These commands use the virtual environment interpreter directly; no PowerShell activation or execution-policy change is required.

### macOS / Linux


```sh
git clone https://github.com/jheeeenn/footfall-cam-candidate-evaluation-test.git
cd footfall-cam-candidate-evaluation-test
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements-ui.txt
./.venv/bin/python -m local_demo.assets
./.venv/bin/python -m streamlit run app.py
```

Both validated model assets are bundled. The asset check verifies their SHA-256 fingerprints and loads them. After dependency installation, inference runs locally without API keys, cloud services or per-video retraining.

Open [http://127.0.0.1:8501](http://127.0.0.1:8501), select a video, choose **Recommended** and **Automatic (recommended)** orientation, then select **Run analysis**. For files over the 500 MB browser upload limit, use **Local path**. The application displays progress, supports cancellation, and provides annotated playback, a presence timeline, detected intervals, XY tables and downloadable results.

In VS Code, open the repository folder and use **Python: Select Interpreter** to select `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS/Linux. The bundled **Staff Presence Analysis** launch configuration uses the Python Debugger extension.

Platform validation: the application was tested end to end on Apple Silicon macOS. Windows and Linux commands are provided for compatibility, but those platforms have not been independently validated.

## Target marker

The designated tag resembles piano keys: a black horizontal bar with three downward prongs on a light background. Staff identification depends on this specific visual pattern, not facial recognition, clothing color or a person's name.

![Schematic of the target marker and all 21 actual grayscale prototype patches](docs/marker-prototypes.svg)

*Left: simplified drawing of the required tag. Right: all 21 grayscale patches from the bundled prototype bank, enlarged 3× without changing their pixel values. The patches contain variations in contrast, scale, angle and local appearance; their dimensions include surrounding context.*

The bank was prepared once from the supplied assessment recording. Each prototype generates five variants (original, two scales and two rotations), producing 105 templates. The same fixed bank is reused at inference time.

## System architecture

```mermaid
flowchart TD
    A["Video input"] --> B["Orientation scouting and frame decoding"]
    B --> C["YOLOX-S person detection"]
    B --> D["MOG2 foreground segmentation"]
    C --> E["Body tracking and data association"]
    D --> E
    D --> F["Parallel motion-only tracker"]
    E --> G["Native-resolution marker matching"]
    F --> G
    G --> H["Offline staff confirmation and branch fusion"]
    H --> I["Identity persistence and temporal recovery"]
    I --> J["Map coordinates back to source image"]
    J --> K["Frame presence, XY, intervals and annotated video"]
    K --> L["Streamlit results and exports"]
```

The pipeline separates three tasks: locating a person, tracking that person across frames and establishing whether the track belongs to staff. The frame scan collects body observations and marker candidates; a subsequent offline pass classifies and reconciles tracks before rendering results.

## Technical methodology

### 1. Video orientation and adaptive scanning

A preliminary scout samples up to 28 frames, obtains person proposals from four rotated views and tests marker evidence across eight global rotations/reflections. It selects a correction only when the evidence is sufficiently distinct and convincing; otherwise it retains the recorded orientation.

The Recommended profile schedules person detection and marker searches at a target cadence of 12.5 opportunities per second, bounded by the input frame rate. Tracking updates on every decoded frame. This avoids tying marker-confirmation opportunities to a fixed frame stride at different FPS. The output video and coordinates always preserve the original recording geometry.

### 2. Hybrid person detection

- **YOLOX-S:** a pretrained COCO person detector loaded through OpenCV DNN from the bundled ONNX model. In the normalized working view, inference uses the 0° and 180° views, remaps boxes and suppresses duplicates using non-maximum suppression.
- **MOG2:** adaptive background subtraction identifies moving foreground regions using morphological filtering and connected components. It can support missed detector observations and a separate motion-only tracking branch. Foreground regions are proposals, not proof that a person is staff.

The two approaches complement each other: the neural detector can locate stationary people, while motion evidence can recover observations missed in the overhead perspective.

### 3. Person tracking and data association

The custom anonymous body tracker estimates the next position of each active track from motion history and sparse pyramidal Lucas–Kanade optical flow. Feature points are sampled inside the body box, tracked forward and backward, and filtered for round-trip consistency. Reliable point displacements produce a robust median translation.

New person detections are associated with predicted boxes using a gated cost based on center distance, intersection-over-union (IoU) and area consistency. Greedy one-to-one assignment, short coast limits and ambiguity handling reduce incorrect transfers when people cross. A parallel foreground tracker supplies additional motion evidence.

This is a custom tracking-by-detection approach rather than an off-the-shelf re-identification model. A track ID is an anonymous trajectory, not a guaranteed unique person across disconnected appearances.

### 4. Marker recognition and staff confirmation

Marker candidates are searched at native resolution inside body regions with normalized cross-correlation (`cv2.TM_CCOEFF_NORMED`). Local contrast and high-pass shape verification help reject look-alike edges. Overlapping search regions share correlation maps while each body retains its own candidates.

Staff confirmation requires multiple compatible marker hits on the same association segment, including a strong anchor and consistent relative marker position. The evidence must agree with body movement or satisfy stricter stationary checks. This reduces the risk of assigning staff identity from an isolated high-scoring patch.

### 5. Evidence fusion and identity persistence

Once marker evidence establishes staff identity, the system maintains it only along supported body trajectories. Offline classification combines the person and motion branches, reconciles duplicate claims, reconnects compatible fragments and extends confirmed tracks through corroborated detector and foreground observations.

Bounded backward recovery uses earlier body observations to recover approaches before the marker became recognizable. Local appearance matching can help resume a previously observed stationary body after a brief exposure interruption. Ambiguous associations or unsupported gaps are not treated as indefinitely confirmed identity.

```mermaid
flowchart LR
    A["Anonymous body track"] --> B["Repeated verified marker hits"]
    B --> C["Confirmed staff identity"]
    C --> D{"Marker visible?"}
    D -->|Yes| E["Direct marker evidence"]
    D -->|No| F{"Body continuity supported?"}
    F -->|Yes| G["Inferred staff presence"]
    F -->|No| H["Withhold unsupported claim / XY"]
```

This distinction allows a staff member to remain identified during marker concealment or a clothing change without requiring continuous marker visibility.

### 6. Frame-level predictions and localization

For each frame, the system reports direct marker evidence, inferred presence, unresolved identity or no accepted staff claim. Green boxes represent direct marker evidence; blue boxes represent inferred identity.

For each accepted staff observation, XY is the center of the person bounding box:

```text
X = (x_min + x_max) / 2
Y = (y_min + y_max) / 2
```

Coordinates are mapped back into original-image pixels, with (0, 0) at the top-left. Marker coordinates are exported separately when direct evidence is available. No floor-plane or 3D calibration is assumed.

## Evaluation

The final Recommended profile was evaluated on the supplied 1,341-frame recording (960 × 720, 25 FPS, 53.64 seconds). It predicted staff presence in 1,001 frames, maintaining one confirmed track ID with two presence intervals.

| Metric | Result |
| --- | ---: |
| Recall on manually verified positive frames | **97.1% (1,001/1,031)** |
| Reference centers matched within 50 pixels | **78/79** |
| Median XY error among returned reference centers | 11.8 px |
| False-positive frames in a verified occupied negative crop | 0/337 |
| End-to-end engine throughput (Apple Silicon Mac, isolated run) | 6.82 FPS |
| Engine wall time, including annotated MP4 rendering | 196.52 s |

| Frame evidence | Count |
| --- | ---: |
| Direct marker | 108 |
| Inferred staff presence | 893 |
| Unresolved | 4 |
| No accepted staff claim | 336 |
| Total | 1,341 |

```mermaid
pie showData
    title Frame evidence — supplied recording
    "Direct marker" : 108
    "Inferred presence" : 893
    "Unresolved" : 4
    "No staff claim" : 336
```

Detected intervals (zero-based, inclusive): **336–1299** and **1304–1340**. Four frames during a brief exposure interruption are unresolved.

### Robustness checks

Controlled derivatives of the same recording were used to test orientation, frame rate and continuity. The final profile preserves the original result while improving several challenging cases.

| Test condition | Earlier baseline recall | Final recall |
| --- | ---: | ---: |
| 90° rotation | 17.9% | 97.1% |
| 180° rotation | 63.5% | 97.1% |
| 12.5 FPS | 54.8% | 89.1% |
| 8.33 FPS | 21.2% | 89.8% |
| Seeded marker-concealment cut | 21.4% | 99.0% (305/308) |

These are known-positive frame recall values, not overall accuracy. The original whole-frame reference contains 1,031 verified positives and 310 unknown frames, with no verified whole-frame negatives. The negative crop is scored separately. The prototype bank and transformed tests share the supplied source; they are not an independent-camera test set.

## Assumptions and limitations

**Assumptions**

- Staff wear the designated marker; the same marker pattern is not intentionally worn by unrelated people.
- The marker is sufficiently resolved and visible at some point to establish identity. Temporary concealment can be handled when the person remains trackable.
- The camera is predominantly fixed with a consistent global orientation throughout a clip.
- The task is offline video analysis; future observations may support earlier frame decisions. XY denotes the person-box center in source pixels rather than physical floor coordinates.

**Limitations**

- Small or blurred markers, large local marker-angle changes, poor illumination and prolonged or ambiguous occlusion can cause misses or incorrect associations.
- Without initial or subsequent marker evidence, a concealed wearer cannot reliably be identified solely from appearance.
- Orientation scouting can be ambiguous in short or weak-evidence clips; the CLI provides explicit corrections when needed.
- Track fragmentation and incorrect extra associations remain possible, especially in crowded scenes. Independent-camera generalization and overall precision have not been established.

## Command line

Use a fresh output directory for each run. Quote paths containing spaces.

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m footfall.staff "C:\path\to\overhead clip.mp4" --profile interview --out outputs/first-run
```

**macOS / Linux:**

```sh
./.venv/bin/python -m footfall.staff "/path/to/overhead clip.mp4" \
  --profile interview --out outputs/first-run
```

The GUI's Recommended profile corresponds to CLI `interview`; Standard corresponds to `baseline`. Use `--orientation native` to bypass scouting, or an explicit correction such as `--orientation rot180` or `--orientation mirror`. Use `--no-video` for CSV-only output and `--help` for all options.

The default analysis is offline. An optional `--mode causal` limits classification to evidence available by that frame and uses a fixed orientation; it is still a batch application, not a real-time streaming system.

### Output files

UI runs are stored in `outputs/ui/runs/`.

| File | Contents |
| --- | --- |
| `frames.csv` | Zero-based frame index, timing, predicted presence and evidence |
| `staff.csv` | Anonymous IDs, source-image boxes, person-center XY, location provenance and direct marker coordinates |
| `intervals.csv` | Inclusive spans with predicted staff presence |
| `summary.json` | Counts, applied settings and processing time |
| `annotated.mp4` | Source-oriented annotated video with staff IDs and XY |
| `viewing.mp4` | Browser-compatible H.264 copy created by the web application |

## Project structure

| Module | Responsibility |
| --- | --- |
| [`footfall/staff.py`](footfall/staff.py) | CLI entry point, scan orchestration, classification and export |
| [`footfall/people.py`](footfall/people.py), [`foreground.py`](footfall/foreground.py) | YOLOX-S and MOG2 proposals, prototype preparation |
| [`footfall/tracking.py`](footfall/tracking.py) | Optical flow, body tracking and data association |
| [`footfall/staff_evidence.py`](footfall/staff_evidence.py) | Marker search, ownership and temporal confirmation |
| [`footfall/fusion.py`](footfall/fusion.py), [`association.py`](footfall/association.py) | Branch reconciliation, gap bridging and track repair |
| [`footfall/persistence.py`](footfall/persistence.py), [`backward.py`](footfall/backward.py), [`stationary.py`](footfall/stationary.py) | Supported identity continuation and recovery |
| [`footfall/orientation.py`](footfall/orientation.py), [`video.py`](footfall/video.py) | Orientation scout, geometry and decoding |
| [`app.py`](app.py), [`local_demo/`](local_demo/) | Local UI, asset verification, job supervision and presentation |
| [`models/`](models/) | Validated YOLOX-S ONNX and grayscale prototype bank |
| [`tests/`](tests/), [`experiments/`](experiments/) | Regression tests and controlled evaluation utilities |

## Verify and evaluate

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -m local_demo.assets
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m experiments.robustness_staff --out outputs/controlled-check
.\.venv\Scripts\python.exe -m experiments.persistence_staff --out outputs/continuity-check
```

**macOS / Linux:**

```sh
shasum -a 256 -c models/SHA256SUMS
./.venv/bin/python -m pip check
./.venv/bin/python -m unittest discover -s tests -v
./.venv/bin/python -m experiments.robustness_staff --out outputs/controlled-check
./.venv/bin/python -m experiments.persistence_staff --out outputs/continuity-check
```

The controlled checks generate synthetic fixtures locally. Use authorized footage and appropriate reference annotations for further evaluation. Original assessment footage, reference annotations and generated outputs are not distributed in this repository.

If an asset fails verification, restore the bundled file from the checkout and rerun the asset check. If port 8501 is busy, launch Streamlit with `--server.port 8502`.

## Attribution

The implementation uses Python, OpenCV, NumPy, the pretrained OpenCV Zoo YOLOX-S ONNX model and Streamlit. See [model provenance and third-party notices](NOTICE.md) and [asset fingerprints](models/SHA256SUMS).
