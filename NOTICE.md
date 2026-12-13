# Asset provenance and third-party notices

## Person model

`models/object_detection_yolox_2022nov.onnx` is the unmodified YOLOX-S ONNX
distributed by OpenCV Zoo. The model directory credits Sri Siddarth
Chakaravarthy (OpenCV, Google Summer of Code 2022). The underlying YOLOX
project is by Megvii and its contributors. The model is covered by Apache
License 2.0. Its SHA-256 matches the upstream Git LFS object ID and the
validated application snapshot.

[OpenCV Zoo model directory](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_yolox) ·
[Upstream model object](https://github.com/opencv/opencv_zoo/blob/main/models/object_detection_yolox/object_detection_yolox_2022nov.onnx) ·
[YOLOX upstream](https://github.com/Megvii-BaseDetection/YOLOX) ·
[Bundled Apache License 2.0](models/LICENSE-OpenCV-Zoo-YOLOX.txt)

## Marker prototype bank

`models/staff_marker_prototypes.npz` is the evaluated template bank derived
from authorized assessment input. It contains 21 small grayscale marker
patches, 19–25 pixels wide and 13–17 pixels high. The package review inspected
all patches and found marker patterns with local intensity context and no
discernible faces, names or room scenes. Archive inspection found only
numerical arrays, with zero archive or member comment bytes. The assessment
origin still applies. Use this asset for the authorized private evaluation.
Public redistribution requires permission from the assessment rights holder.
The upstream Apache license applies to the ONNX model.

The Python dependencies and playback encoder are installed separately from
their upstream package distributions. Their license materials accompany
those packages. The only bundled binaries are the two model assets above.

[Asset fingerprints](models/SHA256SUMS)
