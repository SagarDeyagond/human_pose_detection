# Human Pose Estimation

Detect human body keypoints and render the skeleton in **images**, **video
files**, or a **live webcam** stream using the pre-trained
[OpenPose](https://github.com/CMU-Perceptual-Computing-Lab/openpose) Caffe
models, run through OpenCV's DNN module.

This project was refactored from a set of one-off scripts into a clean,
installable, object-oriented Python package.

---

## Features

- 🎯 Two pre-trained models: **COCO** (18 keypoints) and **MPI** (15 keypoints).
- 🖼️ Unified handling of **image**, **video**, and **webcam** inputs.
- 🧱 Clean OOP design — detection, rendering, and I/O are decoupled and
  independently testable.
- 💾 Optional output to image/video files, with a live preview window.
- ⚙️ Simple CLI plus a small, documented Python API.
- ✅ Unit tests that run without the large model weights.

## Project structure

```
.
├── human_pose/            # The installable package
│   ├── __init__.py        # Public API
│   ├── config.py          # PoseModel definitions + registry (COCO / MPI)
│   ├── estimator.py       # PoseEstimator + Keypoint (core inference)
│   ├── visualizer.py      # PoseVisualizer (drawing)
│   ├── sources.py         # ImageSource / VideoSource / WebcamSource
│   ├── pipeline.py        # PosePipeline (orchestration)
│   ├── cli.py             # argparse command-line interface
│   └── __main__.py        # `python -m human_pose`
├── scripts/
│   └── download_models.py # Fetch the .caffemodel weights
├── models/                # Prototxt files (committed) + weights (downloaded)
├── data/
│   ├── input/             # Sample inputs
│   └── output/            # Generated results (git-ignored)
├── docs/                  # Architecture, model, and usage docs
├── tests/                 # pytest unit tests
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Installation

```bash
# 1. (Recommended) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install the package and its dependencies
pip install -e .

# 3. Download the model weights (~400 MB total). The .prototxt files are
#    already in models/; this fetches the .caffemodel weights.
python scripts/download_models.py
```

See [docs/models.md](docs/models.md) for details on the model files.

## Usage

### Command line

```bash
# Annotate a single image
python -m human_pose --source image \
    --input data/input/1.jpeg \
    --output data/output/1_pose.png --model coco

# Process a video file
python -m human_pose --source video \
    --input data/input/sample_video.mp4 \
    --output data/output/result.avi

# Live webcam (press 'q' to quit)
python -m human_pose --source webcam --model mpi
```

After `pip install -e .` you can also use the `human-pose` console script
instead of `python -m human_pose`.

Run `python -m human_pose --help` for all options (threshold, GPU, labels,
blank canvas, headless mode, …).

### Python API

```python
import cv2
from human_pose import PoseEstimator, PoseVisualizer, get_model

estimator = PoseEstimator(get_model("coco"), models_dir="models")
visualizer = PoseVisualizer(show_labels=True)

frame = cv2.imread("data/input/1.jpeg")
keypoints = estimator.estimate(frame)          # list of Keypoint | None
annotated = visualizer.draw(frame, keypoints, estimator.model)

cv2.imwrite("data/output/1_pose.png", annotated)
```

## Testing

```bash
pip install -e ".[dev]"
pytest
```

The included tests cover the configuration registry, the visualizer, and the
frame sources, and do **not** require the large model weights.

## Documentation

- [docs/usage.md](docs/usage.md) — detailed CLI/API usage.
- [docs/models.md](docs/models.md) — model files and how to obtain them.
- [docs/architecture.md](docs/architecture.md) — design and data flow.

## License

Released under the [MIT License](LICENSE). The OpenPose models carry their own
[license terms](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/LICENSE)
(non-commercial / research use); review them before commercial deployment.
