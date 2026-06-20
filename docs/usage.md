# Usage

## Command-line interface

```
python -m human_pose [options]
```

| Option            | Default    | Description                                            |
|-------------------|------------|--------------------------------------------------------|
| `--source`        | `image`    | Input type: `image`, `video`, or `webcam`.             |
| `--input`         | –          | Path to the image/video (required unless `webcam`).    |
| `--device`        | `0`        | Webcam device index (only for `--source webcam`).      |
| `--output`        | `None`     | Save annotated result here (`.png`/`.jpg` or `.avi`).  |
| `--model`         | `coco`     | Model to use: `coco` or `mpi`.                         |
| `--models-dir`    | `models`   | Directory containing the model files.                  |
| `--threshold`     | `0.1`      | Minimum keypoint confidence (0–1).                     |
| `--gpu`           | off        | Use the CUDA backend if OpenCV supports it.            |
| `--labels`        | off        | Draw keypoint name labels on each joint.               |
| `--blank-canvas`  | off        | Draw the skeleton on a black background.               |
| `--no-display`    | off        | Disable the preview window (headless servers).         |
| `--verbose`/`-v`  | off        | Enable debug logging.                                  |

Press **`q`** in the preview window to stop a video/webcam run early.

### Examples

```bash
# Image → saved skeleton on a black canvas, with labels
python -m human_pose --source image --input data/input/1.jpeg \
    --output data/output/1_pose.png --blank-canvas --labels

# Video with the faster MPI model, no preview (headless)
python -m human_pose --source video --input data/input/sample_video.mp4 \
    --output data/output/result.avi --model mpi --no-display

# Webcam on GPU
python -m human_pose --source webcam --gpu
```

## Python API

### Quick start

```python
import cv2
from human_pose import PoseEstimator, PoseVisualizer, get_model

estimator = PoseEstimator(get_model("coco"), models_dir="models", threshold=0.1)
visualizer = PoseVisualizer(show_labels=True)

frame = cv2.imread("data/input/1.jpeg")
keypoints = estimator.estimate(frame)
annotated = visualizer.draw(frame, keypoints, estimator.model)
cv2.imwrite("data/output/1_pose.png", annotated)
```

### Using the pipeline with any source

```python
from human_pose import PoseEstimator, get_model
from human_pose.pipeline import PosePipeline
from human_pose.sources import VideoSource

estimator = PoseEstimator(get_model("mpi"))
pipeline = PosePipeline(estimator)

with VideoSource("data/input/sample_video.mp4") as source:
    pipeline.run(source, output_path="data/output/result.avi", display=False)
```

### Inspecting keypoints

`estimate()` returns a list aligned with the model's keypoint order. Missing
detections are `None`:

```python
for name, kp in zip(estimator.model.keypoint_names, keypoints):
    if kp is not None:
        print(f"{name}: ({kp.x}, {kp.y}) conf={kp.confidence:.2f}")
```
