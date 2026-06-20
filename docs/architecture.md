# Architecture

The package is organized around a small set of single-responsibility classes.
Detection, drawing, and input handling are decoupled so each can be tested and
changed independently.

## Components

| Module          | Class / API                         | Responsibility                                              |
|-----------------|-------------------------------------|-------------------------------------------------------------|
| `config.py`     | `PoseModel`, `get_model`            | Immutable description of each network (files, keypoints, skeleton pairs). |
| `estimator.py`  | `PoseEstimator`, `Keypoint`         | Load a Caffe model and turn a frame into keypoints.         |
| `visualizer.py` | `PoseVisualizer`                    | Render keypoints / skeleton onto a frame.                   |
| `sources.py`    | `FrameSource` + image/video/webcam  | Provide frames through one uniform, iterable interface.     |
| `pipeline.py`   | `PosePipeline`                      | Orchestrate source → estimate → draw → display/save.        |
| `cli.py`        | `main`                              | Parse arguments and wire everything together.              |

## Data flow

```
            ┌──────────────┐
 input ───▶ │ FrameSource  │ ── frame (HxWx3 BGR) ─┐
            └──────────────┘                       │
                                                   ▼
                                          ┌─────────────────┐
                                          │  PoseEstimator  │
                                          │  .estimate()    │
                                          └─────────────────┘
                                                   │ List[Keypoint | None]
                                                   ▼
                                          ┌─────────────────┐
                                          │ PoseVisualizer  │
                                          │  .draw()        │
                                          └─────────────────┘
                                                   │ annotated frame
                                                   ▼
                                       display window  /  VideoWriter / imwrite
```

`PosePipeline.run()` drives this loop for every frame, handling the live
preview window and lazily creating an output writer when `--output` is given.

## Design choices

- **`PoseModel` is a frozen dataclass.** Model differences (file names, point
  count, skeleton topology) are pure data, validated once at construction.
- **`Keypoint` is a `NamedTuple`.** Lightweight, immutable, self-documenting
  (`kp.x`, `kp.y`, `kp.confidence`) and still tuple-compatible.
- **`FrameSource` is an abstract base class** so images, videos, and webcams
  are interchangeable; it is also a context manager so captures are always
  released.
- **Separation of estimate vs. draw** keeps inference free of any rendering
  concerns and makes both halves unit-testable in isolation.

## Notes from the refactor

The original code was a set of standalone scripts (`humanPoseCaffe*.py`,
`humanPoseSkeleton.py`, …) with hardcoded Windows paths, duplicated inference
loops, and a few bugs (e.g. a webcam script referencing `frame` before it was
read, and a video script with a missing `POSE_PAIRS` definition). All of that
logic is now consolidated into the single, parameterized pipeline above.
