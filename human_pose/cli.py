"""Command-line interface for the human pose estimator.

Examples:
    # Annotate a single image and save the result
    python -m human_pose --source image --input data/input/1.jpeg \\
        --output data/output/1_pose.png --model coco

    # Process a video file
    python -m human_pose --source video --input data/input/sample_video.mp4 \\
        --output data/output/result.avi

    # Live webcam (press 'q' to quit)
    python -m human_pose --source webcam --model mpi
"""

from __future__ import annotations

import argparse
import logging
import sys

from human_pose.config import MODEL_REGISTRY, get_model
from human_pose.estimator import PoseEstimator
from human_pose.pipeline import PosePipeline
from human_pose.sources import ImageSource, VideoSource, WebcamSource
from human_pose.visualizer import PoseVisualizer


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        prog="human_pose",
        description="Human pose estimation using OpenPose Caffe models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source", choices=["image", "video", "webcam"], default="image",
        help="Type of input to process.",
    )
    parser.add_argument(
        "--input", help="Path to the input image or video (not used for webcam).",
    )
    parser.add_argument(
        "--device", type=int, default=0,
        help="Webcam device index (only for --source webcam).",
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to save the annotated result.",
    )
    parser.add_argument(
        "--model", choices=sorted(MODEL_REGISTRY), default="coco",
        help="Which pre-trained model to use.",
    )
    parser.add_argument(
        "--models-dir", default="models",
        help="Directory containing the .prototxt and .caffemodel files.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.1,
        help="Minimum keypoint confidence (0-1).",
    )
    parser.add_argument(
        "--gpu", action="store_true",
        help="Use the CUDA backend if available.",
    )
    parser.add_argument(
        "--labels", action="store_true",
        help="Draw keypoint name labels on each joint.",
    )
    parser.add_argument(
        "--blank-canvas", action="store_true",
        help="Render the skeleton on a black background.",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Do not open a preview window (useful on headless machines).",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging.",
    )
    return parser


def _make_source(args: argparse.Namespace):
    """Instantiate the appropriate FrameSource from parsed args."""
    if args.source == "webcam":
        return WebcamSource(device=args.device)
    if not args.input:
        raise SystemExit(f"--input is required for --source {args.source}.")
    if args.source == "image":
        return ImageSource(args.input)
    return VideoSource(args.input)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    try:
        estimator = PoseEstimator(
            model=get_model(args.model),
            models_dir=args.models_dir,
            threshold=args.threshold,
            use_gpu=args.gpu,
        )
        visualizer = PoseVisualizer(show_labels=args.labels)
        pipeline = PosePipeline(
            estimator, visualizer, blank_canvas=args.blank_canvas
        )
        source = _make_source(args)
        pipeline.run(
            source, output_path=args.output, display=not args.no_display
        )
    except (FileNotFoundError, IOError, ValueError, KeyError) as exc:
        logging.error("%s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
