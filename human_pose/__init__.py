"""Human Pose Estimation package.

A small, well-structured OpenCV-DNN wrapper around the Caffe OpenPose models.
It detects human body keypoints in images, video files, or a live webcam
stream and renders the resulting skeleton.

The public API is intentionally tiny:

    >>> from human_pose import PoseEstimator, PoseVisualizer, get_model
    >>> estimator = PoseEstimator(get_model("coco"), models_dir="models")
    >>> import cv2
    >>> frame = cv2.imread("data/input/1.jpeg")
    >>> keypoints = estimator.estimate(frame)
    >>> annotated = PoseVisualizer().draw(frame, keypoints, estimator.model)
"""

from human_pose.config import MODEL_REGISTRY, PoseModel, get_model
from human_pose.estimator import Keypoint, PoseEstimator
from human_pose.visualizer import PoseVisualizer

__version__ = "1.0.0"

__all__ = [
    "PoseModel",
    "MODEL_REGISTRY",
    "get_model",
    "PoseEstimator",
    "Keypoint",
    "PoseVisualizer",
    "__version__",
]
