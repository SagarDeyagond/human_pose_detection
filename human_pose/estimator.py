"""The core pose-estimation engine.

:class:`PoseEstimator` loads a Caffe OpenPose network through OpenCV's DNN
module and turns a single image (BGR ``numpy`` array) into a list of
:class:`Keypoint` objects - one per body part declared by the model.
"""

from __future__ import annotations

import logging
import os
from typing import List, NamedTuple, Optional

import cv2
import numpy as np

from human_pose.config import PoseModel

logger = logging.getLogger(__name__)


class Keypoint(NamedTuple):
    """A single detected body keypoint.

    Attributes:
        x: Horizontal pixel coordinate in the original frame.
        y: Vertical pixel coordinate in the original frame.
        confidence: Network confidence for this detection, in ``[0, 1]``.
    """

    x: int
    y: int
    confidence: float


class PoseEstimator:
    """Detects human body keypoints in an image using a Caffe OpenPose model.

    The network is loaded once at construction time and reused for every call
    to :meth:`estimate`, which keeps per-frame overhead low when processing
    video or webcam streams.

    Args:
        model: The :class:`PoseModel` describing which network to load.
        models_dir: Directory that contains the prototxt/weights files.
        in_size: Square network input resolution (width == height). 368 is
            the value OpenPose was trained with.
        threshold: Minimum confidence for a keypoint to be considered valid.
        use_gpu: If ``True``, request the CUDA backend. Falls back to CPU with
            a warning if OpenCV was not built with CUDA support.
    """

    def __init__(
        self,
        model: PoseModel,
        models_dir: str = "models",
        in_size: int = 368,
        threshold: float = 0.1,
        use_gpu: bool = False,
    ) -> None:
        self.model = model
        self.in_size = in_size
        self.threshold = threshold

        proto_path = os.path.join(models_dir, model.proto_file)
        weights_path = os.path.join(models_dir, model.weights_file)
        self._assert_exists(proto_path)
        self._assert_exists(weights_path)

        logger.info("Loading '%s' model from %s", model.name, models_dir)
        self._net = cv2.dnn.readNetFromCaffe(proto_path, weights_path)

        if use_gpu:
            self._enable_gpu()

    @staticmethod
    def _assert_exists(path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Required model file not found: '{path}'. "
                "Run 'python scripts/download_models.py' or see docs/models.md."
            )

    def _enable_gpu(self) -> None:
        """Try to route inference through CUDA, falling back to CPU."""
        try:
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
            logger.info("CUDA backend enabled for inference.")
        except (cv2.error, AttributeError):
            logger.warning(
                "GPU requested but OpenCV lacks CUDA support; using CPU."
            )

    def estimate(self, frame: np.ndarray) -> List[Optional[Keypoint]]:
        """Detect keypoints in a single BGR frame.

        Args:
            frame: Image as a ``H x W x 3`` BGR ``numpy`` array.

        Returns:
            A list of length ``model.n_points``. Each element is a
            :class:`Keypoint` when the part was detected above ``threshold``,
            or ``None`` otherwise. The index matches the model's keypoint
            ordering.

        Raises:
            ValueError: If ``frame`` is ``None`` or not a valid image array.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError("Cannot estimate pose on an empty frame.")

        frame_height, frame_width = frame.shape[:2]

        # OpenPose expects pixel values scaled to [0, 1] and a square input.
        blob = cv2.dnn.blobFromImage(
            frame,
            scalefactor=1.0 / 255,
            size=(self.in_size, self.in_size),
            mean=(0, 0, 0),
            swapRB=False,
            crop=False,
        )
        self._net.setInput(blob)
        output = self._net.forward()

        # `output` is 1 x (n_points + extras) x H x W. Each of the first
        # n_points channels is a confidence ("heat") map for one body part.
        map_height, map_width = output.shape[2], output.shape[3]

        keypoints: List[Optional[Keypoint]] = []
        for i in range(self.model.n_points):
            prob_map = output[0, i, :, :]
            _, confidence, _, point = cv2.minMaxLoc(prob_map)

            # Scale the heat-map peak back to original frame coordinates.
            x = int((frame_width * point[0]) / map_width)
            y = int((frame_height * point[1]) / map_height)

            if confidence > self.threshold:
                keypoints.append(Keypoint(x, y, float(confidence)))
            else:
                keypoints.append(None)

        return keypoints
