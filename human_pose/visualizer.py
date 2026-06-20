"""Rendering helpers for detected poses.

:class:`PoseVisualizer` draws keypoints and the connecting skeleton on top of
a frame. It is deliberately separate from :class:`~human_pose.estimator.PoseEstimator`
so that detection and rendering can evolve (and be tested) independently.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from human_pose.config import PoseModel
from human_pose.estimator import Keypoint

# BGR colours used throughout the drawing routines.
_COLOR_LINE = (0, 255, 255)   # yellow skeleton bones
_COLOR_JOINT = (0, 0, 255)    # red joints
_COLOR_LABEL = (255, 0, 255)  # magenta index labels


class PoseVisualizer:
    """Draws keypoints and skeletons onto frames.

    Args:
        joint_radius: Radius in pixels of the circle drawn at each joint.
        line_thickness: Thickness in pixels of the skeleton bones.
        show_labels: If ``True``, annotate each joint with its keypoint name.
    """

    def __init__(
        self,
        joint_radius: int = 8,
        line_thickness: int = 3,
        show_labels: bool = False,
    ) -> None:
        self.joint_radius = joint_radius
        self.line_thickness = line_thickness
        self.show_labels = show_labels

    def draw(
        self,
        frame: np.ndarray,
        keypoints: List[Optional[Keypoint]],
        model: PoseModel,
        blank_canvas: bool = False,
    ) -> np.ndarray:
        """Return a copy of ``frame`` with the skeleton drawn on it.

        Args:
            frame: Source BGR image (used for sizing and as the background).
            keypoints: Output of :meth:`PoseEstimator.estimate`.
            model: The model that produced ``keypoints`` (for the pose pairs).
            blank_canvas: If ``True``, draw on a black canvas of the same size
                instead of on top of ``frame``.

        Returns:
            A new image array with the pose rendered. ``frame`` is not mutated.
        """
        canvas = (
            np.zeros_like(frame) if blank_canvas else frame.copy()
        )

        self._draw_skeleton(canvas, keypoints, model.pose_pairs)
        if self.show_labels:
            self._draw_labels(canvas, keypoints, model.keypoint_names)
        return canvas

    def _draw_skeleton(
        self,
        canvas: np.ndarray,
        keypoints: List[Optional[Keypoint]],
        pose_pairs: List[Tuple[int, int]],
    ) -> None:
        for part_a, part_b in pose_pairs:
            kp_a, kp_b = keypoints[part_a], keypoints[part_b]
            if kp_a is None or kp_b is None:
                continue
            pt_a, pt_b = (kp_a.x, kp_a.y), (kp_b.x, kp_b.y)
            cv2.line(canvas, pt_a, pt_b, _COLOR_LINE,
                     self.line_thickness, lineType=cv2.LINE_AA)
            cv2.circle(canvas, pt_a, self.joint_radius, _COLOR_JOINT,
                       thickness=-1, lineType=cv2.FILLED)
            cv2.circle(canvas, pt_b, self.joint_radius, _COLOR_JOINT,
                       thickness=-1, lineType=cv2.FILLED)

    def _draw_labels(
        self,
        canvas: np.ndarray,
        keypoints: List[Optional[Keypoint]],
        names: List[str],
    ) -> None:
        for i, kp in enumerate(keypoints):
            if kp is None:
                continue
            cv2.putText(
                canvas, names[i], (kp.x, kp.y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, _COLOR_LABEL, 2,
                lineType=cv2.LINE_AA,
            )

    @staticmethod
    def add_fps(frame: np.ndarray, elapsed_seconds: float) -> np.ndarray:
        """Overlay processing time / FPS in the top-left corner (in place)."""
        fps = 1.0 / elapsed_seconds if elapsed_seconds > 0 else 0.0
        text = f"{elapsed_seconds:.2f}s ({fps:.1f} FPS)"
        cv2.putText(
            frame, text, (20, 40), cv2.FONT_HERSHEY_COMPLEX, 0.8,
            (255, 50, 0), 2, lineType=cv2.LINE_AA,
        )
        return frame
