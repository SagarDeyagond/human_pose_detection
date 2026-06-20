"""Unit tests for the pose visualizer (no model weights required)."""

import numpy as np

from human_pose.config import COCO_MODEL
from human_pose.estimator import Keypoint
from human_pose.visualizer import PoseVisualizer


def _blank_frame(h=120, w=160):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_draw_does_not_mutate_input():
    frame = _blank_frame()
    original = frame.copy()
    keypoints = [Keypoint(10, 10, 0.9)] * COCO_MODEL.n_points

    PoseVisualizer().draw(frame, keypoints, COCO_MODEL)

    assert np.array_equal(frame, original)


def test_draw_renders_something_when_points_present():
    frame = _blank_frame()
    keypoints = [Keypoint(80, 60, 0.9)] * COCO_MODEL.n_points

    out = PoseVisualizer().draw(frame, keypoints, COCO_MODEL)

    # At least some pixels should now be coloured (skeleton drawn).
    assert out.sum() > 0


def test_draw_handles_all_missing_keypoints():
    frame = _blank_frame()
    keypoints = [None] * COCO_MODEL.n_points

    out = PoseVisualizer().draw(frame, keypoints, COCO_MODEL)

    # Nothing detected -> nothing drawn.
    assert out.sum() == 0


def test_blank_canvas_returns_same_shape():
    frame = _blank_frame()
    keypoints = [None] * COCO_MODEL.n_points

    out = PoseVisualizer().draw(frame, keypoints, COCO_MODEL, blank_canvas=True)

    assert out.shape == frame.shape
