"""Unit tests for frame sources that don't require a camera."""

import cv2
import numpy as np
import pytest

from human_pose.sources import ImageSource, VideoSource


def test_image_source_yields_single_frame(tmp_path):
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), np.zeros((20, 30, 3), dtype=np.uint8))

    src = ImageSource(str(path))
    frames = list(src)

    assert len(frames) == 1
    assert src.frame_size == (30, 20)  # (width, height)


def test_image_source_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        ImageSource("nope.png")


def test_video_source_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        VideoSource("nope.mp4")


def test_source_is_context_manager(tmp_path):
    path = tmp_path / "img.png"
    cv2.imwrite(str(path), np.zeros((10, 10, 3), dtype=np.uint8))

    with ImageSource(str(path)) as src:
        assert list(src)  # iterable inside the context
