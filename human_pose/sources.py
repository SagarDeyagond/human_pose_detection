"""Frame sources: a uniform interface over images, videos and webcams.

Every source is an iterable of BGR frames, so the pipeline in
:mod:`human_pose.pipeline` can treat them interchangeably::

    for frame in VideoSource("clip.mp4"):
        ...

Sources are also context managers, ensuring the underlying OpenCV capture is
released even if processing raises.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Iterator, Tuple

import cv2
import numpy as np


class FrameSource(ABC):
    """Abstract base class for anything that yields frames.

    Subclasses implement :meth:`__iter__`. The :meth:`frame_size` property
    reports the ``(width, height)`` of emitted frames so a writer can be
    configured up front.
    """

    @abstractmethod
    def __iter__(self) -> Iterator[np.ndarray]:
        """Yield successive BGR frames."""

    @property
    @abstractmethod
    def frame_size(self) -> Tuple[int, int]:
        """Return the ``(width, height)`` of frames produced by this source."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()

    def release(self) -> None:  # noqa: D401 - default no-op
        """Release any held resources. Overridden where needed."""


class ImageSource(FrameSource):
    """A single still image, exposed as a one-frame iterable.

    Args:
        path: Path to an image file readable by OpenCV.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file exists but cannot be decoded as an image.
    """

    def __init__(self, path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Image not found: '{path}'.")
        self._frame = cv2.imread(path)
        if self._frame is None:
            raise ValueError(f"Could not decode image: '{path}'.")

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self._frame

    @property
    def frame_size(self) -> Tuple[int, int]:
        height, width = self._frame.shape[:2]
        return width, height


class VideoSource(FrameSource):
    """Frames read sequentially from a video file.

    Args:
        path: Path to a video file readable by OpenCV.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        IOError: If the video cannot be opened.
    """

    def __init__(self, path: str) -> None:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Video not found: '{path}'.")
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise IOError(f"Could not open video: '{path}'.")

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            yield frame

    @property
    def frame_size(self) -> Tuple[int, int]:
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def release(self) -> None:
        self._cap.release()


class WebcamSource(FrameSource):
    """Frames captured live from a connected camera.

    Args:
        device: Camera index (``0`` is usually the default webcam).

    Raises:
        IOError: If the camera cannot be opened.
    """

    def __init__(self, device: int = 0) -> None:
        self._cap = cv2.VideoCapture(device)
        if not self._cap.isOpened():
            raise IOError(f"Could not open webcam device {device}.")

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            ok, frame = self._cap.read()
            if not ok:
                break
            yield frame

    @property
    def frame_size(self) -> Tuple[int, int]:
        width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return width, height

    def release(self) -> None:
        self._cap.release()
