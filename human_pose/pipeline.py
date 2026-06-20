"""End-to-end orchestration: source -> estimator -> visualizer -> output.

:class:`PosePipeline` wires the building blocks together and runs the
detect-render-display/save loop for any :class:`~human_pose.sources.FrameSource`.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import cv2

from human_pose.estimator import PoseEstimator
from human_pose.sources import FrameSource
from human_pose.visualizer import PoseVisualizer

logger = logging.getLogger(__name__)


class PosePipeline:
    """Runs pose estimation over a frame source and displays/saves results.

    Args:
        estimator: A configured :class:`PoseEstimator`.
        visualizer: A configured :class:`PoseVisualizer`.
        show_fps: Overlay per-frame processing time / FPS on the output.
        blank_canvas: Render the skeleton on a black background instead of the
            original frame.
    """

    def __init__(
        self,
        estimator: PoseEstimator,
        visualizer: Optional[PoseVisualizer] = None,
        show_fps: bool = True,
        blank_canvas: bool = False,
    ) -> None:
        self.estimator = estimator
        self.visualizer = visualizer or PoseVisualizer()
        self.show_fps = show_fps
        self.blank_canvas = blank_canvas

    def process_frame(self, frame):
        """Estimate and render a pose for a single frame.

        Returns:
            The annotated frame (a new array; the input is not mutated).
        """
        start = time.time()
        keypoints = self.estimator.estimate(frame)
        annotated = self.visualizer.draw(
            frame, keypoints, self.estimator.model, blank_canvas=self.blank_canvas
        )
        if self.show_fps:
            self.visualizer.add_fps(annotated, time.time() - start)
        return annotated

    def run(
        self,
        source: FrameSource,
        output_path: Optional[str] = None,
        display: bool = True,
        window_name: str = "Human Pose",
    ) -> int:
        """Process every frame from ``source``.

        Args:
            source: Any :class:`FrameSource` (image, video, or webcam).
            output_path: If given, write the annotated frames here. The
                extension decides the container (``.png``/``.jpg`` for a single
                image source, ``.avi`` for video/webcam).
            display: Show a live preview window. Press ``q`` to stop early.
            window_name: Title of the preview window.

        Returns:
            The number of frames processed.
        """
        writer = None
        frame_count = 0
        try:
            with source:
                for frame in source:
                    annotated = self.process_frame(frame)
                    frame_count += 1

                    if output_path:
                        writer = self._write(
                            annotated, output_path, source, writer
                        )

                    if display:
                        cv2.imshow(window_name, annotated)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            logger.info("Stopped by user (q).")
                            break
        finally:
            if writer is not None:
                writer.release()
            if display:
                cv2.destroyAllWindows()

        logger.info("Processed %d frame(s).", frame_count)
        return frame_count

    def _write(self, frame, output_path: str, source: FrameSource, writer):
        """Persist ``frame`` to ``output_path``, lazily creating a writer."""
        is_image = output_path.lower().endswith((".png", ".jpg", ".jpeg"))
        if is_image:
            cv2.imwrite(output_path, frame)
            return writer

        # Video output: create the writer on the first frame so we can match
        # the actual rendered frame size.
        if writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"XVID")
            writer = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))
            logger.info("Writing output video to %s", output_path)
        writer.write(frame)
        return writer
