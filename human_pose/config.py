"""Model definitions for the supported OpenPose Caffe networks.

Each :class:`PoseModel` bundles everything that distinguishes one pre-trained
network from another: the prototxt/weights filenames, the number of body
keypoints it predicts, the human-readable name of every keypoint, and the
"pose pairs" (the bones that connect keypoints when drawing a skeleton).

Two models are shipped:

* ``coco`` - 18 keypoints, ``pose_iter_440000.caffemodel``. More accurate.
* ``mpi``  - 15 keypoints, ``pose_iter_160000.caffemodel`` (faster 4-stage
  network). Faster, slightly less accurate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class PoseModel:
    """Immutable description of a single pre-trained pose network.

    Attributes:
        name: Short identifier used on the command line (e.g. ``"coco"``).
        proto_file: Caffe ``.prototxt`` network definition filename.
        weights_file: Caffe ``.caffemodel`` trained-weights filename.
        n_points: Number of keypoints the network outputs.
        keypoint_names: Human-readable label for each keypoint index.
        pose_pairs: Index pairs that should be connected to form the skeleton.
    """

    name: str
    proto_file: str
    weights_file: str
    n_points: int
    keypoint_names: List[str]
    pose_pairs: List[Tuple[int, int]] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Fail fast on inconsistent definitions rather than producing
        # confusing index errors deep inside OpenCV later on.
        if len(self.keypoint_names) != self.n_points:
            raise ValueError(
                f"Model '{self.name}' declares n_points={self.n_points} but "
                f"provides {len(self.keypoint_names)} keypoint names."
            )


# --- COCO: 18 keypoints --------------------------------------------------- #
COCO_MODEL = PoseModel(
    name="coco",
    proto_file="pose_deploy_linevec.prototxt",
    weights_file="pose_iter_440000.caffemodel",
    n_points=18,
    keypoint_names=[
        "Nose", "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder",
        "LElbow", "LWrist", "RHip", "RKnee", "RAnkle", "LHip", "LKnee",
        "LAnkle", "REye", "LEye", "REar", "LEar",
    ],
    pose_pairs=[
        (1, 0), (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8),
        (8, 9), (9, 10), (1, 11), (11, 12), (12, 13), (0, 14), (0, 15),
        (14, 16), (15, 17),
    ],
)

# --- MPI: 15 keypoints (faster 4-stage network) --------------------------- #
MPI_MODEL = PoseModel(
    name="mpi",
    proto_file="pose_deploy_linevec_faster_4_stages.prototxt",
    weights_file="pose_iter_160000.caffemodel",
    n_points=15,
    keypoint_names=[
        "Head", "Neck", "RShoulder", "RElbow", "RWrist", "LShoulder",
        "LElbow", "LWrist", "RHip", "RKnee", "RAnkle", "LHip", "LKnee",
        "LAnkle", "Chest",
    ],
    pose_pairs=[
        (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 14),
        (14, 8), (8, 9), (9, 10), (14, 11), (11, 12), (12, 13),
    ],
)


#: Registry of all models keyed by their short name.
MODEL_REGISTRY: Dict[str, PoseModel] = {
    COCO_MODEL.name: COCO_MODEL,
    MPI_MODEL.name: MPI_MODEL,
}


def get_model(name: str) -> PoseModel:
    """Return the :class:`PoseModel` registered under ``name``.

    Args:
        name: Model identifier, case-insensitive (e.g. ``"coco"``, ``"MPI"``).

    Returns:
        The matching :class:`PoseModel`.

    Raises:
        KeyError: If no model is registered under ``name``.
    """
    key = name.lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY))
        raise KeyError(f"Unknown model '{name}'. Available models: {available}.")
    return MODEL_REGISTRY[key]
