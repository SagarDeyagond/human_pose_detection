"""Unit tests for the model configuration registry."""

import pytest

from human_pose.config import (
    COCO_MODEL,
    MODEL_REGISTRY,
    MPI_MODEL,
    PoseModel,
    get_model,
)


def test_registry_contains_both_models():
    assert set(MODEL_REGISTRY) == {"coco", "mpi"}


def test_get_model_is_case_insensitive():
    assert get_model("COCO") is COCO_MODEL
    assert get_model("Mpi") is MPI_MODEL


def test_get_model_unknown_raises():
    with pytest.raises(KeyError):
        get_model("does-not-exist")


@pytest.mark.parametrize("model", [COCO_MODEL, MPI_MODEL])
def test_keypoint_names_match_n_points(model):
    assert len(model.keypoint_names) == model.n_points


@pytest.mark.parametrize("model", [COCO_MODEL, MPI_MODEL])
def test_pose_pairs_reference_valid_indices(model):
    for a, b in model.pose_pairs:
        assert 0 <= a < model.n_points
        assert 0 <= b < model.n_points


def test_inconsistent_model_definition_raises():
    with pytest.raises(ValueError):
        PoseModel(
            name="broken",
            proto_file="x.prototxt",
            weights_file="x.caffemodel",
            n_points=3,
            keypoint_names=["only", "two"],  # mismatch with n_points
        )
