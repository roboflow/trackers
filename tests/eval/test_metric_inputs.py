# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Test frame alignment and similarity shapes at the MOT metric entry points."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from trackers.eval import compute_clear_metrics, compute_hota_metrics, compute_identity_metrics

METRICS = (
    pytest.param(compute_clear_metrics, id="clear"),
    pytest.param(compute_hota_metrics, id="hota"),
    pytest.param(compute_identity_metrics, id="identity"),
)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize(
    "counts",
    [
        pytest.param((2, 1, 1), id="missing-tracker-frame"),
        pytest.param((1, 2, 1), id="extra-tracker-frame"),
        pytest.param((1, 1, 2), id="extra-similarity-frame"),
        pytest.param((1, 1, 0), id="no-similarity-frames"),
        pytest.param((1, 0, 0), id="only-ground-truth"),
        pytest.param((0, 1, 0), id="only-tracker"),
    ],
)
def test_reject_misaligned_frames(metric: Callable, counts: tuple[int, int, int]) -> None:
    """Reject differing frame counts before metric-specific empty cases."""
    gt, tracked, scores = counts
    with pytest.raises(ValueError, match="same number of frames"):
        metric([np.array([1])] * gt, [np.array([7])] * tracked, [np.ones((1, 1))] * scores)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1), id="wrong-columns"),
        pytest.param((2, 1), id="wrong-rows-and-columns"),
        pytest.param((2, 2), id="wrong-rows"),
        pytest.param((1, 2, 1), id="rank-three"),
        pytest.param((2,), id="rank-one"),
    ],
)
def test_reject_incorrect_similarity_shape(metric: Callable, shape: tuple[int, ...]) -> None:
    """Identify the first frame whose similarity matrix does not match its IDs."""
    gt = [np.array([1]), np.array([1])]
    tracked = [np.array([7]), np.array([7, 8])]
    with pytest.raises(ValueError, match=r"similarity_scores\[1\].*\(1, 2\)"):
        metric(gt, tracked, [np.ones((1, 1)), np.ones(shape)])


@pytest.mark.parametrize("metric", METRICS)
def test_validate_similarity_even_without_tracks(metric: Callable) -> None:
    """Reject an incorrect matrix row count when no tracker IDs are present."""
    with pytest.raises(ValueError, match=r"similarity_scores\[0\].*\(1, 0\)"):
        metric([np.array([1])], [np.empty(0, dtype=int)], [np.empty((0, 0))])


def test_explicit_empty_frame_counts_as_miss() -> None:
    """Count a ground-truth detection in an explicit empty prediction frame as a miss."""
    gt = [np.array([1]), np.array([1])]
    tracked = [np.array([7]), np.empty(0, dtype=int)]
    scores = [np.ones((1, 1)), np.empty((1, 0))]
    assert compute_clear_metrics(gt, tracked, scores)["MOTA"] == pytest.approx(0.5)
    assert compute_identity_metrics(gt, tracked, scores)["IDF1"] == pytest.approx(2 / 3)
    assert compute_hota_metrics(gt, tracked, scores)["HOTA"] == pytest.approx(0.5)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize(
    "gt",
    [
        pytest.param([[5], [5]], id="non-contiguous"),
        pytest.param([[0], [], [0]], id="zero-based-with-empty-frame"),
    ],
)
def test_list_ground_truth_matches_arrays(metric: Callable, gt: list[list[int]]) -> None:
    """Ground-truth IDs supplied as Python lists should give the same metrics as integer arrays."""
    tracked = [np.full(len(ids), 7) for ids in gt]
    scores = [np.eye(len(ids)) for ids in gt]
    expected = metric([np.asarray(ids, dtype=int) for ids in gt], tracked, scores)
    actual = metric(gt, [ids if len(ids) else [] for ids in tracked], scores)
    np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("large_ids_in_gt", [True, False], ids=["ground-truth", "tracker"])
def test_empty_frame_preserves_distinct_large_ids(large_ids_in_gt: bool) -> None:
    """An untyped empty frame must not merge adjacent integer IDs in the other frames."""
    large = [np.array([2**53]), np.array([]), np.array([2**53 + 1])]
    constant = [np.array([0]), np.array([]), np.array([0])]
    gt, tracked = (large, constant) if large_ids_in_gt else (constant, large)
    scores = [np.ones((1, 1)), np.empty((0, 0)), np.ones((1, 1))]

    if large_ids_in_gt:
        assert compute_clear_metrics(gt, tracked, scores)["MT"] == 2
    assert compute_identity_metrics(gt, tracked, scores)["IDF1"] == pytest.approx(0.5)
    assert compute_hota_metrics(gt, tracked, scores)["HOTA"] == pytest.approx(np.sqrt(0.5))
