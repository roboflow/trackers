# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from trackers.eval import compute_clear_metrics, compute_hota_metrics, compute_identity_metrics

METRICS = (compute_clear_metrics, compute_hota_metrics, compute_identity_metrics)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("counts", [(2, 1, 1), (1, 2, 1), (1, 1, 2), (1, 1, 0), (1, 0, 0), (0, 1, 0)])
def test_reject_misaligned_frames(metric: Callable, counts: tuple[int, int, int]) -> None:
    gt, tracked, scores = counts
    with pytest.raises(ValueError, match="same number of frames"):
        metric([np.array([1])] * gt, [np.array([7])] * tracked, [np.ones((1, 1))] * scores)


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (1, 2, 1), (2,)])
def test_reject_incorrect_similarity_shape(metric: Callable, shape: tuple[int, ...]) -> None:
    gt = [np.array([1]), np.array([1])]
    tracked = [np.array([7]), np.array([7, 8])]
    with pytest.raises(ValueError, match=r"similarity_scores\[1\].*\(1, 2\)"):
        metric(gt, tracked, [np.ones((1, 1)), np.ones(shape)])


@pytest.mark.parametrize("metric", METRICS)
def test_validate_similarity_even_without_tracks(metric: Callable) -> None:
    with pytest.raises(ValueError, match=r"similarity_scores\[0\].*\(1, 0\)"):
        metric([np.array([1])], [np.empty(0, dtype=int)], [np.empty((0, 0))])


def test_explicit_empty_frame_counts_as_a_miss() -> None:
    gt = [np.array([1]), np.array([1])]
    tracked = [np.array([7]), np.empty(0, dtype=int)]
    scores = [np.ones((1, 1)), np.empty((1, 0))]
    assert compute_clear_metrics(gt, tracked, scores)["MOTA"] == pytest.approx(0.5)
    assert compute_identity_metrics(gt, tracked, scores)["IDF1"] == pytest.approx(2 / 3)
    assert compute_hota_metrics(gt, tracked, scores)["HOTA"] == pytest.approx(0.5)
