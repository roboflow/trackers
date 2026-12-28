# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Validate aligned frame inputs before MOT metrics score a sequence.

Purpose: Prevent direct metric calls from silently dropping frames when inputs have different lengths.

Scope: Check that the ground-truth IDs, tracker IDs and similarity matrices have one entry per frame. Each matrix must
match the two ID counts for that frame, including when either count is zero.

Usage: Call the guard before metric-specific early returns or loops. To represent a missed frame, supply the ground-
truth IDs, an empty tracker ID array and a similarity matrix with zero columns.

Outputs: Return normally for valid shapes without changing the inputs.

Failure: Raise ValueError for mismatched frame counts or incorrect matrix shapes. Shape errors identify the first
offending frame.

Used by: The CLEAR, HOTA and Identity metric entry points.
"""

from __future__ import annotations

import numpy as np


def validate_metric_inputs(
    gt_ids: list[np.ndarray], tracker_ids: list[np.ndarray], similarity_scores: list[np.ndarray]
) -> None:
    """Check frame alignment before metric-specific empty-sequence shortcuts."""
    if not (len(gt_ids) == len(tracker_ids) == len(similarity_scores)):
        raise ValueError(
            "gt_ids, tracker_ids and similarity_scores must have the same number of frames, "
            f"got {len(gt_ids)}, {len(tracker_ids)} and {len(similarity_scores)}"
        )

    for frame, (gt, tracked, scores) in enumerate(zip(gt_ids, tracker_ids, similarity_scores)):
        expected = (len(gt), len(tracked))
        if scores.shape != expected:
            raise ValueError(f"similarity_scores[{frame}] must have shape {expected}, got {scores.shape}")
