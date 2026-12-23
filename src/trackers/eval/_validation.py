# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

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
