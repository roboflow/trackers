# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from trackers.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from trackers.utils.state_representations import BaseStateEstimator

# Rounded millisecond timestamps can differ from their real gap by up to
# 1 ms. Allow a separate microsecond for floating-point arithmetic, including
# subtraction of Unix-epoch timestamps. Kalman step tolerances are independent.
_TIMESTAMP_ROUNDING_TOLERANCE_SECONDS = 0.001
_TIMESTAMP_FLOAT_TOLERANCE_SECONDS = 0.000001
_LOST_TRACK_BUDGET_TOLERANCE_SECONDS = _TIMESTAMP_ROUNDING_TOLERANCE_SECONDS + _TIMESTAMP_FLOAT_TOLERANCE_SECONDS


class BaseTracklet(ABC):
    """Abstract base class for all tracker-specific tracklets.

    Provides common interface and attributes for tracklet management.
    """

    def __init__(self, bbox: np.ndarray, state_estimator_class: type[BaseStateEstimator]) -> None:
        self.age = 0
        self.state_estimator: BaseStateEstimator = state_estimator_class(bbox)

        self.tracker_id = -1
        self.time_since_update = 0
        self.time_since_update_seconds: float = 0.0
        self.number_of_successful_consecutive_updates = 0

    @abstractmethod
    def update(self, bbox: np.ndarray) -> None:
        """Update tracklet state with a new bounding-box observation.

        Called only when the track is matched to a detection. Missed frames
        are handled exclusively by `predict()` — `None` is not accepted.

        Args:
            bbox: Bounding box `[x1, y1, x2, y2]`.
        """
        pass

    @staticmethod
    def update_batch(tracklets: Sequence[BaseTracklet], bboxes: Sequence[np.ndarray]) -> None:
        """Apply this frame's observations to a batch of matched tracklets.

        The Kalman filter steps are batched across tracklets, which is where most of the
        per-frame tracking time goes; the per-tracklet bookkeeping (miss clocks, hit
        counters) stays in :meth:`mark_updated`.

        Args:
            tracklets: Tracklets matched to a detection on this frame.
            bboxes: The matching bounding box per tracklet, ``[x1, y1, x2, y2]``.
        """
        if len(tracklets) != len(bboxes):
            raise ValueError("tracklets and bboxes must have the same length")
        if not tracklets:
            return
        # Only tracklet updates explicitly paired with mark_updated can safely bypass update().
        if any(
            getattr(type(tracklet), "_batch_update_method", None) is not type(tracklet).update for tracklet in tracklets
        ):
            for tracklet, bbox in zip(tracklets, bboxes):
                tracklet.update(bbox)
            return
        BaseStateEstimator.update_batch([tracklet.state_estimator for tracklet in tracklets], bboxes)
        for tracklet in tracklets:
            tracklet.mark_updated()

    def mark_updated(self) -> None:
        """Record that this tracklet has just consumed an observation.

        Called right after the state estimator was advanced — by `update` for a single tracklet, or by a batched
        estimator update for many at once. Subclasses extend this to bump their own consecutive-update counter.
        """
        self.time_since_update = 0
        self.time_since_update_seconds = 0.0

    def _advance_miss_clocks(self, timing: PredictTiming) -> None:
        """Advance miss counters by one step.

        When ``elapsed_seconds`` is ``None`` (fixed-rate mode), the seconds counter is reset to zero so stale values
        from a prior timestamp-mode stretch cannot influence later seconds-budget pruning.
        """
        self.time_since_update += 1
        if timing.elapsed_seconds is not None:
            self.time_since_update_seconds += timing.elapsed_seconds
        else:
            self.time_since_update_seconds = 0.0
        self.age += 1

    @staticmethod
    def within_lost_track_budget(
        tracklet: BaseTracklet,
        *,
        maximum_frames_without_update: int,
        maximum_time_without_update: float | None = None,
    ) -> bool:
        """Return whether a tracklet is still within its lost-track budget.

        When ``maximum_time_without_update`` is provided (dynamic-rate mode),
        the check uses ``tracklet.time_since_update_seconds``; otherwise it
        falls back to the frame count ``tracklet.time_since_update``.

        Elapsed seconds are differences of clock readings, so a gap equal to the
        budget lands a hair either side of it. The seconds check therefore allows
        ``_LOST_TRACK_BUDGET_TOLERANCE_SECONDS`` on top of a positive budget;
        without it a track at steady FPS is dropped one frame early for some
        budgets and not others. A zero budget gets no slack, so with
        ``lost_track_buffer=0`` this check fails on the first miss whose timestamp
        advanced. A miss on a repeated timestamp adds no elapsed time and passes it,
        though a tracker can still drop an unconfirmed track by its own rule.

        Args:
            tracklet: The tracklet to evaluate.
            maximum_frames_without_update: Maximum number of frames a track may
                go unmatched before being pruned (used in fixed-rate mode).
            maximum_time_without_update: Maximum wall-clock seconds a track may
                go unmatched before being pruned. ``None`` means no time budget
                is applied and the frame count is used instead.

        Returns:
            ``True`` if the tracklet is within its allowed budget, ``False`` if
            it should be pruned.
        """
        if maximum_time_without_update is not None:
            if maximum_time_without_update <= 0:
                return tracklet.time_since_update_seconds <= maximum_time_without_update
            return (
                tracklet.time_since_update_seconds <= maximum_time_without_update + _LOST_TRACK_BUDGET_TOLERANCE_SECONDS
            )
        return tracklet.time_since_update <= maximum_frames_without_update

    @abstractmethod
    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next bounding box position and advance missed-frame state.

        Propagates the Kalman filter and increments ``time_since_update`` (and
        ``age``) on every call — matched or unmatched.

        Args:
            timing: ``PredictTiming`` carrying ``frame_step`` (Kalman step size
                in frame units) and ``elapsed_seconds`` (wall-clock gap since
                the last update, or ``None`` in fixed-rate mode).

        Returns:
            Predicted bounding box ``[x1, y1, x2, y2]``.
        """
        pass

    @abstractmethod
    def get_state_bbox(self) -> np.ndarray:
        """Get current bounding box estimate from the filter/state."""
        pass
