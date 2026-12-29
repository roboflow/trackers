# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

import numpy as np

from trackers.utils.base_tracklet import BaseTracklet
from trackers.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from trackers.utils.state_representations import (
    BaseStateEstimator,
    XYXYStateEstimator,
)


class ByteTrackTracklet(BaseTracklet):
    """Tracklet for the ByteTrack tracker.

    Holds the Kalman-filter state of one tracked object. By default it uses
    ``XYXYStateEstimator``, so the box is tracked directly in corner coordinates.
    When the tracklet is created, the estimator's measurement noise is scaled by 0.1
    and its process noise by 0.01 (the original ByteTrack tuning). The initial
    observation counts as the first successful consecutive update, every later update
    adds one to ``number_of_successful_consecutive_updates``, and the counter resets to
    0 after a missed frame.

    Args:
        initial_bbox: Initial bounding box ``[x1, y1, x2, y2]``.
        state_estimator_class: State estimator class that wraps the Kalman filter.
            Defaults to ``XYXYStateEstimator``.

    Example:
        >>> import numpy as np
        >>> tracklet = ByteTrackTracklet(np.array([10.0, 20.0, 50.0, 80.0]))
        >>> tracklet.number_of_successful_consecutive_updates
        1
    """

    def __init__(
        self,
        initial_bbox: np.ndarray,
        state_estimator_class: type[BaseStateEstimator] = XYXYStateEstimator,
    ) -> None:
        super().__init__(initial_bbox, state_estimator_class)
        self._configure_noise()
        # Count initial bbox as first successful update (matches original
        # ByteTrackKalmanBoxTracker behavior where hits started at 1)
        self.number_of_successful_consecutive_updates = 1

    def update(self, bbox: np.ndarray) -> None:
        """Update tracklet state with a new bounding-box observation.

        Args:
            bbox: Bounding box `[x1, y1, x2, y2]`.
        """
        self.state_estimator.update(bbox)
        self.mark_updated()

    _batch_update_method = update

    def mark_updated(self) -> None:
        """Reset the miss clocks and count the observation as a consecutive hit."""
        super().mark_updated()
        self.number_of_successful_consecutive_updates += 1

    def mark_missed(self) -> None:
        """End the consecutive-match streak after a frame in which no detection matched.

        The tracker calls this after pruning. ``predict()`` alone can miss it, because a repeated timestamp skips that
        call.
        """
        self.number_of_successful_consecutive_updates = 0

    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next bounding box position and advance missed-frame clock.

        Propagates the Kalman filter and advances `time_since_update`, `age`,
        and the consecutive-update counter. On missed frames (when
        `time_since_update > 0` at call time), resets
        `number_of_successful_consecutive_updates` to 0 so the counter
        reflects only truly consecutive observations.

        Returns:
            Predicted bounding box `[x1, y1, x2, y2]`.
        """
        self.state_estimator.predict(timing.frame_step, timing.frame_rate)

        if self.time_since_update > 0:
            self.number_of_successful_consecutive_updates = 0
        self._advance_miss_clocks(timing)
        return self.state_estimator.state_to_bbox()

    def get_state_bbox(self) -> np.ndarray:
        """Get current bounding box estimate from the filter/state."""
        return self.state_estimator.state_to_bbox()

    def _configure_noise(self) -> None:
        """Configure Kalman filter noise (original ByteTrack tuning)."""
        kf = self.state_estimator.kf
        self.state_estimator.set_kf_covariances(
            measurement_noise=kf.measurement_noise * 0.1,
            process_noise=kf.process_noise * 0.01,
        )
