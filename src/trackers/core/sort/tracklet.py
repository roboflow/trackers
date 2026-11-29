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
    XCYCSRStateEstimator,
    XYXYStateEstimator,
)


class SORTTracklet(BaseTracklet):
    """Tracklet for the SORT tracker.

    Holds the Kalman-filter state of one tracked object. By default it uses
    ``XYXYStateEstimator``, so the box is tracked directly in corner coordinates.
    Kalman noise matrices are configured when the tracklet is created: with
    ``XCYCSRStateEstimator`` they are scaled in the OC-SORT style, and with any other
    estimator fixed diagonal values are used. The initial observation counts as the
    first successful update, and every later update adds one to
    ``number_of_successful_updates``.

    Args:
        initial_bbox: Initial bounding box ``[x1, y1, x2, y2]``.
        state_estimator_class: State estimator class that wraps the Kalman filter.
            Defaults to ``XYXYStateEstimator``.

    Example:
        >>> import numpy as np
        >>> tracklet = SORTTracklet(np.array([10.0, 20.0, 50.0, 80.0]))
        >>> tracklet.number_of_successful_updates
        1
    """

    def __init__(
        self,
        initial_bbox: np.ndarray,
        state_estimator_class: type[BaseStateEstimator] = XYXYStateEstimator,
    ) -> None:
        super().__init__(initial_bbox, state_estimator_class)
        self._configure_noise()
        # SORTKalmanBoxTracker behavior where hits started at 1)
        self.number_of_successful_updates = 1  # SORT doesn't use number_of_successful_consecutive_updates

    def update(self, bbox: np.ndarray) -> None:
        """Update tracklet state with a new bounding-box observation.

        Args:
            bbox: Bounding box `[x1, y1, x2, y2]`.
        """
        self.state_estimator.update(bbox)
        self.mark_updated()

    _batch_update_method = update

    def mark_updated(self) -> None:
        """Reset the miss clocks and count the observation as a successful update."""
        super().mark_updated()
        self.number_of_successful_updates += 1

    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next bounding box position and advance missed-frame clock.

        Propagates the Kalman filter and increments `time_since_update` and
        `age`. Called for every live track each frame regardless of match
        status — unmatched tracks advance their clock automatically here
        without any separate miss notification.

        Returns:
            Predicted bounding box `[x1, y1, x2, y2]`.
        """
        self.state_estimator.predict(timing.frame_step, timing.frame_rate)
        self._advance_miss_clocks(timing)
        return self.state_estimator.state_to_bbox()

    def get_state_bbox(self) -> np.ndarray:
        """Get current bounding box estimate from the filter/state."""
        return self.state_estimator.state_to_bbox()

    def _configure_noise(self) -> None:
        """Configure Kalman filter noise matrices (OC-SORT paper behaviour) and SORT behaviour for XYXY coordinates."""
        kf = self.state_estimator.kf
        measurement_noise = kf.measurement_noise
        state_covariance = kf.state_covariance
        process_noise = kf.process_noise
        if isinstance(self.state_estimator, XCYCSRStateEstimator):
            measurement_noise[2:, 2:] *= 10.0
            state_covariance[4:, 4:] *= 1000.0
            state_covariance *= 10.0
            process_noise[-1, -1] *= 0.01
            process_noise[4:, 4:] *= 0.01
        else:
            process_noise = np.eye(8, dtype=np.float64) * 0.01
            measurement_noise = np.eye(4, dtype=np.float64) * 0.1
            state_covariance = np.eye(8, dtype=np.float64)

        self.state_estimator.set_kf_covariances(
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            state_covariance=state_covariance,
        )
