# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence

import numpy as np

from trackers.core.ocsort.utils import _motion_direction
from trackers.utils.base_tracklet import BaseTracklet
from trackers.utils.cmc import CMC, _warp_kalman_states
from trackers.utils.converters import (
    xyxy_to_xcycsr,
)
from trackers.utils.iou import _promote_boxes
from trackers.utils.predict_timing import FIXED_RATE_TIMING, PredictTiming
from trackers.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
    XCYCWHStateEstimator,
    XYXYStateEstimator,
)

#: Output norms at or below this are treated as zero when rescaling warped directions.
_DIRECTION_EPS = 1e-12

# Sparse timestamps may imply many nominal frames inside the lost-track budget.
_MAX_SPARSE_REPLAY_STEPS = 120
# Timestamps carry rounding noise, so a gap this close to half a frame counts as a half and rounds up.
_HALF_FRAME_TOLERANCE = 1e-3


def _rotate_directions(directions: np.ndarray, rot_mtx: np.ndarray) -> np.ndarray:
    """Map OC-SORT direction vectors through the linear part of a camera-motion transform.

    Directions are stored ``[dy, dx]`` (see ``OCSORTTracklet._compute_velocity``). Each
    one is mapped as an ``(x, y)`` vector by ``rot_mtx`` and rescaled to its original
    norm, so a unit direction stays unit under rotation, zoom or shear, and an identity
    linear part (pure translation) returns it unchanged, bit for bit. Zero vectors stay
    zero.

    Args:
        directions: ``(N, 2)`` direction vectors ``[dy, dx]``.
        rot_mtx: 2x2 linear part of the affine transform.

    Returns:
        ``(N, 2)`` transformed direction vectors ``[dy, dx]``.

    Examples:
        >>> import numpy as np
        >>> rot_90 = np.array([[0.0, -1.0], [1.0, 0.0]])
        >>> _rotate_directions(np.array([[0.0, 1.0]]), rot_90).tolist()  # +x becomes +y
        [[1.0, 0.0]]
    """
    dy = directions[:, 0]
    dx = directions[:, 1]
    # Element-wise rather than a matmul, so each row's result does not depend on how
    # many rows are transformed together.
    new_dx = rot_mtx[0, 0] * dx + rot_mtx[0, 1] * dy
    new_dy = rot_mtx[1, 0] * dx + rot_mtx[1, 1] * dy
    norm_in = np.sqrt(dx * dx + dy * dy)
    norm_out = np.sqrt(new_dx * new_dx + new_dy * new_dy)
    scale = np.divide(norm_in, norm_out, out=np.zeros_like(norm_out), where=norm_out > _DIRECTION_EPS)
    return np.stack([new_dy * scale, new_dx * scale], axis=1)


def _warp_observation_boxes(
    boxes: np.ndarray,
    rot_mtx: np.ndarray,
    translation: np.ndarray,
    *,
    corner_wise: bool,
) -> np.ndarray:
    """Warp stored ``xyxy`` observations with the same model CMC applies to the Kalman state.

    ``CMC.apply_batch`` moves only the centre of centre-based states (``XCYCSR``,
    ``XCYCWH``) and keeps their size terms, while ``XYXY`` states are warped
    corner-wise into the enclosing axis-aligned box. Observations follow the same
    model, so OCR, ORU and the direction term never compare boxes warped two
    different ways (an enclosing box would also grow under every small rotation).

    Args:
        boxes: ``(N, 4)`` boxes ``[x1, y1, x2, y2]``.
        rot_mtx: 2x2 linear part of the affine transform.
        translation: 2-element translation of the affine transform.
        corner_wise: ``True`` for ``XYXY`` states (enclosing box of the warped
            corners); ``False`` to move each box by its centre's displacement and
            keep width and height (box size is not scale-compensated).

    Returns:
        ``(N, 4)`` warped boxes ``[x1, y1, x2, y2]``.

    Examples:
        >>> import numpy as np
        >>> rot_90 = np.array([[0.0, -1.0], [1.0, 0.0]])
        >>> box = np.array([[0.0, 0.0, 2.0, 4.0]])
        >>> _warp_observation_boxes(box, rot_90, np.zeros(2), corner_wise=False).tolist()
        [[-3.0, -1.0, -1.0, 3.0]]
        >>> _warp_observation_boxes(box, rot_90, np.zeros(2), corner_wise=True).tolist()
        [[-4.0, 0.0, 0.0, 2.0]]
    """
    if corner_wise:
        return np.stack(
            CMC.warp_xyxy_corners(boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3], rot_mtx, translation),
            axis=1,
        )
    centre_x = (boxes[:, 0] + boxes[:, 2]) / 2.0
    centre_y = (boxes[:, 1] + boxes[:, 3]) / 2.0
    # Displacement (R - I) c + t of each centre, element-wise so that an identity linear
    # part shifts by exactly ``translation`` and rows do not depend on batch size.
    shift_x = (rot_mtx[0, 0] - 1.0) * centre_x + rot_mtx[0, 1] * centre_y + translation[0]
    shift_y = rot_mtx[1, 0] * centre_x + (rot_mtx[1, 1] - 1.0) * centre_y + translation[1]
    return boxes + np.stack([shift_x, shift_y, shift_x, shift_y], axis=1)


def _warp_velocities(tracklets: Sequence[OCSORTTracklet], rot_mtx: np.ndarray) -> None:
    """Rotate the stored direction ``velocity`` of every tracklet that has one, batched per dtype.

    ``_rotate_directions`` computes the input norm in the input dtype, so a ``float32``
    direction (from ``float32`` detection boxes) stacked with ``float64`` ones would be
    promoted and rounded differently than when rotated on its own. Grouping by dtype
    keeps every row bit-identical to a per-tracklet call.

    Args:
        tracklets: Tracklets whose ``velocity`` is rotated in place (``None`` is skipped).
        rot_mtx: 2x2 linear part of the affine transform.
    """
    groups: dict[np.dtype, tuple[list[OCSORTTracklet], list[np.ndarray]]] = {}
    for tracklet in tracklets:
        velocity = tracklet.velocity
        if velocity is not None:
            members, directions = groups.setdefault(velocity.dtype, ([], []))
            members.append(tracklet)
            directions.append(velocity)
    for members, directions in groups.values():
        rotated = _rotate_directions(np.stack(directions), rot_mtx)
        for tracklet, direction in zip(members, rotated, strict=True):
            tracklet.velocity = direction


def _warp_observation_histories(
    tracklets: Sequence[OCSORTTracklet],
    rot_mtx: np.ndarray,
    translation: np.ndarray,
    *,
    corner_wise: bool,
) -> None:
    """Warp every tracklet's stored observations with one ``_warp_observation_boxes`` call.

    Boxes are gathered in a fixed per-tracklet order (``last_observation``, the
    ``observations`` window in insertion order, then ``previous_to_last_observation``
    when set), warped together and scattered back in the same order. Both warp paths
    are row-independent, so each row matches a per-tracklet call bit for bit.

    Args:
        tracklets: Tracklets whose observations are replaced by their warped copies.
        rot_mtx: 2x2 linear part of the affine transform.
        translation: 2-element translation of the affine transform.
        corner_wise: Forwarded to ``_warp_observation_boxes`` (``True`` for ``XYXY``).
    """
    boxes: list[np.ndarray] = []
    for tracklet in tracklets:
        boxes.append(tracklet.last_observation)
        boxes.extend(tracklet.observations.values())
        if tracklet.previous_to_last_observation is not None:
            boxes.append(tracklet.previous_to_last_observation)
    warped = _warp_observation_boxes(np.asarray(boxes, dtype=np.float64), rot_mtx, translation, corner_wise=corner_wise)
    rows = iter(warped)
    for tracklet in tracklets:
        tracklet.last_observation = next(rows)
        tracklet.observations = {age: next(rows) for age in tracklet.observations}
        if tracklet.previous_to_last_observation is not None:
            tracklet.previous_to_last_observation = next(rows)


def _warp_frozen_states(tracklets: Sequence[OCSORTTracklet], affine_mtx: np.ndarray, *, is_xyxy: bool) -> None:
    """Warp the saved replay state, batching the built-in estimators.

    Args:
        tracklets: Tracklets whose matched or frozen replay state is warped.
        affine_mtx: 2x3 affine transform returned by ``CMC.estimate()``.
        is_xyxy: Whether the states use the ``XYXY`` layout.
    """
    frozen_states = []
    for tracklet in tracklets:
        snapshot = tracklet._matched_state
        if snapshot is None:
            continue
        if type(tracklet.state_estimator) in (XCYCSRStateEstimator, XCYCWHStateEstimator, XYXYStateEstimator):
            frozen_states.append(snapshot)
            continue

        # A custom estimator may use an opaque snapshot. Warp its restored filter
        # through the live CMC path, then restore the actual live state.
        estimator = tracklet.state_estimator
        live_state = estimator.get_state()
        try:
            estimator.set_state(snapshot)
            CMC.apply_batch(affine_mtx, [tracklet])
            warped_snapshot = estimator.get_state()
            tracklet._matched_state = warped_snapshot
            if tracklet._frozen_state is snapshot:
                tracklet._frozen_state = warped_snapshot
        finally:
            estimator.set_state(live_state)

    if not frozen_states:
        return
    # Not bit-identical to warping each frozen state on its own: for the centre-based
    # layouts ``_warp_kalman_states`` maps the centre and its velocity with one 2-D
    # ``(K, 2) @ (2, 2)`` product, and the BLAS kernel picked for it depends on K (a
    # single row and a stacked batch round differently in the last ulp; measured
    # relative deviation below 1e-14, so ``np.allclose(rtol=1e-12, atol=0)`` holds).
    # The live states already take this batched path in ``CMC.apply_batch``, so the
    # frozen states now follow the same arithmetic. The covariance product and the
    # ``XYXY`` corner warp are stacked per-slice matmuls and stay bit-identical.
    states, covariances = _warp_kalman_states(
        np.array([state["state"].reshape(-1) for state in frozen_states], dtype=np.float64),
        np.array([state["state_covariance"] for state in frozen_states], dtype=np.float64),
        affine_mtx,
        is_xyxy=is_xyxy,
    )
    for frozen, warped_state, warped_covariance in zip(frozen_states, states, covariances, strict=True):
        frozen["state"] = warped_state.reshape(-1, 1)
        frozen["state_covariance"] = warped_covariance


def _overflows_xcycsr(bbox: np.ndarray) -> bool:
    """Return whether the squared width or height, as replay computes them, does not fit the precision of ``bbox``."""
    with np.errstate(over="ignore"):
        _, _, scale, ratio = xyxy_to_xcycsr(bbox)
        squared_width = scale * ratio
        squared_height = scale / ratio if ratio != 0 else 0.0
        return not (np.isfinite(squared_width) and np.isfinite(squared_height))


class OCSORTTracklet(BaseTracklet):
    """Tracklet for OC-SORT tracker with ORU (Observation-centric Re-Update).

    Manages a single tracked object with Kalman filter state estimation.
    Implements OC-SORT specific features: freeze/unfreeze for saving state
    before track is lost, virtual trajectory generation (ORU) for recovering
    lost tracks, and configurable state representation (XCYCSR, XYXY or XCYCWH).

    Attributes:
        age: Age of the tracklet in frames.
        kalman_filter: The Kalman filter wrapping the state representation.
        tracker_id: Unique identifier (-1 until track is mature).
        number_of_successful_consecutive_updates: Consecutive successful updates.
        time_since_update: Frames since last observation.
        last_observation: Last observed bounding box `[x1, y1, x2, y2]`.
        previous_to_last_observation: Second-to-last observation for velocity.
        observations: Dict mapping age to observed bbox for delta_t lookback.
        velocity: Normalized direction vector computed with delta_t lookback.
        delta_t: Number of timesteps back to look for velocity estimation.
    """

    def __init__(
        self,
        initial_bbox: np.ndarray,
        state_estimator_class: type[BaseStateEstimator] = XCYCSRStateEstimator,
        delta_t: int = 3,
    ) -> None:
        """Initialize tracklet with first detection.

        Args:
            initial_bbox: Initial bounding box `[x1, y1, x2, y2]`.
            state_estimator_class: State estimator class to use. Instantiated
                with *initial_bbox*. Defaults to
                `XCYCSRStateEstimator`.
            delta_t: Number of timesteps back to look for velocity estimation.
                Higher values use observations further in the past to estimate
                motion direction, providing more stable velocity estimates.
        """
        # Initialize state estimator (wraps KalmanFilter + state repr)
        super().__init__(initial_bbox, state_estimator_class)
        missing = [
            name
            for name in ("bbox_to_measurement", "get_state", "set_state")
            if not callable(getattr(self.state_estimator, name, None))
        ]
        # An estimator that lacks a member replay calls (deprecated) gets no replay. XCYCSR replay has its own
        # measurement code, so it does not call `bbox_to_measurement`.
        unused = {"bbox_to_measurement"} if isinstance(self.state_estimator, XCYCSRStateEstimator) else set()
        self._replays = not set(missing) - unused
        if missing:
            warnings.warn(
                f"A state estimator without {', '.join(missing)} is deprecated for OCSORTTracker since 2.7.3 and "
                "raises an error from 2.10.0.",
                FutureWarning,
                stacklevel=4,
            )
        self._configure_noise()
        # Observation history for ORU and delta_t
        self.delta_t = delta_t
        self.last_observation = initial_bbox
        self.previous_to_last_observation: np.ndarray | None = None
        self.observations: dict[int, np.ndarray] = {}
        self.velocity: np.ndarray | None = None
        self._last_grace_match_frame: int | None = None

        # ORU: saved state for freeze/unfreeze
        self._frozen_state: dict | None = None
        self._observed = True
        self._matched_state: dict | None = None
        # Frames since the last match
        self._elapsed_steps = 0.0
        self._frame_rate: float | None = None

    def _freeze(self) -> None:
        """Keep the Kalman filter state of the last match for a lost track (ORU mechanism)."""
        self._frozen_state = self._matched_state

    def _unfreeze(self, new_bbox: np.ndarray) -> None:
        """Restore state and apply virtual trajectory (ORU mechanism).

        Generates linear interpolation between last observation and new
        detection, then re-updates the Kalman filter through this virtual
        trajectory. Replay divides the whole gap into equal steps, using
        larger steps when a sparse gap exceeds the nominal-frame budget.

        Args:
            new_bbox: New observation bounding box `[x1, y1, x2, y2]`.
        """
        if self._frozen_state is None:
            return

        # Restore to frozen state
        self.state_estimator.set_state(self._frozen_state)

        # Limit extra work from sparse samples while retaining all observed
        # step resolution and the full elapsed duration.
        step_budget = max(_MAX_SPARSE_REPLAY_STEPS, self.time_since_update)
        whole_frames = math.floor(self._elapsed_steps + 0.5 + _HALF_FRAME_TOLERANCE)
        time_gap = min(step_budget, max(1, whole_frames))
        sub_step = self._elapsed_steps / time_gap
        if isinstance(self.state_estimator, XCYCSRStateEstimator):
            self._unfreeze_xcycsr(new_bbox, time_gap, sub_step)
        else:
            # Every other estimator: interpolate linearly in xyxy, then encode per estimator.
            self._unfreeze_linear(new_bbox, time_gap, sub_step)

        self._frozen_state = None

    def _unfreeze_xcycsr(self, new_bbox: np.ndarray, time_gap: int, sub_step: float) -> None:
        """ORU interpolation for XCYCSR representation.

        Generates time_gap predict+update cycles with virtual observations interpolated from the last observation to the
        new bbox. The interpolation factors go from 1/time_gap to 1. The caller then does the real update.
        """
        # Convert to (x, y, s, r) format, in the precision of the boxes as 2.7.2 did. Only boxes whose squared width
        # or height does not fit that precision are converted in float64, because another precision can change IDs.
        last_box, new_box = self.last_observation, new_bbox
        if _overflows_xcycsr(last_box) or _overflows_xcycsr(new_box):
            last_box, new_box = last_box.astype(np.float64), new_box.astype(np.float64)
        last_xcycsr = xyxy_to_xcycsr(last_box)
        new_xcycsr = xyxy_to_xcycsr(new_box)

        # Convert s, r back to w, h for interpolation
        x1, y1, s1, r1 = last_xcycsr
        w1 = np.sqrt(s1 * r1)
        h1 = np.sqrt(s1 / r1) if r1 != 0 else np.float64(0.0)

        x2, y2, s2, r2 = new_xcycsr
        w2 = np.sqrt(s2 * r2)
        h2 = np.sqrt(s2 / r2) if r2 != 0 else np.float64(0.0)

        # Linear interpolation deltas
        dx = (x2 - x1) / time_gap
        dy = (y2 - y1) / time_gap
        dw = (w2 - w1) / time_gap
        dh = (h2 - h1) / time_gap

        for i in range(time_gap):
            self.state_estimator.predict(sub_step, self._frame_rate)
            x = x1 + (i + 1) * dx
            y = y1 + (i + 1) * dy
            w = w1 + (i + 1) * dw
            h = h1 + (i + 1) * dh

            # Convert back to (x, y, s, r). A box without height has no aspect ratio, and rounding
            # can leave the interpolated size of such a box just below zero.
            w, h = max(w, 0.0), max(h, 0.0)
            s = w * h
            r = w / h if h > 0 else 0.0
            virtual_obs = np.array([x, y, s, r]).reshape((4, 1))

            self.state_estimator.kf.update(virtual_obs)

    def _unfreeze_linear(self, new_bbox: np.ndarray, time_gap: int, sub_step: float) -> None:
        """ORU interpolation for every estimator except XCYCSR (XYXY, XCYCWH, ...).

        Same pattern as XCYCSR: time_gap predict+update cycles with factors
        1/time_gap to 1. Caller does the final real update. Boxes are
        interpolated linearly in xyxy, then each one is encoded with
        ``bbox_to_measurement`` so the virtual observation lives in the filter's
        measurement space.
        """
        # Unsigned corners wrap when the box moves left or up, and narrow types round or overflow.
        last_xyxy = _promote_boxes(self.last_observation)
        new_xyxy = _promote_boxes(new_bbox)

        # Linear interpolation deltas for each coordinate
        delta = (new_xyxy - last_xyxy) / time_gap

        for i in range(time_gap):
            self.state_estimator.predict(sub_step, self._frame_rate)
            virtual_bbox = last_xyxy + (i + 1) * delta
            virtual_obs = self.state_estimator.bbox_to_measurement(virtual_bbox).reshape((4, 1))

            self.state_estimator.kf.update(virtual_obs)

    def get_k_previous_obs(self) -> np.ndarray | None:
        """Get observation from delta_t steps ago.

        Looks back up to delta_t timesteps in the observation history.
        Falls back to the most recent observation if none found in the window.

        Returns:
            The observation from delta_t steps ago, or most recent if not found,
            or None if no observations exist.
        """
        if len(self.observations) == 0:
            return None
        for i in range(self.delta_t):
            dt = self.delta_t - i
            if self.age - dt in self.observations:
                return self.observations[self.age - dt]
        max_age = max(self.observations.keys())
        return self.observations[max_age]

    @staticmethod
    def _compute_velocity(bbox1: np.ndarray, bbox2: np.ndarray) -> np.ndarray:
        """Compute normalized direction vector between two bounding box centers.

        Args:
            bbox1: First bounding box `[x1, y1, x2, y2]`.
            bbox2: Second bounding box `[x1, y1, x2, y2]`.

        Returns:
            Normalized direction vector [dy, dx].
        """
        return np.array(_motion_direction(bbox1, bbox2))

    def update(self, bbox: np.ndarray, timing: PredictTiming = FIXED_RATE_TIMING) -> None:
        """Update tracklet state with a new bounding-box observation.

        Handles ORU: if the track was lost and is now observed again,
        generates a virtual trajectory to smooth the transition.
        Computes velocity using the observation from delta_t steps ago.

        Args:
            bbox: Bounding box `[x1, y1, x2, y2]`.
            timing: Accepted for subclass compatibility. Replay uses timing
                recorded by `predict()`.
        """
        # Compute velocity only after the track has been observed at least once
        # (matches original OC-SORT: velocity is None until 2nd match)
        previous_box = self.get_k_previous_obs()
        if previous_box is not None:
            self.velocity = self._compute_velocity(previous_box, bbox)

        # Check if we need to unfreeze (was lost, now observed)
        if not self._observed and self._elapsed_steps > 0:
            self._unfreeze(bbox)

        # Update KF with the real observation
        # (after ORU this is the final update at the correct time step;
        #  without ORU this is the normal measurement update)
        self.state_estimator.update(bbox)

        self._observed = True
        self._frozen_state = None
        self._matched_state = None
        self._elapsed_steps = 0.0
        self._frame_rate = None
        self.time_since_update = 0
        self.time_since_update_seconds = 0.0
        self.number_of_successful_consecutive_updates += 1
        self.previous_to_last_observation = self.last_observation
        self.last_observation = bbox
        self.observations[self.age] = bbox
        # Prune entries beyond the delta_t lookback window to bound memory.
        cutoff = self.age - self.delta_t
        for key in [k for k in self.observations if k < cutoff]:
            del self.observations[key]

    def mark_missed(self) -> None:
        """Record a missed association without replaying duplicate-only misses."""
        if self._observed and self._elapsed_steps > 0:
            # A duplicate rematch may skip the next predict entirely.
            self._freeze()
            self._observed = False
        self.number_of_successful_consecutive_updates = 0

    def predict(self, timing: PredictTiming = FIXED_RATE_TIMING) -> np.ndarray:
        """Predict next bounding box position.

        Args:
            timing: Time step of this call. The steps since the last match add up to the gap ORU replays.

        Returns:
            Predicted bounding box `[x1, y1, x2, y2]`.
        """
        if self.time_since_update == 0:
            self._matched_state = self.state_estimator.get_state() if self._replays else None
        elif self._observed:  # went unmatched last frame
            self._freeze()
            self._observed = False

        self._elapsed_steps += timing.frame_step
        self._frame_rate = timing.frame_rate
        self.state_estimator.predict(timing.frame_step, timing.frame_rate)

        self._advance_miss_clocks(timing)
        return self.state_estimator.state_to_bbox()

    def apply_camera_motion(self, affine_mtx: np.ndarray) -> None:
        """Warp the stored observations and the ORU frozen state by a camera-motion transform.

        ``CMC.apply_batch`` transforms the live Kalman state; this keeps the geometry
        OC-SORT stores beside it in the same, current-frame coordinates: the
        observations used by OCR, velocity estimation and the direction-consistency
        term, and the frozen filter state that ORU restores when a lost track is
        matched again. Boxes are warped with the same model as the Kalman state (see
        ``_warp_observation_boxes``): for the centre-based estimators (XCYCSR,
        XCYCWH) only the centre moves and width and height are kept, so box size
        is not scale-compensated and camera zoom is absorbed by the next matched
        detection; for XYXY the corners are warped and replaced by their enclosing
        axis-aligned box. The stored unit direction ``velocity`` is mapped through
        the linear part of the transform too, because the direction-consistency term
        reads it before the next match re-estimates it (see ``_rotate_directions``).
        This is the single-tracklet form of ``apply_camera_motion_batch``.

        Args:
            affine_mtx: 2x3 affine transform returned by ``CMC.estimate()``.
        """
        self.apply_camera_motion_batch([self], affine_mtx)

    @staticmethod
    def apply_camera_motion_batch(tracklets: Sequence[OCSORTTracklet], affine_mtx: np.ndarray) -> None:
        """Warp the stored observations and ORU frozen states of many tracklets at once.

        Same per-tracklet result as ``apply_camera_motion``, with the linear part and
        translation derived once. Observation boxes, direction vectors, and built-in
        frozen states are batched. Custom estimators use their snapshot methods to
        restore and warp frozen state individually. Observations and directions match
        the per-tracklet warp bit for bit; batched frozen states can differ in the
        last ulp.

        Args:
            tracklets: Tracklets sharing one state estimator type; empty is a no-op.
            affine_mtx: 2x3 affine transform returned by ``CMC.estimate()``.

        Raises:
            TypeError: If the tracklets use different state estimator types, since
                one warp model is chosen for the whole batch.

        Examples:
            >>> import numpy as np
            >>> track = OCSORTTracklet(np.array([10.0, 20.0, 50.0, 80.0]))
            >>> shift = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]])
            >>> OCSORTTracklet.apply_camera_motion_batch([track], shift)
            >>> track.last_observation.tolist()
            [15.0, 17.0, 55.0, 77.0]
        """
        if len(tracklets) == 0:
            return
        estimator_type = type(tracklets[0].state_estimator)
        mismatch = next((t for t in tracklets if type(t.state_estimator) is not estimator_type), None)
        if mismatch is not None:
            raise TypeError(
                "OCSORTTracklet.apply_camera_motion_batch requires homogeneous state types; "
                f"got {estimator_type.__name__!r} and {type(mismatch.state_estimator).__name__!r}."
            )
        is_xyxy = issubclass(estimator_type, XYXYStateEstimator)
        rot_mtx = affine_mtx[:2, :2].astype(np.float64)
        translation = affine_mtx[:2, 2].astype(np.float64)

        _warp_velocities(tracklets, rot_mtx)
        _warp_observation_histories(tracklets, rot_mtx, translation, corner_wise=is_xyxy)
        _warp_frozen_states(tracklets, affine_mtx, is_xyxy=is_xyxy)

    def get_state_bbox(self) -> np.ndarray:
        """Get current bounding box estimate from Kalman filter.

        Returns:
            Current bounding box estimate `[x1, y1, x2, y2]`.
        """
        return self.state_estimator.state_to_bbox()

    def _configure_noise(self) -> None:
        """Configure Kalman filter noise matrices (OC-SORT paper tuning)."""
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
            # XYXY / XCYCWH: same velocity uncertainty scaling
            state_covariance[4:, 4:] *= 1000.0
            state_covariance *= 10.0
            process_noise[4:, 4:] *= 0.01
        self.state_estimator.set_kf_covariances(
            measurement_noise=measurement_noise,
            process_noise=process_noise,
            state_covariance=state_covariance,
        )

    def resolve_tracker_id(
        self,
        minimum_consecutive_frames: int,
        frame_count: int,
        allocate_tracker_id: Callable[[], int],
    ) -> int:
        """Resolve the tracker ID for the current tracklet state.

        Assigns a unique ID when the tracklet reaches maturity or matches during
        startup grace. A tracklet confirmed during grace keeps reporting its ID
        while the match streak continues. After a miss, the new streak must
        qualify for confirmation again.

        Args:
            minimum_consecutive_frames: Frames required for track maturity.
            frame_count: Current frame number in tracking process.
            allocate_tracker_id: Zero-argument callable returning a unique int ID;
                called at most once per tracklet, when it first qualifies.

        Returns:
            Integer tracker ID, or -1 for immature tracks.
        """
        within_startup_grace = frame_count <= minimum_consecutive_frames
        # Grace carries over only from a match in the previous frame, so a miss ends it.
        continues_grace = self._last_grace_match_frame == frame_count - 1
        can_use_grace = self.time_since_update == 0 and (within_startup_grace or continues_grace)
        is_mature = self.number_of_successful_consecutive_updates >= minimum_consecutive_frames
        if not can_use_grace and (within_startup_grace or not is_mature):
            return -1
        if self.tracker_id == -1:
            self.tracker_id = allocate_tracker_id()
        if can_use_grace:
            self._last_grace_match_frame = frame_count
        return self.tracker_id
