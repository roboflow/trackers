# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from collections.abc import Callable
from typing import ClassVar, cast

import numpy as np
import supervision as sv
from scipy.optimize import linear_sum_assignment

from trackers.core.base import BaseTracker
from trackers.core.ocsort.tracklet import OCSORTTracklet
from trackers.core.ocsort.utils import _build_direction_consistency_matrix_batch
from trackers.utils.base_tracklet import BaseTracklet
from trackers.utils.cmc import CMC, CMCConfig, CMCMethod
from trackers.utils.detections import default_confidences
from trackers.utils.iou import BaseIoU, IoU
from trackers.utils.predict_timing import PredictTiming
from trackers.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
)


def _score_by_box_dtype(
    boxes: list[np.ndarray], n_columns: int, score: Callable[[np.ndarray, list[int]], np.ndarray]
) -> np.ndarray:
    """Score stored track boxes in one batch per dtype.

    Tracks last matched in different updates can hold boxes of different dtypes. Stacking those would round 64-bit
    integer corners to float64.

    Args:
        boxes: One xyxy box per row of the result.
        n_columns: Number of columns of the result.
        score: Takes the stacked boxes of one dtype and their row numbers, and returns their rows of the result.

    Returns:
        Matrix of shape `(len(boxes), n_columns)`.
    """
    rows_by_dtype: dict[np.dtype, list[int]] = {}
    for row, box in enumerate(boxes):
        rows_by_dtype.setdefault(box.dtype, []).append(row)
    parts = [(rows, score(np.stack([boxes[row] for row in rows]), rows)) for rows in rows_by_dtype.values()]
    matrix = np.zeros((len(boxes), n_columns), dtype=np.result_type(np.float32, *(part for _, part in parts)))
    for rows, part in parts:
        matrix[rows] = part
    return matrix


class OCSORTTracker(BaseTracker):
    """OC-SORT enhances traditional SORT by shifting to an observation-centric paradigm, using detections to correct
    Kalman filter errors accumulated during occlusions. It introduces Observation-Centric Re-Update to generate virtual
    trajectories for parameter refinement upon track reactivation. Association incorporates Observation-Centric
    Momentum, blending IoU with direction consistency from historical observations. Short-term recoveries are aided by
    heuristics linking unmatched tracks to prior detections. This rethinking prioritizes real measurements over
    estimations, making OC-SORT particularly adept at handling real-world tracking challenges.

    OC-SORT's primary strength is its robustness to non-linear motions and occlusions,
    outperforming baselines on datasets with erratic movements like DanceTrack. It
    maintains extreme efficiency, processing over 700 frames per second on CPUs for
    scalable deployments. The tracker excels in crowded scenes, reducing identity
    switches through momentum-based associations. However, lacking appearance features,
    it can confuse similar objects in overlapping paths. Its linear motion core still
    imposes limits in extreme velocity variations, requiring careful parameter
    selection.

    Args:
        lost_track_buffer: Non-negative `int` specifying number of 30 FPS frames
            to buffer when a track is lost. `0` deletes a confirmed track on the
            first missed frame. Increasing this value enhances occlusion
            handling but may increase ID switching for similar objects.
        frame_rate: `float` specifying video frame rate in frames per second.
            Must be positive. Used to scale the lost track buffer for consistent
            tracking across different frame rates.
        minimum_consecutive_frames: `int` specifying number of consecutive
            frames before a track is considered valid. Before reaching this
            threshold, tracks are assigned `tracker_id` of `-1`. At the start of
            a sequence, in the first `minimum_consecutive_frames + 1` updates
            (empty frames count), a track gets its ID on its first match after
            the frame that created it.
        minimum_iou_threshold: `float` specifying IoU threshold for associating
            detections to existing tracks. Higher values require more overlap.
            The second pass compares the remaining detections with the last
            matched box of each remaining track. It always scores standard IoU
            and also requires overlap, so a zero or negative threshold, as used
            with GIoU, DIoU or CIoU, does not match disjoint boxes there.
        direction_consistency_weight: `float` specifying weight for direction
            consistency in the association cost. Higher values prioritize angle
            alignment between motion and association direction.
        high_conf_det_threshold: `float` specifying threshold for high confidence
            detections. Lower confidence detections are excluded from association
            and from spawning new tracks, but are still returned with
            `tracker_id` of `-1`.
        delta_t: `int` specifying number of past frames to use for velocity
            estimation. Higher values provide more stable direction estimates
            during occlusion.
        state_estimator_class: State estimator class to use for Kalman filter.
            Defaults to `XCYCSRStateEstimator`. Can also use
            `XYXYStateEstimator` for corner-based representation or
            `XCYCWHStateEstimator` for center-width-height representation.
            The OC-SORT noise tuning is specific to `XCYCSRStateEstimator`;
            the other two only get its state-covariance and velocity
            process-noise scaling.
            A non-class factory is first called when a track is created.
        iou: IoU similarity metric instance to use for data association.
            Defaults to standard `IoU`. Can be replaced with any `BaseIoU`
            subclass (e.g. GIoU, DIoU, CIoU) to change how bounding-box
            similarity is computed during the association step.
            Passing ``None`` (the default) is equivalent to ``IoU()`` and is
            provided for backward compatibility with existing code that did not
            supply an ``iou`` argument.
        enable_cmc: `bool` specifying whether to compensate camera motion.
            When `True`, pass the current video frame to `update(frame=...)`:
            the estimated global motion is applied to every track's Kalman state
            and stored observations before association. Defaults to `False`,
            the original OC-SORT, which ignores frames.
        cmc_method: CMC method string passed into `CMCConfig(method=...)`.
            Supported values: "orb", "sift", "sparseOptFlow", "ecc". See CMCConfig.
        cmc_downscale: Downscale factor used inside CMC for speed/robustness.

    Raises:
        TypeError: If ``state_estimator_class`` cannot be called with a box or
            an estimator class returns an invalid sample estimator, or if ``iou`` is not an IoU metric instance.

    Warns:
        FutureWarning: If an estimator class accepts a box but raises when given the constructor sample.
        UserWarning: If a confidence threshold is outside 0 to 1, an IoU threshold is
            above 1, or ``minimum_consecutive_frames`` is below 1. The value is still used.
    """

    tracker_id = "ocsort"
    # A lost track stores its state, and restores it to replay the missed frames.
    _estimator_members = (*BaseTracker._estimator_members, "bbox_to_measurement", "get_state", "set_state")

    search_space: ClassVar[dict[str, dict]] = {
        "lost_track_buffer": {"type": "randint", "range": [10, 61]},
        "minimum_iou_threshold": {"type": "uniform", "range": [0.1, 0.5]},
        "minimum_consecutive_frames": {"type": "randint", "range": [3, 6]},
        "direction_consistency_weight": {"type": "uniform", "range": [0.0, 0.5]},
        "high_conf_det_threshold": {"type": "uniform", "range": [0.4, 0.8]},
        "delta_t": {"type": "randint", "range": [1, 4]},
    }

    def __init__(
        self,
        lost_track_buffer: int = 30,
        frame_rate: float = 30.0,
        minimum_consecutive_frames: int = 3,
        minimum_iou_threshold: float = 0.3,
        direction_consistency_weight: float = 0.2,
        high_conf_det_threshold: float = 0.6,
        delta_t: int = 3,
        state_estimator_class: type[BaseStateEstimator] = XCYCSRStateEstimator,
        iou: BaseIoU | None = None,
        enable_cmc: bool = False,
        *,
        cmc_method: CMCMethod = "sparseOptFlow",
        cmc_downscale: int = 2,
    ) -> None:
        self.maximum_frames_without_update = self._compute_maximum_frames_without_update(
            lost_track_buffer=lost_track_buffer,
            frame_rate=frame_rate,
        )
        self.maximum_time_without_update: float = lost_track_buffer / 30.0
        self.minimum_consecutive_frames = minimum_consecutive_frames
        self.minimum_iou_threshold = minimum_iou_threshold
        self.direction_consistency_weight = direction_consistency_weight
        self.high_conf_det_threshold = high_conf_det_threshold
        self.delta_t = delta_t

        self.tracks: list[OCSORTTracklet] = []
        self.frame_count = 0
        self.state_estimator_class = state_estimator_class
        self.iou = iou if iou is not None else IoU()
        self._validate_settings()
        self._reset_id_allocator()

        self.enable_cmc = enable_cmc
        self.cmc = CMC(CMCConfig(method=cmc_method, downscale=cmc_downscale)) if enable_cmc else None

        self._init_timestamp_state(frame_rate)

    def _get_associated_indices(
        self,
        iou_matrix: np.ndarray,
        direction_consistency_matrix: np.ndarray | None,
        *,
        require_overlap: bool = False,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Associate detections to tracks based on IOU.

        Args:
            iou_matrix: IOU cost matrix.
            direction_consistency_matrix: Direction of the tracklet consistency
                cost matrix, or ``None`` when ``direction_consistency_weight`` is
                0 (IoU-only association).
            require_overlap: Also reject pairs that score 0. Use it with standard
                IoU, where 0 means that the boxes do not overlap.

        Returns:
            matched: List of ``(track_index, detection_index)`` tuples for
                associations that meet the IoU threshold.
            unmatched_tracks: Sorted list of track indices not matched to any
                detection.
            unmatched_detections: Sorted list of detection indices not matched
                to any track.

        Raises:
            ValueError: If ``direction_consistency_matrix`` is ``None`` while
                ``direction_consistency_weight`` is nonzero — ``None`` is only a
                valid input when the weight is 0.
        """
        matched_indices = []
        n_tracks, n_detections = iou_matrix.shape
        unmatched_tracks = set(range(n_tracks))
        unmatched_detections = set(range(n_detections))
        if n_tracks > 0 and n_detections > 0:
            # Find optimal assignment using scipy.optimize.linear_sum_assignment.
            # ``direction_consistency_matrix is None`` is the weight-0 sentinel passed
            # by ``update()``: cost is IoU alone (bounded finite matrix ⇒
            # ``iou + 0.0 * matrix == iou``). Guard the invariant so a caller that
            # passes ``None`` while a nonzero weight is configured gets a loud error
            # instead of a silently dropped direction term.
            if direction_consistency_matrix is None:
                if self.direction_consistency_weight != 0:
                    raise ValueError(
                        "direction_consistency_matrix is None but direction_consistency_weight is "
                        f"{self.direction_consistency_weight}; None is only valid when the weight is 0 "
                        "(IoU-only association)."
                    )
                cost_matrix = iou_matrix
            else:
                cost_matrix = iou_matrix + self.direction_consistency_weight * direction_consistency_matrix
            row_indices, col_indices = linear_sum_assignment(cost_matrix, maximize=True)
            for row, col in zip(row_indices, col_indices):
                similarity = iou_matrix[row, col]
                if similarity >= self.minimum_iou_threshold and (similarity > 0 or not require_overlap):
                    matched_indices.append((row, col))
                    unmatched_tracks.remove(row)
                    unmatched_detections.remove(col)

        # Return sorted lists for deterministic order across CPython versions.
        return matched_indices, sorted(unmatched_tracks), sorted(unmatched_detections)

    def _spawn_new_tracklets(self, boxes: np.ndarray) -> None:
        """Create new tracklets from bounding boxes.

        Args:
            boxes: Bounding boxes `(N, 4)` in xyxy format.
        """
        for xyxy in boxes:
            self.tracks.append(
                OCSORTTracklet(
                    xyxy,
                    delta_t=self.delta_t,
                    state_estimator_class=self.state_estimator_class,
                )
            )

    def update(
        self,
        detections: sv.Detections,
        frame: np.ndarray | None = None,
        timestamp: float | None = None,
    ) -> sv.Detections:
        """Update tracker state with new detections and return tracked objects.
        Performs Kalman filter prediction, two-stage association using direction
        consistency and last-observation recovery, and initializes new tracks
        for unmatched high-confidence detections.

        Args:
            detections: `sv.Detections` containing bounding boxes with shape
                `(N, 4)` in `(x_min, y_min, x_max, y_max)` format and optional
                confidence scores. When `detections.confidence is None`, all
                detections are treated as confidence `1.0` -- they bypass
                `high_conf_det_threshold` entirely and are eligible for
                association/spawning regardless of its value.
            frame: Current video frame (BGR `np.ndarray`), used for camera
                motion compensation when `enable_cmc=True`. Ignored otherwise;
                if provided (not `None`) without CMC, a warning is emitted.
                When ``frame=None`` and ``enable_cmc=True``, CMC is skipped for
                that step, with a warning emitted once per tracker instance.
            timestamp: Absolute time of the current frame in seconds, or ``None``
                for fixed-rate mode (``frame_step = 1.0`` per call).

        Returns:
            sv.Detections with tracker_id assigned for each detection.
            Unmatched or immature tracks, and detections below
            `high_conf_det_threshold` (which are never associated or used to
            spawn a track), have tracker_id of -1. Detection order may differ
            from input.

        Raises:
            ValueError: If ``detections.xyxy`` contains NaN or inf. The check runs
                before any tracker state is advanced, so a failed call leaves the
                tracker unchanged.

        Warns:
            UserWarning: If ``frame`` is passed while camera motion compensation
                (CMC) is disabled, the frame is ignored. Also emitted, once per
                tracker instance, the first time CMC is enabled but
                ``frame=None`` makes it skip a step.
        """
        self._validate_detections(detections)
        if not self.enable_cmc or self.cmc is None:
            self._warn_if_frame_unused(frame)
        else:
            self._warn_if_cmc_without_frame(frame)
        timing = self._predict_timing(timestamp)
        if timing.skip_update:
            return self._detections_for_skipped_update(detections)

        if len(self.tracks) == 0 and len(detections) == 0:
            self.frame_count += 1
            return self._empty_result(detections)

        detection_boxes_full = detections.xyxy if len(detections) > 0 else np.empty((0, 4))
        confidences_full = default_confidences(detections)

        # Only high-confidence detections enter association/spawning below (OC-SORT
        # has no ByteTrack-style low-confidence recovery stage). Low-confidence
        # detections still need one row in the output, so their indices are kept
        # separately instead of dropping them from `detections` outright.
        # When confidence is absent, every detection counts as high-confidence
        # regardless of `high_conf_det_threshold` -- matching the historical
        # behaviour of `if detections.confidence is not None: filter(...)`, which
        # never compared the (fabricated) 1.0 default against the threshold.
        high_mask: np.ndarray
        if detections.confidence is None:
            high_mask = np.ones(len(confidences_full), dtype=bool)
        else:
            high_mask = confidences_full >= self.high_conf_det_threshold
        high_indices = np.where(high_mask)[0]
        low_indices = np.where(~high_mask)[0]

        # Subset arrays are indexed *locally* (position within `high_indices`), unlike
        # ByteTrack's same-named full-length arrays -- `high_indices[i]` maps back to
        # the caller's detection index. Named `high_*` to match BoT-SORT/CBIoU.
        high_boxes = detection_boxes_full[high_indices]
        high_scores = confidences_full[high_indices]

        # Collect (detection_index, tracker_id) pairs; assembled into
        # the output sv.Detections once at the end.
        out_det_indices: list[int] = []
        out_tracker_ids: list[int] = []

        # Predicted boxes may alias live Kalman state (see state_to_bbox's Note in
        # state_representations.py) rather than being fresh copies. The only
        # mutation allowed between this call and the decode step further down is
        # the CMC warp in _compensate_camera_motion, and when it runs the cache is
        # discarded and the warped states are decoded again. Anything else that
        # mutates tracklet/Kalman state here would silently change the cached values.
        predicted_boxes_by_tracklet = self._predict_tracklets(self.tracks, timing, return_predictions=True)

        # Ghost-ID prevention: only prune before association in variable-FPS mode.
        # At fixed frame rate the same frame-count check runs post-association, so
        # tracks keep their last-frame re-association opportunity.
        self._prune_lost_tracks(timing)

        cmc_applied = self._compensate_camera_motion(frame, high_boxes)

        # The cache is empty either because predict was skipped (duplicate
        # timestamp) or because self.tracks was empty when predicted; in both
        # cases decode the tracklets' current states instead. Applied CMC also
        # invalidates it: the states were warped after predict() returned.
        predicted_boxes = np.array(
            [predicted_boxes_by_tracklet[t] for t in self.tracks]
            if not (timing.skip_predict or cmc_applied)
            else [t.get_state_bbox() for t in self.tracks]
        )
        iou_matrix = self.iou.compute(predicted_boxes, high_boxes)

        # Skip the direction-consistency computation entirely when it carries no
        # weight. Bit-identical: the matrix is finite and bounded, so the old
        # ``iou_matrix + 0.0 * matrix`` reduces exactly to ``iou_matrix``.
        direction_consistency_matrix = (
            self._compute_direction_consistency_matrix(high_boxes, high_scores)
            if self.direction_consistency_weight != 0
            else None
        )

        # 1st association (OCM)
        matched_indices, unmatched_tracks, unmatched_detections = self._get_associated_indices(
            iou_matrix, direction_consistency_matrix
        )

        for row, col in matched_indices:
            self.tracks[row].update(high_boxes[col], timing)
            tid = self.tracks[row].resolve_tracker_id(
                self.minimum_consecutive_frames,
                self.frame_count,
                self._allocate_tracker_id,
            )
            out_det_indices.append(int(high_indices[col]))
            out_tracker_ids.append(tid)

        # 2nd chance association (OCR)
        if len(unmatched_detections) > 0 and len(unmatched_tracks) > 0:
            # OCR uses standard IoU per the OC-SORT paper (configured variant applies to the primary OCM pass only).
            # The threshold belongs to that variant and can be negative, so overlap is required separately.
            unmatched_boxes = high_boxes[unmatched_detections]
            ocr_iou_matrix = _score_by_box_dtype(
                [self.tracks[t].last_observation for t in unmatched_tracks],
                len(unmatched_boxes),
                lambda boxes, _: IoU().compute(boxes, unmatched_boxes),
            )
            ocr_matched, ocr_unmatched_tracks, ocr_unmatched_dets = self._get_associated_indices(
                ocr_iou_matrix, np.zeros_like(ocr_iou_matrix), require_overlap=True
            )

            for ocr_row, ocr_col in ocr_matched:
                track_idx = unmatched_tracks[ocr_row]
                det_idx = unmatched_detections[ocr_col]
                self.tracks[track_idx].update(high_boxes[det_idx], timing)
                tid = self.tracks[track_idx].resolve_tracker_id(
                    self.minimum_consecutive_frames,
                    self.frame_count,
                    self._allocate_tracker_id,
                )
                out_det_indices.append(int(high_indices[det_idx]))
                out_tracker_ids.append(tid)

            unmatched_tracks = [unmatched_tracks[i] for i in ocr_unmatched_tracks]
            remaining_indices = [unmatched_detections[i] for i in ocr_unmatched_dets]
            self._spawn_new_tracklets(high_boxes[remaining_indices])
            for det_idx in remaining_indices:
                out_det_indices.append(int(high_indices[det_idx]))
                out_tracker_ids.append(-1)
        else:
            self._spawn_new_tracklets(high_boxes[unmatched_detections])
            for det_idx in unmatched_detections:
                out_det_indices.append(int(high_indices[det_idx]))
                out_tracker_ids.append(-1)

        for track_idx in unmatched_tracks:
            self.tracks[track_idx].mark_missed()

        # Low-confidence detections never entered association or spawning above, but
        # the output must still include one row per input detection (matching the
        # documented update() contract and SORT/ByteTrack behaviour). BoT-SORT, CBIoU
        # and McByte are stricter: they discard detections with confidence <= 0.1
        # outright, so those rows never reach their output at all.
        for det_idx in low_indices:
            out_det_indices.append(int(det_idx))
            out_tracker_ids.append(-1)

        # Post-association budget prune: removes tracks that exceeded budget after predict
        self.tracks = self._prune_expired_tracklets(timing)

        # Build output — single index into the original detections preserves
        # all metadata (confidence, class_id, mask, data dict).
        if out_det_indices:
            result = cast(sv.Detections, detections[out_det_indices])
            result.tracker_id = np.array(out_tracker_ids, dtype=int)
        else:
            result = self._empty_result(detections)

        self.frame_count += 1
        return result

    def reset(self) -> None:
        """Reset tracker state by clearing all tracks and resetting ID counter.

        Call this method when switching to a new video or scene.
        """
        self.tracks = []
        self.frame_count = 0
        self._last_timestamp = None
        self._reset_id_allocator()
        if self.cmc is not None:
            self.cmc.reset()

    def _compensate_camera_motion(self, frame: np.ndarray | None, detection_boxes: np.ndarray) -> bool:
        """Estimate camera motion for ``frame`` and warp every track into its coordinates.

        Args:
            frame: Current video frame, or ``None`` to skip compensation.
            detection_boxes: High-confidence detection boxes, masked out of the
                background by feature-based CMC methods.

        Returns:
            ``True`` if CMC was applied, i.e. the track states were warped (which
                invalidates boxes decoded before the warp); ``False`` if CMC is
                disabled, no frame was given, or the estimate is the identity.
        """
        if not self.enable_cmc or self.cmc is None or frame is None:
            return False
        affine_mtx = self.cmc.estimate(frame, detection_boxes if len(detection_boxes) > 0 else None)
        # ``CMC.estimate`` returns an exact identity on the first frame and when
        # estimation fails. Warping by it is a no-op, so skip it and keep the
        # predicted boxes cached by ``_predict_tracklets`` valid.
        if np.array_equal(affine_mtx, np.eye(2, 3)):
            return False
        CMC.apply_batch(affine_mtx, self.tracks)
        OCSORTTracklet.apply_camera_motion_batch(self.tracks, affine_mtx)
        return True

    def _prune_expired_tracklets(self, timing: PredictTiming) -> list[OCSORTTracklet]:
        """Remove tracklets that have been lost for too long.

        Returns:
            List of tracklets still within the frame or seconds budget.
        """
        seconds_budget = self._lost_track_time_budget(timing, self.maximum_time_without_update)
        if seconds_budget is not None:
            return [
                tracklet
                for tracklet in self.tracks
                if BaseTracklet.within_lost_track_budget(
                    tracklet,
                    maximum_frames_without_update=self.maximum_frames_without_update,
                    maximum_time_without_update=seconds_budget,
                )
            ]
        return [
            tracklet for tracklet in self.tracks if tracklet.time_since_update <= self.maximum_frames_without_update
        ]

    def _compute_direction_consistency_matrix(self, detection_boxes: np.ndarray, confidences: np.ndarray) -> np.ndarray:
        """Compute the direction consistency matrix for association, including confidence scaling."""
        tracklet_velocities = np.array(
            [t.velocity if t.velocity is not None else np.array([0.0, 0.0]) for t in self.tracks]
        )
        reference_boxes = [
            previous_obs if (previous_obs := t.get_k_previous_obs()) is not None else t.last_observation
            for t in self.tracks
        ]
        velocity_mask = np.array(
            [t.velocity is not None for t in self.tracks],
            dtype=np.float32,
        )[:, np.newaxis]
        matrix = _score_by_box_dtype(
            reference_boxes,
            len(detection_boxes),
            lambda boxes, rows: _build_direction_consistency_matrix_batch(
                tracklet_velocities=tracklet_velocities[rows],
                reference_boxes=boxes,
                detection_boxes=detection_boxes,
                velocity_mask=velocity_mask[rows],
            ),
        )
        matrix *= confidences[np.newaxis, :]
        return matrix
