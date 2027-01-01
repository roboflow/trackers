# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Shared behavioural contracts for all concrete tracker implementations.

Every test in this file is parametrized over all registered tracker IDs so
that adding a new tracker only requires appending its ID to ``ALL_TRACKER_IDS``.

Sections
--------
1. Input-mutation contract  — update() must not mutate the caller's sv.Detections
2. Track lifecycle / pruning — expiry, time_since_update, short-occlusion survival
3. tracked_objects property  — Kalman-predicted boxes while tracks are alive
4. Tracker-specific contracts — one-off tests tied to a single tracker
"""

from __future__ import annotations

import inspect
import warnings
from functools import partial, partialmethod, update_wrapper
from typing import Any

import numpy as np
import pytest
import supervision as sv

from trackers.core.base import BaseTracker
from trackers.core.botsort.tracker import BoTSORTTracker
from trackers.core.bytetrack.tracker import ByteTrackTracker
from trackers.core.ocsort.tracker import OCSORTTracker
from trackers.core.sort.tracker import SORTTracker
from trackers.utils.iou import BaseIoU, CIoU, DIoU, GIoU, IoU
from trackers.utils.state_representations import (
    BaseStateEstimator,
    StateRepresentation,
    XCYCSRStateEstimator,
    XCYCWHStateEstimator,
    XYXYStateEstimator,
)

from .shared_ids import ALL_TRACKER_IDS, IOU_TRACKER_IDS

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _instantiate(tracker_id: str, **kwargs: object) -> BaseTracker:
    """Instantiate any registered tracker by its short ID."""
    import trackers  # noqa: F401 - triggers auto-registration

    info = BaseTracker._lookup_tracker(tracker_id)
    assert info is not None, f"tracker {tracker_id!r} not registered"
    return info.tracker_class(**kwargs)  # type: ignore[arg-type]


def _detection(xyxy: tuple[float, float, float, float]) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([xyxy], dtype=np.float32),
        confidence=np.array([0.95], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )


def _detections(xyxy: list[tuple[float, float, float, float]]) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array(xyxy, dtype=np.float32),
        confidence=np.full(len(xyxy), 0.95, dtype=np.float32),
        class_id=np.zeros(len(xyxy), dtype=int),
    )


def _no_confidence_detection(xyxy: tuple[float, float, float, float]) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([xyxy], dtype=np.float32),
        class_id=np.array([0], dtype=int),
    )


class _TrackingIoU(BaseIoU):
    """Test-double IoU that records non-empty compute calls."""

    def __init__(self) -> None:
        self.compute_calls = 0

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        self.compute_calls += 1
        return np.ones((len(boxes_1), len(boxes_2)), dtype=np.float64)


# ==========================================================================
# 1. Input-mutation contract
# ==========================================================================


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
@pytest.mark.parametrize(
    "xyxy, confidence",
    [
        (
            np.array([[10.0, 20.0, 30.0, 40.0]]),
            np.array([0.9]),
        ),
        (
            np.array([[0.0, 0.0, 100.0, 100.0], [50.0, 50.0, 150.0, 150.0]]),
            np.array([0.8, 0.85]),
        ),
    ],
    ids=["single_detection", "two_detections"],
)
def test_tracker_update_does_not_mutate_input(tracker_id: str, xyxy: np.ndarray, confidence: np.ndarray) -> None:
    """Update() must not assign tracker_id on the caller's sv.Detections."""
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=1)
    dets = sv.Detections(xyxy=xyxy)
    dets.confidence = confidence
    assert dets.tracker_id is None

    result = tracker.update(dets)

    assert dets.tracker_id is None, "update() must not assign tracker_id on input"
    assert result is not dets, "update() must return a new sv.Detections instance"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracker_update_empty_does_not_mutate_input(tracker_id: str) -> None:
    """Update() with empty detections must not mutate input."""
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=1)
    dets = sv.Detections(xyxy=np.zeros((0, 4), dtype=float))
    dets.confidence = np.array([], dtype=float)
    assert dets.tracker_id is None

    result = tracker.update(dets)

    assert dets.tracker_id is None, "update() must not assign tracker_id on empty input"
    assert result is not dets, "update() must return a new sv.Detections instance"


@pytest.mark.parametrize("tracker_id", IOU_TRACKER_IDS)
def test_tracker_uses_configured_iou_variant(tracker_id: str) -> None:
    """Trackers should use the configured IoU implementation for matching."""
    tracking_iou = _TrackingIoU()
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=1, iou=tracking_iou)
    tracker.update(_detection((100.0, 100.0, 200.0, 200.0)))
    tracker.update(_detection((105.0, 105.0, 205.0, 205.0)))
    assert tracking_iou.compute_calls > 0


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_no_confidence_detections_can_spawn_confirmed_tracks(tracker_id: str) -> None:
    """Missing confidence should behave like usable detections, not suppress tracking."""
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=1)
    detection = _no_confidence_detection((100.0, 100.0, 200.0, 200.0))

    for _ in range(4):
        result = tracker.update(detection)
        if result.tracker_id is not None and np.any(result.tracker_id >= 0):
            return

    raise AssertionError(f"{tracker_id} did not confirm any track for confidence=None detections")


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
@pytest.mark.parametrize(
    "xyxy_boxes",
    [
        np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32),
        np.array(
            [
                [100.0, 100.0, 200.0, 200.0],
                [400.0, 400.0, 500.0, 500.0],
            ],
            dtype=np.float32,
        ),
        np.array(
            [
                [10.0, 10.0, 60.0, 60.0],
                [200.0, 200.0, 260.0, 260.0],
                [500.0, 500.0, 560.0, 560.0],
            ],
            dtype=np.float32,
        ),
    ],
    ids=["single_box", "two_boxes", "three_boxes_non_overlapping"],
)
def test_no_confidence_matches_explicit_ones_confidence(tracker_id: str, xyxy_boxes: np.ndarray) -> None:
    """Every tracker treats confidence=None the same as all-ones across multi-box batches.

    Multi-detection batches exercise confidence bucketing in trackers that split high/low detections; a regression that
    mis-buckets ``confidence=None`` would still pass single-box equality but diverge here.
    """
    no_confidence_tracker = _instantiate(tracker_id, minimum_consecutive_frames=1)
    explicit_confidence_tracker = _instantiate(tracker_id, minimum_consecutive_frames=1)
    class_ids = np.zeros(len(xyxy_boxes), dtype=int)
    detection_without_confidence = sv.Detections(xyxy=xyxy_boxes.copy(), class_id=class_ids.copy())
    detection_with_ones_confidence = sv.Detections(
        xyxy=xyxy_boxes.copy(),
        confidence=np.ones(len(xyxy_boxes), dtype=np.float32),
        class_id=class_ids.copy(),
    )

    no_confidence_tracker.reset()
    no_confidence_results = [no_confidence_tracker.update(detection_without_confidence) for _ in range(4)]
    explicit_confidence_tracker.reset()
    explicit_confidence_results = [explicit_confidence_tracker.update(detection_with_ones_confidence) for _ in range(4)]

    for no_confidence_result, explicit_confidence_result in zip(no_confidence_results, explicit_confidence_results):
        assert len(no_confidence_result) == len(explicit_confidence_result)
        assert no_confidence_result.tracker_id is not None
        assert explicit_confidence_result.tracker_id is not None
        np.testing.assert_array_equal(no_confidence_result.tracker_id, explicit_confidence_result.tracker_id)
        np.testing.assert_array_equal(no_confidence_result.xyxy, explicit_confidence_result.xyxy)


@pytest.mark.parametrize("metric", [GIoU(), DIoU(), CIoU()])
def test_bytetrack_matches_large_float16_box(metric: BaseIoU) -> None:
    """Association with a track prediction must not overflow the detection area."""
    tracker = ByteTrackTracker(iou=metric, minimum_consecutive_frames=1)
    detections = sv.Detections(xyxy=np.array([[20, 30, 620, 430]], dtype=np.float16), confidence=np.array([0.92]))

    tracker.update(detections)
    second = tracker.update(detections)
    third = tracker.update(detections)

    assert second.tracker_id is not None
    assert second.tracker_id[0] >= 0
    np.testing.assert_array_equal(third.tracker_id, second.tracker_id)


def test_bytetrack_no_confidence_spawns_tracks_below_activation_threshold() -> None:
    """Confidence=None must route every detection to Stage 1 even when explicit-low-conf would not spawn.

    Asserts the actual semantic of treating `None` as 1.0: explicit confidences that fall under
    `track_activation_threshold` get suppressed in the low-confidence branch, but the same boxes with `confidence=None`
    still produce confirmed tracker IDs.
    """
    activation_threshold = 0.6
    xyxy_boxes = np.array(
        [
            [100.0, 100.0, 200.0, 200.0],
            [400.0, 400.0, 500.0, 500.0],
        ],
        dtype=np.float32,
    )
    class_ids = np.zeros(len(xyxy_boxes), dtype=int)
    detection_without_confidence = sv.Detections(xyxy=xyxy_boxes.copy(), class_id=class_ids.copy())
    detection_with_low_confidence = sv.Detections(
        xyxy=xyxy_boxes.copy(),
        confidence=np.array([0.2, 0.3], dtype=np.float32),
        class_id=class_ids.copy(),
    )

    no_confidence_tracker = ByteTrackTracker(
        minimum_consecutive_frames=1,
        track_activation_threshold=activation_threshold,
        high_conf_det_threshold=activation_threshold,
    )
    low_confidence_tracker = ByteTrackTracker(
        minimum_consecutive_frames=1,
        track_activation_threshold=activation_threshold,
        high_conf_det_threshold=activation_threshold,
    )

    no_confidence_tracker.reset()
    low_confidence_tracker.reset()
    for _ in range(4):
        no_confidence_result = no_confidence_tracker.update(detection_without_confidence)
        low_confidence_result = low_confidence_tracker.update(detection_with_low_confidence)

    assert no_confidence_result.tracker_id is not None
    assert low_confidence_result.tracker_id is not None
    assert np.all(no_confidence_result.tracker_id >= 0), "confidence=None should spawn confirmed tracks for every box"
    assert np.all(low_confidence_result.tracker_id < 0), (
        "explicit low confidence below activation threshold should NOT spawn tracks"
    )


def test_bytetrack_returns_unmatched_detection_between_thresholds() -> None:
    """A detection whose confidence sits between high_conf_det_threshold and track_activation_threshold must still be
    returned (with tracker_id -1) when it matches no track, not silently dropped."""
    tracker = ByteTrackTracker(
        high_conf_det_threshold=0.6,
        track_activation_threshold=0.7,
    )
    detections = sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0], [200.0, 200.0, 240.0, 240.0]]),
        confidence=np.array([0.50, 0.65, 0.80]),  # low / mid (in the gap) / high
    )

    result = tracker.update(detections)

    assert len(result) == 3, "every detection must be returned, including the mid-confidence one"
    assert result.confidence is not None
    # compare with a tolerance: confidence may be stored as float32
    np.testing.assert_allclose(np.sort(result.confidence), [0.50, 0.65, 0.80], atol=1e-6)
    assert result.tracker_id is not None
    assert np.all(result.tracker_id == -1), "no detection matches a track on the first frame"


def test_bytetrack_all_detections_in_gap() -> None:
    """All detections in [high_conf_det_threshold, track_activation_threshold) return tracker_id=-1.

    When every detection falls in the confidence gap, Stage 2 loop is empty and _spawn_new_tracks processes them all but
    spawns no tracks.
    """
    tracker = ByteTrackTracker(
        high_conf_det_threshold=0.5,
        track_activation_threshold=0.8,
    )
    detections = sv.Detections(
        xyxy=np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]]),
        confidence=np.array([0.55, 0.70]),  # both in gap
    )

    result = tracker.update(detections)

    assert len(result) == 2
    assert result.tracker_id is not None
    assert np.all(result.tracker_id == -1)
    assert len(tracker.tracks) == 0, "no tracks spawned when confidence below activation threshold"


def test_bytetrack_mid_gap_detection_returned_across_frames() -> None:
    """Mid-gap detection (tracker_id=-1) continues to appear in output on frame 2+.

    A regression where a mid-gap detection stops being returned on subsequent frames would not be caught by the single-
    frame test.
    """
    tracker = ByteTrackTracker(
        high_conf_det_threshold=0.6,
        track_activation_threshold=0.7,
    )
    mid_gap_det = sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]),
        confidence=np.array([0.65]),  # in gap
    )

    result_f1 = tracker.update(mid_gap_det)
    result_f2 = tracker.update(mid_gap_det)

    assert len(result_f1) == 1
    assert result_f1.tracker_id is not None
    assert np.all(result_f1.tracker_id == -1)
    assert len(result_f2) == 1
    assert result_f2.tracker_id is not None
    assert np.all(result_f2.tracker_id == -1)


def test_bytetrack_mid_gap_detection_matched_in_stage1() -> None:
    """Mid-gap detection overlapping a confirmed track is matched in Stage 1.

    A detection with confidence in [high_conf_det_threshold, track_activation_threshold)
    qualifies for Stage 1 matching; if it overlaps an existing confirmed track it should
    receive the track's positive tracker_id, not -1.

    Three-frame sequence: frame 1 spawns the track (tracker_id=-1), frame 2 matches and
    promotes it to a positive ID (minimum_consecutive_frames=1), frame 3 presents a
    mid-gap detection that is matched in Stage 1 and receives the same positive ID.
    """
    tracker = ByteTrackTracker(
        high_conf_det_threshold=0.6,
        track_activation_threshold=0.7,
        minimum_consecutive_frames=1,
    )
    box = np.array([[10.0, 10.0, 50.0, 50.0]])

    # Frame 1: high-conf detection spawns a tentative track (tracker_id=-1).
    frame1 = sv.Detections(xyxy=box, confidence=np.array([0.80]))
    result1 = tracker.update(frame1)
    assert len(result1) == 1
    assert result1.tracker_id is not None
    assert result1.tracker_id[0] == -1, "newly spawned track is tentative on frame 1"

    # Frame 2: same high-conf detection matches the track — now 1 consecutive update.
    # minimum_consecutive_frames=1 → track is promoted to a positive ID.
    frame2 = sv.Detections(xyxy=box, confidence=np.array([0.80]))
    result2 = tracker.update(frame2)
    assert len(result2) == 1
    assert result2.tracker_id is not None
    confirmed_id = result2.tracker_id[0]
    assert confirmed_id >= 0, "track promoted to positive ID after minimum_consecutive_frames=1 matches"

    # Frame 3: mid-gap confidence at the same position.
    # conf=0.65 >= high_conf_det_threshold=0.6 → qualifies for Stage 1 matching.
    # Overlaps the confirmed track → matched → receives the track's positive ID.
    frame3 = sv.Detections(xyxy=box, confidence=np.array([0.65]))
    result3 = tracker.update(frame3)

    assert len(result3) == 1
    assert result3.tracker_id is not None
    assert result3.tracker_id[0] == confirmed_id, (
        "mid-gap det matched to confirmed track must receive the track's positive ID, not -1"
    )


def test_bytetrack_calls_iou_in_low_confidence_branch() -> None:
    """ByteTrack must call the configured IoU in its low-confidence association branch."""
    from trackers import ByteTrackTracker

    spy = _TrackingIoU()
    tracker = ByteTrackTracker(
        iou=spy,
        track_activation_threshold=0.5,
        minimum_consecutive_frames=1,
    )

    # Frame 1: establish a confirmed track with high confidence
    frame1 = sv.Detections(
        xyxy=np.array([[0.0, 0.0, 50.0, 50.0]]),
        confidence=np.array([0.9]),
    )
    tracker.update(frame1)

    calls_before = spy.compute_calls

    # Frame 2: same position but LOW confidence (below track_activation_threshold)
    # This should trigger the low-confidence association branch
    frame2 = sv.Detections(
        xyxy=np.array([[2.0, 2.0, 52.0, 52.0]]),
        confidence=np.array([0.3]),  # below threshold -> low-conf branch
    )
    tracker.update(frame2)

    assert spy.compute_calls > calls_before, "ByteTrack should call iou.compute during low-confidence association"


@pytest.mark.parametrize(
    "tracker_cls",
    [SORTTracker, ByteTrackTracker, OCSORTTracker, BoTSORTTracker],
)
def test_default_iou_is_standard_iou(tracker_cls) -> None:
    """Tracker(iou=None) must default to a standard IoU instance."""
    from trackers.utils.iou import IoU

    tracker = tracker_cls()
    assert isinstance(tracker.iou, IoU), (
        f"{tracker_cls.__name__}: expected iou=IoU() by default, got {type(tracker.iou)}"
    )


def test_fuse_score_ordering_preserved_for_signed_iou() -> None:
    """_fuse_score via normalize_for_fusion must preserve ranking for signed variants."""
    from trackers.core.botsort.utils import _fuse_score
    from trackers.utils.iou import GIoU

    # Two pairs: pair A has better GIoU than pair B
    # Pair A: slight negative overlap region -> GIoU = -0.3
    # Pair B: further apart -> GIoU = -0.8
    iou_matrix = np.array([[-0.3, -0.8]])  # shape (1, 2)
    scores = np.array([0.9, 0.9])  # equal scores — ordering must come from IoU

    metric = GIoU()
    normalized = metric.normalize_for_fusion(iou_matrix)
    fused = _fuse_score(normalized, scores)

    # After normalization, pair A should score higher than pair B
    assert fused[0, 0] > fused[0, 1], (
        "normalize_for_fusion + _fuse_score must preserve GIoU ranking: "
        f"pair A ({fused[0, 0]:.3f}) should > pair B ({fused[0, 1]:.3f})"
    )


# ==========================================================================
# 2. Reset contract
# ==========================================================================


def _run_until_confirmed(
    tracker: BaseTracker,
    detection: sv.Detections,
    max_steps: int = 8,
) -> None:
    """Advance tracker until at least one confirmed track exists."""
    for _ in range(max_steps):
        tracker.update(detection)
        if any(t.tracker_id >= 0 for t in tracker.tracks):
            return
    raise AssertionError("expected at least one confirmed track after warmup")


def _run_until_n_confirmed(
    tracker: BaseTracker,
    detection: sv.Detections,
    n: int,
    max_steps: int = 8,
) -> list[int]:
    """Advance tracker until at least n confirmed tracks exist; return their IDs."""
    for _ in range(max_steps):
        tracker.update(detection)
        ids = [int(t.tracker_id) for t in tracker.tracks if t.tracker_id >= 0]
        if len(ids) >= n:
            return ids
    raise AssertionError(f"expected {n} confirmed tracks after {max_steps} steps")


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_reset_clears_tracks_and_restarts_ids(tracker_id: str) -> None:
    """Reset() must clear state and restart tracker IDs from zero."""
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=1)
    det = _detection((100.0, 100.0, 200.0, 200.0))

    _run_until_confirmed(tracker, det)
    assert len(tracker.tracks) > 0

    tracker.reset()

    assert len(tracker.tracks) == 0

    _run_until_confirmed(tracker, det)
    confirmed_ids = [t.tracker_id for t in tracker.tracks if t.tracker_id >= 0]
    assert len(confirmed_ids) > 0
    assert min(confirmed_ids) == 0


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracker_instances_do_not_share_id_allocators(tracker_id: str) -> None:
    """Resetting one tracker instance must not make another instance reuse a live ID."""
    tracker_a = _instantiate(tracker_id, minimum_consecutive_frames=1)
    tracker_b = _instantiate(tracker_id, minimum_consecutive_frames=1)
    tracker_a.reset()

    first_det = _detection((100.0, 100.0, 200.0, 200.0))
    two_dets = _detections(
        [
            (100.0, 100.0, 200.0, 200.0),
            (400.0, 400.0, 500.0, 500.0),
        ]
    )

    _run_until_confirmed(tracker_a, first_det)
    a_ids = [int(t.tracker_id) for t in tracker_a.tracks if t.tracker_id >= 0]
    assert a_ids == [0]

    tracker_b.reset()

    # tracker_b must restart from 0, independent of tracker_a's counter
    _run_until_confirmed(tracker_b, _detection((200.0, 200.0, 300.0, 300.0)))
    b_ids = [int(t.tracker_id) for t in tracker_b.tracks if t.tracker_id >= 0]
    assert b_ids == [0], f"tracker_b should restart from 0 independent of tracker_a, got {b_ids}"

    # tracker_a must continue allocating unique IDs after tracker_b.reset()
    a_ids = _run_until_n_confirmed(tracker_a, two_dets, n=2)
    assert len(a_ids) == len(set(a_ids)), f"tracker_a IDs not unique after tracker_b.reset(): {a_ids}"


def test_cbiou_monotonic_ids_within_single_session() -> None:
    """CBIoUTracker must increment IDs monotonically within one session."""
    tracker = _instantiate("cbiou", minimum_consecutive_frames=1)
    two_dets = _detections(
        [
            (100.0, 100.0, 200.0, 200.0),
            (400.0, 400.0, 500.0, 500.0),
        ]
    )
    ids = _run_until_n_confirmed(tracker, two_dets, n=2)
    assert sorted(ids) == [0, 1], f"expected IDs [0, 1] for first two cbiou tracks, got {ids}"


# ==========================================================================
# 3. Track lifecycle / pruning
# ==========================================================================
#
# ``time_since_update`` is incremented inside ``predict()``, which every
# tracker calls at the top of its update loop for all live tracks.
# Unmatched tracks therefore have their missed-frame clock advanced
# automatically without any explicit call from the tracker.
#
# These tests pin the contract for every concrete tracker:
# 1. A confirmed track is pruned once the scaled ``lost_track_buffer`` is exceeded.
# 2. ``time_since_update`` actually advances when frames are missed.
# 3. A confirmed track survives a short occlusion.
# 4. Tracks spawned after frame 1 start unconfirmed.
# 5. Tracks are confirmed after minimum_consecutive_frames matches.


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_track_spawned_after_frame_one_starts_unconfirmed(tracker_id: str) -> None:
    """A track first seen on frame 2 must start with tracker_id == -1."""
    tracker = _instantiate(
        tracker_id,
        minimum_consecutive_frames=3,
    )
    det = _detection((100.0, 100.0, 200.0, 200.0))

    tracker.update(sv.Detections.empty())  # frame 1
    r2 = tracker.update(det)  # frame 2: spawns track

    assert r2.tracker_id is not None
    assert r2.tracker_id[0] == -1


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_track_confirms_after_minimum_consecutive_frames(tracker_id: str) -> None:
    """Unconfirmed tracks gain real IDs once minimum_consecutive_frames is reached."""
    tracker = _instantiate(
        tracker_id,
        minimum_consecutive_frames=3,
    )
    det = _detection((100.0, 100.0, 200.0, 200.0))

    tracker.update(sv.Detections.empty())  # frame 1
    r2 = tracker.update(det)  # frame 2: spawn, unconfirmed
    assert r2.tracker_id is not None
    assert r2.tracker_id[0] == -1

    tracker.update(det)  # frame 3
    r4 = tracker.update(det)  # frame 4

    assert r4.tracker_id is not None
    assert r4.tracker_id[0] >= 0


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_track_expires_after_buffer(tracker_id: str) -> None:
    """A confirmed track is pruned after maximum_frames_without_update empty frames."""
    tracker = _instantiate(tracker_id)
    bbox = (100.0, 100.0, 200.0, 200.0)

    for _ in range(6):
        tracker.update(_detection(bbox))
    assert len(tracker.tracks) == 1, "track should be alive after warmup"

    buffer = tracker.maximum_frames_without_update
    for _ in range(buffer + 5):
        tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 0, "track should be pruned after maximum_frames_without_update empty frames"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_time_since_update_advances_for_unmatched(tracker_id: str) -> None:
    """`predict()` advances `time_since_update` for unmatched tracks."""
    tracker = _instantiate(tracker_id)
    bbox = (100.0, 100.0, 200.0, 200.0)

    for _ in range(6):
        tracker.update(_detection(bbox))

    for _ in range(5):
        tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 1, "track is still within lost buffer"
    assert tracker.tracks[0].time_since_update == 5, "time_since_update should reflect 5 missed frames"


@pytest.mark.parametrize("tracker_id", [*ALL_TRACKER_IDS, "mcbyte"])
@pytest.mark.parametrize(
    ("miss_timestamp", "recovery_timestamp"),
    [
        pytest.param(6 / 30, 7 / 30, id="distinct-timestamps"),
        pytest.param(5 / 30, 7 / 30, id="duplicate-on-miss"),
        pytest.param(6 / 30, 6 / 30, id="duplicate-on-recovery"),
    ],
)
@pytest.mark.filterwarnings("ignore:.*duplicate timestamp:UserWarning")
def test_miss_restarts_confirmation_streak_with_duplicate_timestamps(
    tracker_id: str, miss_timestamp: float, recovery_timestamp: float
) -> None:
    """Matches before a miss don't count towards the three needed after it, even when prediction is skipped."""
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=3)
    detection = _detection((100.0, 100.0, 150.0, 200.0))
    for frame in range(4):  # leave startup, where some trackers confirm sooner
        tracker.update(sv.Detections.empty(), timestamp=frame / 30)
    for frame in range(4, 6):  # one match short of an ID
        tracker.update(detection, timestamp=frame / 30)

    tracker.update(sv.Detections.empty(), timestamp=miss_timestamp)
    timestamps = [recovery_timestamp, 8 / 30, 9 / 30]
    ids = [int(tracker.update(detection, timestamp=timestamp).tracker_id[0]) for timestamp in timestamps]

    assert ids == [-1, -1, 0]


@pytest.mark.parametrize("tracker_id", [*ALL_TRACKER_IDS, "mcbyte"])
@pytest.mark.filterwarnings("ignore:.*duplicate timestamp:UserWarning")
def test_confirmed_track_keeps_id_after_miss_on_duplicate_timestamp(tracker_id: str) -> None:
    """A miss that adds no elapsed time leaves a confirmed track alive, even without a lost-track buffer."""
    tracker = _instantiate(tracker_id, minimum_consecutive_frames=1, lost_track_buffer=0)
    detection = _detection((100.0, 100.0, 150.0, 200.0))
    for frame in range(4):
        tracker.update(detection, timestamp=frame / 30)

    tracker.update(sv.Detections.empty(), timestamp=3 / 30)
    recovered = tracker.update(detection, timestamp=4 / 30)

    assert recovered.tracker_id is not None
    assert recovered.tracker_id.tolist() == [0]


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_track_survives_short_occlusion(tracker_id: str) -> None:
    """A confirmed track stays alive across a short detection gap."""
    tracker = _instantiate(tracker_id)
    bbox = (100.0, 100.0, 200.0, 200.0)

    for _ in range(6):
        tracker.update(_detection(bbox))
    confirmed_id = tracker.tracks[0].tracker_id
    assert confirmed_id != -1, "track should be confirmed after warmup"

    for _ in range(3):
        tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].tracker_id == confirmed_id, "confirmed track must survive a short gap"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_track_survives_exact_lost_buffer_boundary(tracker_id: str) -> None:
    """lost_track_buffer=N keeps a confirmed track alive for exactly N missed frames."""
    tracker = _instantiate(
        tracker_id,
        lost_track_buffer=3,
        frame_rate=30,
        minimum_consecutive_frames=1,
    )
    bbox = (100.0, 100.0, 200.0, 200.0)

    _run_until_confirmed(tracker, _detection(bbox))

    for _ in range(tracker.maximum_frames_without_update):
        tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 1, "track must survive through the full lost buffer"
    assert tracker.tracks[0].time_since_update == tracker.maximum_frames_without_update

    tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 0, "track must expire after the lost buffer is exceeded"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_low_frame_rate_lost_buffer_rounds_up_to_one_frame(tracker_id: str) -> None:
    """Low-FPS scaling must not floor a positive lost_track_buffer to zero."""
    tracker = _instantiate(
        tracker_id,
        lost_track_buffer=1,
        frame_rate=10,
        minimum_consecutive_frames=1,
    )
    bbox = (100.0, 100.0, 200.0, 200.0)

    assert tracker.maximum_frames_without_update == 1

    _run_until_confirmed(tracker, _detection(bbox))
    tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 1, "one requested missed frame must be preserved"
    assert tracker.tracks[0].time_since_update == 1

    tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 0, "track expires once the one-frame buffer is exceeded"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_zero_lost_buffer_expires_on_first_missed_frame(tracker_id: str) -> None:
    """lost_track_buffer=0 is an explicit no-grace-period configuration."""
    tracker = _instantiate(
        tracker_id,
        lost_track_buffer=0,
        frame_rate=30,
        minimum_consecutive_frames=1,
    )
    bbox = (100.0, 100.0, 200.0, 200.0)

    assert tracker.maximum_frames_without_update == 0

    _run_until_confirmed(tracker, _detection(bbox))
    assert len(tracker.tracks) == 1

    tracker.update(sv.Detections.empty())

    assert len(tracker.tracks) == 0, "zero buffer must prune on the first missed frame"


@pytest.mark.parametrize(
    "lost_track_buffer,frame_rate,expected",
    [
        pytest.param(30, 30, 30, id="baseline_30fps"),
        pytest.param(30, 60, 60, id="double_fps"),
        pytest.param(30, 120, 120, id="quad_fps"),
        pytest.param(3, 15, 2, id="ceil_over_int_noninteger"),
        pytest.param(5, 10, 2, id="ceil_fraction"),
        pytest.param(1, 10, 1, id="low_fps_min_one"),
        pytest.param(0, 30, 0, id="zero_buffer_passthrough"),
    ],
)
def test_compute_maximum_frames_without_update_scaling(
    lost_track_buffer: int,
    frame_rate: float,
    expected: int,
) -> None:
    """_compute_maximum_frames_without_update uses ceil; non-integer intermediates round up."""
    result = BaseTracker._compute_maximum_frames_without_update(lost_track_buffer, frame_rate)
    assert result == expected


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"lost_track_buffer": -1}, id="negative_buffer"),
        pytest.param({"frame_rate": 0}, id="zero_frame_rate"),
        pytest.param({"frame_rate": -30}, id="negative_frame_rate"),
        pytest.param({"frame_rate": float("inf")}, id="inf_frame_rate"),
        pytest.param({"frame_rate": float("nan")}, id="nan_frame_rate"),
        pytest.param({"frame_rate": float("-inf")}, id="neg_inf_frame_rate"),
    ],
)
def test_lost_buffer_configuration_rejects_invalid_values(
    tracker_id: str,
    kwargs: dict[str, int | float],
) -> None:
    """Non-negative lost_track_buffer and positive finite frame_rate are required."""
    with pytest.raises(ValueError):
        _instantiate(tracker_id, **kwargs)


# ==========================================================================
# 4. tracked_objects property
# ==========================================================================
#
# Verifies that all concrete trackers expose alive tracks via the
# ``tracked_objects`` property as ``sv.Detections`` with Kalman-predicted
# boxes and stable tracker IDs, including the critical occlusion-survival
# scenario that motivates the feature.


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracked_objects_empty_before_update(tracker_id: str) -> None:
    """Before the first update, no tracked objects are exposed."""
    tracker = _instantiate(tracker_id)

    result = tracker.tracked_objects
    assert len(result) == 0
    assert result.tracker_id is not None
    assert result.tracker_id.size == 0
    assert result.tracker_id.dtype.kind == "i"
    assert result.confidence is None
    assert result.class_id is None


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracked_objects_exposes_mature_track(tracker_id: str) -> None:
    """After enough consistent frames the track is mature and visible."""
    tracker = _instantiate(tracker_id)
    bbox = (100.0, 100.0, 200.0, 200.0)

    for _ in range(6):
        tracker.update(_detection(bbox))

    exposed = tracker.tracked_objects
    assert len(exposed) == 1
    assert exposed.tracker_id is not None
    assert exposed.tracker_id[0] != -1
    pred = exposed.xyxy[0]
    assert np.allclose(pred, np.array(bbox), atol=10.0), f"predicted box {pred} drifted far from input {bbox}"
    assert exposed.confidence is None
    assert exposed.class_id is None
    assert exposed.xyxy.dtype == np.float32
    assert exposed.tracker_id.dtype.kind == "i"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracked_objects_multiple_simultaneous_tracks(tracker_id: str) -> None:
    """Two mature, simultaneous tracks are both exposed with valid IDs."""
    tracker = _instantiate(tracker_id)

    detections = sv.Detections(
        xyxy=np.array(
            [[10.0, 10.0, 50.0, 50.0], [200.0, 200.0, 300.0, 300.0]],
            dtype=np.float32,
        ),
        confidence=np.array([0.95, 0.95], dtype=np.float32),
        class_id=np.array([0, 0], dtype=int),
    )

    for _ in range(6):
        tracker.update(detections)

    exposed = tracker.tracked_objects
    assert len(exposed) == 2
    assert exposed.xyxy.shape == (2, 4)

    assert exposed.tracker_id is not None
    tracker_ids = exposed.tracker_id
    assert tracker_ids.shape == (2,)
    assert np.all(tracker_ids >= 0)
    assert len(set(map(int, tracker_ids))) == 2


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracked_objects_survives_occlusion(tracker_id: str) -> None:
    """Track stays in tracked_objects while absent from update() during occlusion."""
    tracker = _instantiate(tracker_id, lost_track_buffer=5, frame_rate=30)
    bbox = (100.0, 100.0, 200.0, 200.0)

    for _ in range(6):
        tracker.update(_detection(bbox))

    update_result = tracker.update(sv.Detections.empty())
    assert len(update_result) == 0, "update() must not return occluded track"

    exposed = tracker.tracked_objects
    assert len(exposed) == 1, "tracked_objects must keep alive-but-occluded track"
    assert exposed.tracker_id is not None
    assert exposed.tracker_id[0] != -1
    assert np.all(np.isfinite(exposed.xyxy)), "Kalman prediction must be finite"


@pytest.mark.parametrize("tracker_id", ALL_TRACKER_IDS)
def test_tracked_objects_expires_after_buffer(tracker_id: str) -> None:
    """Track is removed from tracked_objects once lost_track_buffer is exceeded."""
    tracker = _instantiate(tracker_id, lost_track_buffer=3, frame_rate=30)
    bbox = (100.0, 100.0, 200.0, 200.0)

    for _ in range(6):
        tracker.update(_detection(bbox))

    max_f = tracker.maximum_frames_without_update
    for _ in range(max_f + 1):
        tracker.update(sv.Detections.empty())

    assert len(tracker.tracked_objects) == 0, "track must expire after buffer exceeded"


def _behind_pillar(frame: int) -> sv.Detections:
    """A person walking right behind a pillar that starts at x=600, 7 px per frame."""
    x1, x2 = 200.0 + 7 * frame, 270.0 + 7 * frame
    if x1 >= 592.0:
        return sv.Detections.empty()
    # The pillar hides the leading edge first, so the visible box shrinks before it disappears.
    return _detection((x1, 250.0, 600.0 if x1 < 600.0 < x2 else x2, 430.0))


@pytest.mark.parametrize(
    ("tracker_id", "kwargs"),
    [
        *[pytest.param(tracker_id, {}, id=tracker_id) for tracker_id in ALL_TRACKER_IDS],
        # McByte is not in ALL_TRACKER_IDS but runs mask-free on a base install.
        pytest.param("mcbyte", {}, id="mcbyte"),
        pytest.param("sort", {"state_estimator_class": XCYCWHStateEstimator}, id="sort-xcycwh"),
        pytest.param("ocsort", {"state_estimator_class": XYXYStateEstimator}, id="ocsort-xyxy"),
    ],
)
def test_tracked_objects_boxes_stay_valid_behind_pillar(tracker_id: str, kwargs: dict[str, object]) -> None:
    """A box that was shrinking when its object disappeared behind a pillar is never returned inverted."""
    tracker = _instantiate(tracker_id, **kwargs)
    exposed_while_hidden = 0

    for frame in range(75):
        detections = _behind_pillar(frame)
        tracker.update(detections)

        boxes = tracker.tracked_objects.xyxy
        assert np.all(boxes[:, 2:] > boxes[:, :2]), f"frame {frame}: inverted box {boxes}"
        if not len(detections):
            exposed_while_hidden += len(boxes)

    assert exposed_while_hidden, "the hidden track was never exposed, so nothing was checked"


@pytest.mark.parametrize("tracker_id", ["sort", "bytetrack"])
def test_reading_tracked_objects_does_not_change_tracking(tracker_id: str) -> None:
    """Reading the property changes neither the filter state nor later update() results."""
    read, unread = _instantiate(tracker_id), _instantiate(tracker_id)
    came_back = [_detection((540.0, 250.0, 600.0, 430.0))] * 5
    crossed_frames = 0

    for detections in [_behind_pillar(frame) for frame in range(65)] + came_back:
        result, expected = read.update(detections), unread.update(detections)
        _ = read.tracked_objects

        np.testing.assert_array_equal(result.xyxy, expected.xyxy)
        np.testing.assert_array_equal(result.tracker_id, expected.tracker_id)
        assert len(read.tracks) == len(unread.tracks)
        for track, other in zip(read.tracks, unread.tracks):
            np.testing.assert_array_equal(track.state_estimator.kf.state, other.state_estimator.kf.state)
        crossed_frames += any(track.get_state_bbox()[2] < track.get_state_bbox()[0] for track in read.tracks)

    assert crossed_frames, "no filter state ever crossed, so nothing was checked"


@pytest.mark.parametrize(
    ("origin", "expected_size"),
    [
        pytest.param(300.0, 2**-10, id="normal-coordinate"),
        pytest.param(2000.0, 2**-10, id="hd-coordinate"),
        pytest.param(8000.0, 2**-10, id="8k-coordinate"),
        pytest.param(40000.0, 2**-8, id="positive-rounding-collapse"),
        pytest.param(-40000.0, 2**-8, id="negative-rounding-collapse"),
        pytest.param(float(np.finfo(np.float32).max), float(2**104), id="positive-float32-limit"),
        pytest.param(-float(np.finfo(np.float32).max), float(2**104), id="negative-float32-limit"),
    ],
)
def test_tracked_objects_uncrosses_only_crossed_box(origin: float, expected_size: float) -> None:
    """Return the rounded target span or one float32 step and preserve other boxes."""
    tracker = SORTTracker(minimum_consecutive_frames=1)
    detections = _detections([(10.3, 20.7, 50.1, 90.9), (200.0, 200.0, 300.0, 300.0)])
    tracker.update(detections)
    tracker.update(detections)
    normal, crossed = tracker.tracks
    crossed.state_estimator.kf.state[:4, 0] = [origin + 10.0, origin + 40.0, origin - 10.0, origin + 30.0]

    with np.errstate(over="raise"):
        boxes = tracker.tracked_objects.xyxy

    np.testing.assert_array_equal(boxes[0], normal.get_state_bbox().astype(np.float32))
    assert boxes.dtype == np.float32
    repaired = boxes[1].astype(np.float64)
    np.testing.assert_allclose((repaired[:2] + repaired[2:]) / 2, [origin, origin + 35.0], atol=0.01)
    np.testing.assert_array_equal(repaired[2:] - repaired[:2], [expected_size, expected_size])


@pytest.mark.parametrize(
    ("state", "repaired_axis", "centre"),
    [
        pytest.param((40010.0, 20.0, 39990.0, 30.0), 0, 40000.0, id="crossed-x"),
        pytest.param((20.0, -39990.0, 30.0, -40010.0), 1, -40000.0, id="crossed-y"),
        pytest.param((40000.0, 20.0, 40000.0, 30.0), 0, 40000.0, id="coincident-x"),
        pytest.param((2.1e38, 20.0, 2.0e38, 30.0), 0, 2.05e38, id="large-finite-crossed-x"),
        pytest.param((2.0e38, 30.0, 2.1e38, 20.0), 1, 25.0, id="large-finite-ordered-x"),
    ],
)
def test_tracked_objects_preserves_ordered_axis_during_repair(
    state: tuple[float, float, float, float], repaired_axis: int, centre: float
) -> None:
    """Repair one finite axis without changing the other axis or overflowing."""
    tracker = SORTTracker(minimum_consecutive_frames=1)
    detection = _detection((10.0, 20.0, 60.0, 90.0))
    tracker.update(detection)
    tracker.update(detection)
    (track,) = tracker.tracks
    track.state_estimator.kf.state[:4, 0] = state

    with np.errstate(over="raise"):
        (box,) = tracker.tracked_objects.xyxy

    ordered_axis = 1 - repaired_axis
    ordered_edges = [ordered_axis, ordered_axis + 2]
    np.testing.assert_array_equal(box[ordered_edges], np.asarray(state, dtype=np.float32)[ordered_edges])
    lower, upper = box[repaired_axis::2]
    assert np.isfinite([lower, upper]).all()
    assert lower < upper
    np.testing.assert_allclose((float(lower) + float(upper)) / 2.0, centre, rtol=1e-7)


# ==========================================================================
# 5. Tracker-specific contracts
# ==========================================================================


def test_bytetrack_consecutive_counter_resets_on_miss() -> None:
    """ByteTrack resets the consecutive-update counter after a missed frame."""
    tracker = ByteTrackTracker(minimum_consecutive_frames=2, lost_track_buffer=30)
    bbox = (100.0, 100.0, 200.0, 200.0)

    tracker.update(_detection(bbox))
    assert tracker.tracks[0].number_of_successful_consecutive_updates == 1
    assert tracker.tracks[0].tracker_id == -1

    tracker.tracks[0].predict()

    tracker.update(_detection(bbox))
    assert tracker.tracks[0].number_of_successful_consecutive_updates == 1
    assert tracker.tracks[0].tracker_id == -1


@pytest.mark.parametrize("miss_timestamp", [pytest.param(1 / 30, id="distinct"), pytest.param(0.0, id="duplicate")])
@pytest.mark.filterwarnings("ignore:.*duplicate timestamp:UserWarning")
def test_bytetrack_keeps_track_without_id_on_first_miss(miss_timestamp: float) -> None:
    """With one required frame, a track matched only once survives one miss and gets its ID on the next match."""
    tracker = ByteTrackTracker(minimum_consecutive_frames=1)
    detection = _detection((100.0, 100.0, 200.0, 200.0))
    tracker.update(detection, timestamp=0.0)

    tracker.update(sv.Detections.empty(), timestamp=miss_timestamp)
    result = tracker.update(detection, timestamp=2 / 30)

    assert result.tracker_id is not None
    assert result.tracker_id.tolist() == [0]


@pytest.mark.parametrize(
    "miss_timestamps",
    [
        pytest.param((1 / 30, 2 / 30), id="distinct-timestamps"),
        pytest.param((0.0, 1 / 30), id="duplicate-on-first-miss"),
        pytest.param((1 / 30, 1 / 30), id="duplicate-on-second-miss"),
    ],
)
@pytest.mark.filterwarnings("ignore:.*duplicate timestamp:UserWarning")
def test_bytetrack_drops_track_without_id_on_second_miss(miss_timestamps: tuple[float, float]) -> None:
    """A track matched only once is gone after two misses, so its object starts again without an ID."""
    tracker = ByteTrackTracker(minimum_consecutive_frames=1)
    detection = _detection((100.0, 100.0, 200.0, 200.0))
    tracker.update(detection, timestamp=0.0)

    for timestamp in miss_timestamps:
        tracker.update(sv.Detections.empty(), timestamp=timestamp)
    result = tracker.update(detection, timestamp=3 / 30)

    assert result.tracker_id is not None
    assert result.tracker_id.tolist() == [-1]


def test_sort_trackers_property_emits_future_warning() -> None:
    """Accessing deprecated .trackers must emit FutureWarning with correct message."""
    tracker = SORTTracker(minimum_consecutive_frames=1)
    with pytest.warns(FutureWarning, match=r"deprecated since v2\.5"):
        result = tracker.trackers
    assert result is tracker.tracks
    assert isinstance(type(tracker).__dict__["trackers"], property)


def test_ocsort_tracks_large_float16_box() -> None:
    """The first prediction must stay finite when the box area exceeds float16."""
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    detections = sv.Detections(xyxy=np.array([[20, 30, 620, 430]], dtype=np.float16))

    tracker.update(detections)
    result = tracker.update(detections)

    assert result.tracker_id is not None
    assert result.tracker_id[0] >= 0


def test_ocsort_returns_low_confidence_detections() -> None:
    """A detection below high_conf_det_threshold must still be returned (tracker_id=-1), not silently dropped.

    OC-SORT excludes low-confidence detections from association/spawning entirely (it has no ByteTrack-style low-
    confidence recovery stage), but the output must still include one row per input detection, matching the documented
    update() contract and the behaviour of SORT/ByteTrack. BoT-SORT/CBIoU/McByte are stricter -- they discard detections
    with confidence <= 0.1 outright. Per-detection metadata (`class_id`, custom `data` entries) must ride along on the
    low-confidence rows too: the output is built by indexing back into the caller's `sv.Detections`, not rebuilt from
    boxes alone.
    """
    tracker = OCSORTTracker(high_conf_det_threshold=0.6)
    detections = sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 140.0, 140.0], [200.0, 200.0, 240.0, 240.0]]),
        confidence=np.array([0.3, 0.5, 0.9]),  # 2 below threshold, 1 above
        class_id=np.array([7, 8, 9]),
        data={"source": np.array(["cam-a", "cam-b", "cam-c"])},
    )

    result = tracker.update(detections)

    assert len(result) == 3, "every input detection must be returned, including low-confidence ones"
    assert result.confidence is not None
    np.testing.assert_allclose(np.sort(result.confidence), [0.3, 0.5, 0.9], atol=1e-6)
    assert result.tracker_id is not None
    assert np.all(result.tracker_id == -1), "nothing matches a track yet on the first frame"

    # Output rows may be reordered; input confidences are strictly ascending, so sorting by
    # confidence restores input order and lets per-row metadata be compared position by position.
    input_order = np.argsort(result.confidence)
    assert result.class_id is not None
    np.testing.assert_array_equal(result.class_id[input_order], [7, 8, 9])
    np.testing.assert_array_equal(result.data["source"][input_order], ["cam-a", "cam-b", "cam-c"])


def test_ocsort_low_confidence_detection_returned_across_frames() -> None:
    """Low-confidence detection (tracker_id=-1) keeps appearing in output on frame 2+, and never spawns a track.

    A regression where a low-confidence detection stops being returned on subsequent frames would not be caught by the
    single-frame test above.
    """
    tracker = OCSORTTracker(high_conf_det_threshold=0.6)
    low_conf_det = sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]),
        confidence=np.array([0.3]),
    )

    result_f1 = tracker.update(low_conf_det)
    result_f2 = tracker.update(low_conf_det)

    assert len(result_f1) == 1
    assert result_f1.tracker_id is not None
    assert np.all(result_f1.tracker_id == -1)
    assert len(result_f2) == 1
    assert result_f2.tracker_id is not None
    assert np.all(result_f2.tracker_id == -1)
    assert len(tracker.tracks) == 0, "low-confidence detections never spawn a track"


def test_ocsort_high_confidence_detection_unaffected_by_low_confidence_row() -> None:
    """A high-confidence detection is tracked normally even with a low-confidence detection present every frame.

    The low-confidence detection deliberately sits at input index 0, leaving the high-confidence one at index 1. Keep
    that order: it makes ``high_indices == [1]``, so the association/spawn path must apply a real ``high_indices[col]``
    remap instead of an identity no-op.
    """
    tracker = OCSORTTracker(high_conf_det_threshold=0.6, minimum_consecutive_frames=2)
    high_box = (100.0, 100.0, 200.0, 200.0)
    low_box = (10.0, 10.0, 50.0, 50.0)
    detections = sv.Detections(
        xyxy=np.array([low_box, high_box]),
        confidence=np.array([0.3, 0.9]),
    )

    tracker.update(detections)
    result = tracker.update(detections)

    assert len(result) == 2
    assert result.tracker_id is not None
    assert result.confidence is not None
    high_row = int(np.argmax(result.confidence))
    low_row = int(np.argmin(result.confidence))
    assert result.tracker_id[high_row] >= 0, "high-confidence detection should be a confirmed track after 2 frames"
    assert result.tracker_id[low_row] == -1, "low-confidence detection is never associated or spawned"
    np.testing.assert_allclose(result.xyxy[high_row], high_box)
    np.testing.assert_allclose(result.xyxy[low_row], low_box)


def test_ocsort_none_confidence_bypasses_threshold_entirely() -> None:
    """With confidence=None, every detection is high-confidence regardless of high_conf_det_threshold's value.

    A threshold above 1.0 is never satisfied by the fabricated 1.0 default, so a naive `default_confidences(...) >=
    threshold` comparison would push every detection into the never-associated low-confidence path. That would silently
    change behaviour relative to develop HEAD, where the filter is skipped entirely (not compared) when
    `detections.confidence is None`.
    """
    tracker = OCSORTTracker(high_conf_det_threshold=1.5, minimum_consecutive_frames=1)
    detections = sv.Detections(xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]))

    result_f1 = tracker.update(detections)
    result_f2 = tracker.update(detections)

    assert result_f1.tracker_id is not None
    assert result_f1.tracker_id[0] == -1, "immature on the first frame"
    assert result_f2.tracker_id is not None
    assert result_f2.tracker_id[0] >= 0, "confirmed track by the second frame -- threshold was bypassed, not applied"


def test_ocsort_confidence_equal_to_threshold_is_high_confidence() -> None:
    """A detection with confidence exactly equal to high_conf_det_threshold is high-confidence (`>=`, not `>`)."""
    tracker = OCSORTTracker(high_conf_det_threshold=0.6, minimum_consecutive_frames=1)
    detections = sv.Detections(
        xyxy=np.array([[10.0, 10.0, 50.0, 50.0]]),
        confidence=np.array([0.6]),
    )

    result_f1 = tracker.update(detections)
    result_f2 = tracker.update(detections)

    assert len(tracker.tracks) == 1, "confidence == threshold must spawn a track, not stay in the low path"
    assert result_f1.tracker_id is not None and result_f1.tracker_id[0] == -1, "immature on the first frame"
    assert result_f2.tracker_id is not None and result_f2.tracker_id[0] >= 0, "confirmed by the second frame"


def test_ocsort_low_confidence_detection_never_recovered_via_overlap() -> None:
    """A low-confidence detection overlapping a confirmed track's box is still never associated to it.

    OC-SORT has no ByteTrack-style low-confidence recovery stage: low-confidence
    detections must stay out of both the primary (OCM) and second-chance (OCR)
    association passes even when they would win on IoU alone.
    """
    tracker = OCSORTTracker(high_conf_det_threshold=0.6, minimum_consecutive_frames=1, lost_track_buffer=30)
    box = (100.0, 100.0, 200.0, 200.0)
    high_conf_det = sv.Detections(xyxy=np.array([box]), confidence=np.array([0.9]))
    tracker.update(high_conf_det)  # confirm a track at `box`

    # Track goes unmatched this frame (no detections at all), then a low-confidence
    # detection at the *same* box arrives -- perfect IoU, but confidence is too low.
    tracker.update(sv.Detections.empty())
    low_conf_same_box = sv.Detections(xyxy=np.array([box]), confidence=np.array([0.1]))
    result = tracker.update(low_conf_same_box)

    assert result.tracker_id is not None
    assert result.tracker_id[0] == -1, "perfect IoU overlap must not recover a low-confidence detection"


def test_ocsort_ocr_recovery_remaps_reordered_detection_index() -> None:
    """A track recovered by the second-chance (OCR) pass must be reported on the *input* detection row.

    OCR indexes into the high-confidence subset, so its output rows go through the ``high_indices[col]`` remap. Putting
    the high-confidence detection at input index 1 -- behind a low-confidence row -- makes that remap non-trivial (every
    other OC-SORT test leaves it an identity no-op at index 0), so a bug emitting the local subset index would attach
    the recovered tracker_id to the wrong detection.
    """
    tracker = OCSORTTracker(high_conf_det_threshold=0.6, minimum_consecutive_frames=1, lost_track_buffer=30)
    spawn_box = (100.0, 100.0, 200.0, 200.0)
    last_seen_box = (140.0, 100.0, 240.0, 200.0)
    low_conf_box = (500.0, 500.0, 560.0, 560.0)
    tracker.update(sv.Detections(xyxy=np.array([spawn_box]), confidence=np.array([0.9])))
    tracker.update(sv.Detections(xyxy=np.array([last_seen_box]), confidence=np.array([0.9])))
    # Missed frame: the Kalman prediction keeps moving and overshoots `last_seen_box`, so next
    # frame the primary (OCM) pass falls under the IoU threshold and only OCR can recover.
    tracker.update(sv.Detections.empty())

    # Object reappears exactly where it was last *observed*, but now at input index 1.
    result = tracker.update(
        sv.Detections(
            xyxy=np.array([low_conf_box, last_seen_box]),
            confidence=np.array([0.3, 0.9]),
        )
    )

    assert len(result) == 2, "both input detections must be returned"
    assert result.tracker_id is not None
    assert result.confidence is not None
    recovered_row = int(np.argmax(result.tracker_id))
    assert result.tracker_id[recovered_row] >= 0, "the drifted track must be recovered by the OCR pass"
    np.testing.assert_allclose(result.xyxy[recovered_row], last_seen_box)
    np.testing.assert_allclose(result.confidence[recovered_row], 0.9)
    assert len(tracker.tracks) == 1, "the low-confidence row must not spawn a second track"


# ==========================================================================
# 6. Non-finite detections
# ==========================================================================

# McByte is not in ALL_TRACKER_IDS but runs mask-free on a base install, and its update() needs the same guard.
_NON_FINITE_TRACKER_IDS = [*ALL_TRACKER_IDS, "mcbyte"]
_WARMUP_TIMESTAMPS = (0.0, 0.04)
_BAD_TIMESTAMP = 0.08
_BACKWARDS_TIMESTAMP = 0.02
_NEXT_TIMESTAMP = 0.12
_TRACKED_BOX = (10.0, 10.0, 50.0, 50.0)


def _warmed_up_tracker(tracker_id: str) -> BaseTracker:
    """Build a tracker holding one confirmed track after two timestamped frames."""
    kwargs: dict[str, object] = {"minimum_consecutive_frames": 1}
    if tracker_id in ("botsort", "mcbyte"):
        kwargs["enable_cmc"] = False
    tracker = _instantiate(tracker_id, **kwargs)
    for timestamp in _WARMUP_TIMESTAMPS:
        tracker.update(_detection(_TRACKED_BOX), timestamp=timestamp)
    assert len(tracker.tracks) == 1
    return tracker


def _frame_with_bad_row(coordinate: float, confidence: float) -> sv.Detections:
    """A valid detection on the track plus one row whose x_min is ``coordinate``.

    The bad value is written after construction: supervision>=0.31 rejects non-finite boxes in
    ``sv.Detections(...)``, but not boxes changed in place, which is how they can still reach a tracker.
    """
    detections = sv.Detections(
        xyxy=np.array([_TRACKED_BOX, _TRACKED_BOX], dtype=np.float32),
        confidence=np.array([0.9, confidence], dtype=np.float32),
        class_id=np.zeros(2, dtype=int),
    )
    detections.xyxy[1, 0] = coordinate
    return detections


def _state_snapshot(tracker: BaseTracker) -> tuple[list[tuple[int, int, int]], float | None, int]:
    """Capture the per-track counters, timestamp anchor and ID counter that a failed update must not move."""
    tracks = [(t.time_since_update, t.age, t.tracker_id) for t in tracker.tracks]
    return tracks, tracker._last_timestamp, tracker._next_track_id


@pytest.mark.parametrize("tracker_id", _NON_FINITE_TRACKER_IDS)
@pytest.mark.parametrize("coordinate", [pytest.param(float("nan"), id="nan"), pytest.param(float("inf"), id="inf")])
@pytest.mark.parametrize(
    "confidence", [pytest.param(0.9, id="high-confidence"), pytest.param(0.1, id="low-confidence")]
)
class TestNonFiniteDetections:
    """``update()`` rejects non-finite boxes before any tracker state is advanced."""

    def test_raises_value_error(self, tracker_id: str, coordinate: float, confidence: float) -> None:
        tracker = _warmed_up_tracker(tracker_id)

        with pytest.raises(ValueError, match="non-finite"):
            tracker.update(_frame_with_bad_row(coordinate, confidence), timestamp=_BAD_TIMESTAMP)

    def test_raises_when_update_would_be_skipped(self, tracker_id: str, coordinate: float, confidence: float) -> None:
        tracker = _warmed_up_tracker(tracker_id)

        with pytest.raises(ValueError, match="non-finite"):
            tracker.update(_frame_with_bad_row(coordinate, confidence), timestamp=_BACKWARDS_TIMESTAMP)

    def test_leaves_track_state_untouched(self, tracker_id: str, coordinate: float, confidence: float) -> None:
        tracker = _warmed_up_tracker(tracker_id)
        expected = _state_snapshot(tracker)

        with pytest.raises(ValueError, match="non-finite"):
            tracker.update(_frame_with_bad_row(coordinate, confidence), timestamp=_BAD_TIMESTAMP)

        assert _state_snapshot(tracker) == expected

    def test_next_frame_matches_control_tracker(self, tracker_id: str, coordinate: float, confidence: float) -> None:
        tracker = _warmed_up_tracker(tracker_id)
        control = _warmed_up_tracker(tracker_id)
        with pytest.raises(ValueError, match="non-finite"):
            tracker.update(_frame_with_bad_row(coordinate, confidence), timestamp=_BAD_TIMESTAMP)

        result = tracker.update(_detection(_TRACKED_BOX), timestamp=_NEXT_TIMESTAMP)
        expected = control.update(_detection(_TRACKED_BOX), timestamp=_NEXT_TIMESTAMP)

        assert result.tracker_id is not None
        assert expected.tracker_id is not None
        np.testing.assert_array_equal(result.tracker_id, expected.tracker_id)
        np.testing.assert_array_equal(result.xyxy, expected.xyxy)
        assert _state_snapshot(tracker) == _state_snapshot(control)


# ==========================================================================
# 7. Constructor settings and missing frames
# ==========================================================================

# McByte is not in ALL_TRACKER_IDS but shares the constructor checks.
_SETTINGS_TRACKER_IDS = [*ALL_TRACKER_IDS, "mcbyte"]
_CONFIDENCE_SETTINGS = ("track_activation_threshold", "high_conf_det_threshold")


def _tracker_settings(tracker_id: str) -> list[str]:
    """Names of the constructor parameters of a registered tracker."""
    import trackers  # noqa: F401 - triggers auto-registration

    info = BaseTracker._lookup_tracker(tracker_id)
    assert info is not None
    return list(info.parameters)


def _out_of_range_settings() -> list[Any]:
    """Every (tracker, setting, value) that is accepted but outside the useful range of that setting."""
    cases = []
    for tracker_id in _SETTINGS_TRACKER_IDS:
        for name in _tracker_settings(tracker_id):
            values: tuple[float, ...] = ()
            if name in _CONFIDENCE_SETTINGS:
                # McByte already rejects a high_conf_det_threshold at or below its 0.1 discard floor.
                rejects_negative = tracker_id == "mcbyte" and name == "high_conf_det_threshold"
                values = (60, float("nan")) if rejects_negative else (60, -0.1, float("nan"))
            elif name.startswith("minimum_iou_threshold"):
                values = (7, float("nan"))
            elif name == "minimum_consecutive_frames":
                values = (0, -1)
            cases += [pytest.param(tracker_id, name, value, id=f"{tracker_id}-{name}-{value}") for value in values]
    return cases


class _DuckTypedIoU:
    """IoU metric with the two methods that trackers call, but without the ``BaseIoU`` parent."""

    def compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        return IoU().compute(boxes_1, boxes_2)

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        return similarity_matrix


class _ForwardingEstimator:
    """State estimator that forwards everything to a real one, without the ``BaseStateEstimator`` parent."""

    def __init__(self, bbox: np.ndarray) -> None:
        self._wrapped = XYXYStateEstimator(bbox)

    # Read from the class by the batched update of SORT and ByteTrack, so it cannot be forwarded.
    def update(self, bbox: np.ndarray | None) -> None:
        self._wrapped.update(bbox)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


class _EstimatorFromNew:
    """Class that is only a factory: calling it returns an estimator of another class."""

    def __new__(cls, bbox: np.ndarray) -> XYXYStateEstimator:  # type: ignore[misc]
        return XYXYStateEstimator(bbox)


class _EstimatorFromMetaclass(type):
    """Metaclass whose classes build a ready-made estimator when they are called."""

    def __call__(cls, bbox: np.ndarray) -> XYXYStateEstimator:
        return XYXYStateEstimator(bbox)


class _EstimatorWithInstanceMethods:
    """State estimator that gets its methods in ``__init__``, so the class itself does not show them."""

    def __init__(self, bbox: np.ndarray) -> None:
        wrapped = XYXYStateEstimator(bbox)
        for name in dir(wrapped):
            if not name.startswith("_"):
                setattr(self, name, getattr(wrapped, name))


class _EstimatorWithoutFrozenState:
    """State estimator with all that trackers use, except what OC-SORT needs to restore a lost track."""

    def __init__(self, bbox: np.ndarray) -> None:
        self._wrapped = XYXYStateEstimator(bbox)
        self.kf = self._wrapped.kf
        self.predict = self._wrapped.predict
        self.state_to_bbox = self._wrapped.state_to_bbox
        self.set_kf_covariances = self._wrapped.set_kf_covariances

    def update(self, bbox: np.ndarray | None) -> None:
        self._wrapped.update(bbox)


class _IoUWithoutCallableCompute:
    """Object whose ``compute`` is a value, not a method."""

    compute = 0.5
    normalize_for_fusion = 0.5


class _StaticIoU:
    """Metric that is used as a class, without an instance."""

    @staticmethod
    def compute(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        return IoU().compute(boxes_1, boxes_2)


class _ComputeFromMetaclass(type):
    """Metaclass that gives its classes a ``compute`` method that is bound to the class."""

    def compute(cls, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        return IoU().compute(boxes_1, boxes_2)


# Metric that is used as a class, with ``compute`` bound by its metaclass.
_MetaclassIoU = _ComputeFromMetaclass("_MetaclassIoU", (), {})


def _plain_compute(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    return IoU().compute(boxes_1, boxes_2)


def _plain_normalize(similarity_matrix: np.ndarray) -> np.ndarray:
    return similarity_matrix


class _FunctionIoU:
    """Metric that is used as a class, with plain functions stored on it."""

    compute = _plain_compute
    normalize_for_fusion = _plain_normalize


class _StaticIoUSubclass(IoU, _StaticIoU):
    """Metric with the ``BaseIoU`` parent whose ``compute`` needs no instance either."""

    compute = staticmethod(_StaticIoU.compute)  # type: ignore[assignment]


class _PropertySORT(SORTTracker):
    """Tracker that keeps two settings outside of the instance ``__dict__``."""

    tracker_id = None  # type: ignore[assignment]
    __slots__ = ("state_estimator_class",)
    # Shares the prefix of the threshold settings but is no setting.
    minimum_iou_threshold_note: str

    @property
    def minimum_iou_threshold(self) -> float:
        return self._threshold

    @minimum_iou_threshold.setter
    def minimum_iou_threshold(self, value: float) -> None:
        self._threshold = value
        self.minimum_iou_threshold_note = "tuned by hand"


def _update_at(tracker: BaseTracker, step: int) -> sv.Detections:
    """Update with one box that moves one pixel per step."""
    box = np.array([[10.0 + step, 10.0, 60.0 + step, 80.0]])
    return tracker.update(sv.Detections(xyxy=box, confidence=np.array([0.9])))


def _estimator_without(missing: str) -> Any:
    """Factory of an estimator that has every member but `missing`."""

    class _Partial:
        def __init__(self, bbox: np.ndarray) -> None:
            self.inner = XYXYStateEstimator(bbox)

        def __getattr__(self, name: str) -> object:
            if name == missing:
                raise AttributeError(name)
            return getattr(self.inner, name)

    return _Partial


class TestConstructorSettings:
    """All six trackers share one check of their constructor settings."""

    @pytest.mark.parametrize(("tracker_id", "name", "value"), _out_of_range_settings())
    def test_out_of_range_number_warns_and_is_kept(self, tracker_id: str, name: str, value: float) -> None:
        """A number outside its useful range gives one warning at the caller's line and still takes effect."""
        with pytest.warns(UserWarning, match=f"{name}=") as caught:
            tracker = _instantiate(tracker_id, **{name: value})

        assert [warning.filename for warning in caught] == [__file__]
        np.testing.assert_equal(getattr(tracker, name), value)

    @pytest.mark.parametrize("tracker_id", _SETTINGS_TRACKER_IDS)
    @pytest.mark.parametrize("confidence", [0.0, 1.0])
    @pytest.mark.parametrize("iou", [-1.5, 0.0, 1.0])
    def test_boundary_values_are_silent(self, tracker_id: str, confidence: float, iou: float) -> None:
        """Values on the edge of a range, and the negative IoU thresholds of signed metrics, give no warning."""
        settings: dict[str, object] = {"minimum_consecutive_frames": 1}
        for name in _tracker_settings(tracker_id):
            if name in _CONFIDENCE_SETTINGS:
                settings[name] = confidence
            elif name.startswith("minimum_iou_threshold"):
                settings[name] = iou
        if tracker_id == "mcbyte":
            settings["high_conf_det_threshold"] = 1.0

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _instantiate(tracker_id, **settings)

    @pytest.mark.parametrize("tracker_id", _SETTINGS_TRACKER_IDS)
    @pytest.mark.parametrize("end", [0, 1])
    def test_defaults_and_search_space_are_silent(self, tracker_id: str, end: int) -> None:
        """Neither the defaults nor either end of the tuning ranges give a warning."""
        info = BaseTracker._lookup_tracker(tracker_id)
        assert info is not None
        search_space = info.tracker_class.search_space or {}
        settings = {name: spec["range"][end] for name, spec in search_space.items() if "." not in name}

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _instantiate(tracker_id)
            _instantiate(tracker_id, **settings)

    @pytest.mark.parametrize("tracker_id", _SETTINGS_TRACKER_IDS)
    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("xyxy", id="name"),
            pytest.param(None, id="none"),
            pytest.param(StateRepresentation.XYXY, id="enum-member"),
            pytest.param(XYXYStateEstimator(np.array([0.0, 0.0, 10.0, 10.0])), id="instance"),
            pytest.param(BaseStateEstimator, id="abstract-class"),
            pytest.param(GIoU, id="unrelated-class"),
            pytest.param(list, id="class-of-another-object"),
            pytest.param(lambda: XYXYStateEstimator(np.zeros(4)), id="factory-without-box"),
            pytest.param(type("NoBox", (), {"__new__": lambda cls: None}), id="class-from-new-without-box"),
        ],
    )
    def test_unusable_state_estimator_raises(self, tracker_id: str, value: object) -> None:
        """A value that cannot build a state estimator fails at construction, not at the first detection."""
        with pytest.raises(TypeError, match="state_estimator_class must be"):
            _instantiate(tracker_id, state_estimator_class=value)

    @pytest.mark.parametrize("tracker_id", _SETTINGS_TRACKER_IDS)
    @pytest.mark.parametrize("built_by", ["new", "metaclass"])
    def test_abstract_class_building_another_estimator_is_accepted(self, tracker_id: str, built_by: str) -> None:
        """An abstract class is usable when its own `__new__` or metaclass `__call__` returns a concrete estimator."""

        def build(cls: type, bbox: np.ndarray) -> XYXYStateEstimator:
            return XYXYStateEstimator(bbox)

        if built_by == "new":
            factory = type("Builder", (BaseStateEstimator,), {"__new__": build})
        else:
            meta = type("BuilderMeta", (type(BaseStateEstimator),), {"__call__": build})
            factory = meta("Builder", (BaseStateEstimator,), {})
        assert inspect.isabstract(factory)

        tracker = _instantiate(tracker_id, state_estimator_class=factory, minimum_consecutive_frames=1)
        detections = sv.Detections(xyxy=np.array([_TRACKED_BOX]), confidence=np.array([0.9]))
        for _ in range(2):
            tracked = tracker.update(detections)

        assert tracked.tracker_id[0] >= 0

    @pytest.mark.parametrize("tracker_id", _SETTINGS_TRACKER_IDS)
    @pytest.mark.parametrize("kind", ["function", "wrapped-partial", "class-with-new", "class-from-metaclass"])
    def test_factory_is_not_called_before_the_first_detection(self, tracker_id: str, kind: str) -> None:
        """A factory, also one that is a class, that hands out one prepared estimator has it for the first track."""
        prepared = XYXYStateEstimator(np.array(_TRACKED_BOX))
        pool = [prepared]

        def take(estimators: list[XYXYStateEstimator], bbox: np.ndarray) -> XYXYStateEstimator:
            return estimators.pop()

        def take_as_class(cls: type, bbox: np.ndarray) -> XYXYStateEstimator:
            return take(pool, bbox)

        factories: dict[str, Any] = {
            "function": lambda bbox: take(pool, bbox),
            "wrapped-partial": update_wrapper(partial(take, pool), take),
            "class-with-new": type("Pooled", (), {"__new__": take_as_class}),
            "class-from-metaclass": type("Meta", (type,), {"__call__": take_as_class})("Pooled", (), {}),
        }

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tracker = _instantiate(tracker_id, state_estimator_class=factories[kind], minimum_consecutive_frames=1)

        tracker.update(_detection(_TRACKED_BOX))
        assert [track.state_estimator for track in tracker.tracks] == [prepared]

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(staticmethod(lambda bbox: XYXYStateEstimator(bbox)), id="static"),
            pytest.param(classmethod(lambda cls, bbox: XYXYStateEstimator(bbox)), id="class"),
            pytest.param(partialmethod(lambda self, offset, bbox: XYXYStateEstimator(bbox + offset), 0), id="partial"),
        ],
    )
    def test_factory_with_unusual_call_method_tracks(self, call: object) -> None:
        """Python 3.10 reads a static `__call__` without its argument, which must not refuse the factory."""
        factory = type("Factory", (), {"__call__": call})()

        tracker = _instantiate("sort", state_estimator_class=factory, minimum_consecutive_frames=1)

        tracker.update(_detection(_TRACKED_BOX))
        assert [type(track.state_estimator) for track in tracker.tracks] == [XYXYStateEstimator]

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(staticmethod(lambda: None), id="static"),
            pytest.param(classmethod(lambda cls: None), id="class"),
            pytest.param(partialmethod(lambda self, bbox: None, None), id="partial"),
        ],
    )
    def test_factory_descriptor_without_box_parameter_is_rejected(self, call: object) -> None:
        """A descriptor factory whose signature cannot accept a box fails at construction."""
        factory = type("Factory", (), {"__call__": call})()

        with pytest.raises(TypeError, match="cannot be called with a box"):
            _instantiate("sort", state_estimator_class=factory)

    def test_factory_with_unreadable_signature_tracks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Python 3.14 raises NameError for an annotation that names a type imported only for type checking."""

        def unresolved(*args: object, **kwargs: object) -> None:
            raise NameError("name 'Array' is not defined")

        def factory(bbox: np.ndarray) -> XYXYStateEstimator:
            return XYXYStateEstimator(bbox)

        with monkeypatch.context() as patched:
            patched.setattr(inspect, "signature", unresolved)
            tracker = _instantiate("sort", state_estimator_class=factory, minimum_consecutive_frames=1)

        tracker.update(_detection(_TRACKED_BOX))
        assert [type(track.state_estimator) for track in tracker.tracks] == [XYXYStateEstimator]

    @pytest.mark.parametrize("tracker_id", _SETTINGS_TRACKER_IDS)
    def test_class_that_refuses_the_sample_box_still_tracks(self, tracker_id: str) -> None:
        """Such a class worked in 2.7.2: it warns, and its estimators are used."""

        class LargeBoxesOnly(XYXYStateEstimator):
            def __init__(self, bbox: np.ndarray) -> None:
                if bbox[2] - bbox[0] <= 20:
                    raise ValueError("box too small")
                super().__init__(bbox)

        with pytest.warns(FutureWarning, match=r"from 2\.10\.0 this raises TypeError"):
            tracker = _instantiate(tracker_id, state_estimator_class=LargeBoxesOnly, minimum_consecutive_frames=1)

        tracker.update(_detection((100.0, 100.0, 160.0, 280.0)))
        assert [type(track.state_estimator) for track in tracker.tracks] == [LargeBoxesOnly]

    @pytest.mark.parametrize("tracker_id", [*IOU_TRACKER_IDS, "mcbyte"])
    @pytest.mark.parametrize(
        ("value", "message"),
        [
            pytest.param(GIoU, r"iou=GIoU\(\)", id="class"),
            pytest.param(_DuckTypedIoU, r"iou=_DuckTypedIoU\(\)", id="duck-typed-class"),
            pytest.param(_IoUWithoutCallableCompute(), "without compute", id="compute-is-no-method"),
            pytest.param("giou", "got 'giou'", id="name"),
            pytest.param(0.5, "got 0.5", id="number"),
        ],
    )
    def test_unusable_iou_raises(self, tracker_id: str, value: object, message: str) -> None:
        """An IoU class or an object that is no metric fails at construction with a hint."""
        with pytest.raises(TypeError, match=message):
            _instantiate(tracker_id, iou=value)

    def test_ocsort_xcycsr_estimator_without_measurement_method_still_replays(self) -> None:
        """XCYCSR replay has its own measurement code, so a returning track is replayed without the method."""

        class _OwnUpdate(XCYCSRStateEstimator):
            bbox_to_measurement = None  # type: ignore[assignment]

            def update(self, bbox: np.ndarray | None) -> None:
                self.kf.update(None if bbox is None else XCYCSRStateEstimator.bbox_to_measurement(self, bbox))

        def state_after_turn(estimator: type[XCYCSRStateEstimator]) -> np.ndarray:
            tracker = OCSORTTracker(state_estimator_class=estimator, minimum_consecutive_frames=1)
            for step in [*range(5), None, None, None, None, 9]:
                if step is None:
                    tracker.update(sv.Detections.empty())
                    continue
                drop = 0.0 if step < 9 else 14.0
                xyxy = np.array([[10.0 + 6 * step, 10.0 + drop, 60.0 + 6 * step, 80.0 + 2 * drop]])
                tracker.update(sv.Detections(xyxy=xyxy, confidence=np.array([0.9])))
            return tracker.tracks[0].get_state_bbox()

        expected = state_after_turn(XCYCSRStateEstimator)
        with pytest.warns(FutureWarning, match="bbox_to_measurement"):
            actual = state_after_turn(_OwnUpdate)

        np.testing.assert_allclose(actual, expected)

    @pytest.mark.parametrize("missing", ["bbox_to_measurement", "get_state", "set_state"])
    def test_ocsort_partial_estimator_survives_camera_motion_and_recovery(
        self, missing: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One missing member turns replay off, with a moving camera and a return at the timestamp of the miss."""
        tracker = OCSORTTracker(
            state_estimator_class=_estimator_without(missing), minimum_consecutive_frames=1, enable_cmc=True
        )
        shift = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0]])
        monkeypatch.setattr(tracker.cmc, "estimate", lambda *args, **kwargs: shift)
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        box = sv.Detections(xyxy=np.array([[10.0, 10.0, 60.0, 80.0]]), confidence=np.array([0.9]))

        with pytest.warns(FutureWarning, match=missing) as caught:
            tracker.update(box, frame=frame, timestamp=0.0)
        for step in range(1, 3):
            tracker.update(box, frame=frame, timestamp=step / 30)
        tracker.update(sv.Detections.empty(), frame=frame, timestamp=0.1)
        returned = tracker.update(box, frame=frame, timestamp=0.1)

        assert returned.tracker_id.tolist() == [0]
        assert caught[0].filename == __file__

    @pytest.mark.parametrize(
        "estimator",
        [
            pytest.param(_EstimatorWithoutFrozenState, id="class"),
            pytest.param(lambda bbox: _EstimatorWithoutFrozenState(bbox), id="factory"),
        ],
    )
    def test_ocsort_estimator_without_frozen_state_tracks_as_deprecated(self, estimator: object) -> None:
        """2.7.2 tracked with such an estimator until a track was lost, so it still tracks and warns."""
        tracker = _instantiate("ocsort", state_estimator_class=estimator, minimum_consecutive_frames=1)

        with pytest.warns(FutureWarning, match="without bbox_to_measurement, get_state, set_state"):
            ids = [_update_at(tracker, step).tracker_id.tolist() for step in range(4)]
        missed = tracker.update(sv.Detections.empty())
        returned = _update_at(tracker, 5)

        assert ids[-1] == [0]
        assert len(missed) == 0
        assert returned.tracker_id.tolist() == [0]

    @pytest.mark.parametrize("tracker_id", ["botsort", "mcbyte"])
    @pytest.mark.parametrize(
        ("value", "message"),
        [
            pytest.param(_StaticIoU(), "without normalize_for_fusion", id="compute-only"),
            pytest.param(_StaticIoU, "without normalize_for_fusion", id="compute-only-class"),
            pytest.param(_StaticIoUSubclass, r"iou=_StaticIoUSubclass\(\)", id="class-with-static-compute"),
        ],
    )
    def test_iou_that_cannot_be_fused_with_scores_raises(self, tracker_id: str, value: object, message: str) -> None:
        """Trackers that fuse the IoU with confidences also need ``normalize_for_fusion``."""
        with pytest.raises(TypeError, match=message):
            _instantiate(tracker_id, iou=value)

    @pytest.mark.parametrize("tracker_id", [*IOU_TRACKER_IDS, "mcbyte"])
    @pytest.mark.parametrize(
        "settings",
        [
            pytest.param({"iou": _DuckTypedIoU()}, id="duck-typed-iou"),
            pytest.param({"iou": _TrackingIoU()}, id="iou-subclass"),
            pytest.param({"iou": _FunctionIoU}, id="class-with-plain-functions"),
            pytest.param({"state_estimator_class": partial(XYXYStateEstimator)}, id="estimator-factory"),
            pytest.param({"state_estimator_class": _ForwardingEstimator}, id="forwarding-estimator"),
            pytest.param({"state_estimator_class": _EstimatorFromNew}, id="estimator-from-new"),
            pytest.param(
                {"state_estimator_class": _EstimatorFromMetaclass("Factory", (), {})}, id="estimator-from-metaclass"
            ),
        ],
    )
    def test_custom_components_keep_tracking(self, tracker_id: str, settings: dict[str, object]) -> None:
        """Metrics and estimators that only follow the interface still build a tracker that keeps the ID."""
        if tracker_id in ("botsort", "mcbyte"):
            settings = {**settings, "enable_cmc": False}
        tracker = _instantiate(tracker_id, minimum_consecutive_frames=1, **settings)

        ids = [tracker.update(_detection(_TRACKED_BOX)).tracker_id for _ in range(3)]

        np.testing.assert_array_equal(ids[1:], [[0], [0]])

    @pytest.mark.parametrize(
        ("tracker_id", "settings"),
        [
            # Only these trackers use nothing but ``compute``.
            *[
                pytest.param(tracker_id, {"iou": iou}, id=f"{tracker_id}-{iou.__name__}")
                for tracker_id in ("sort", "bytetrack", "ocsort")
                for iou in (_StaticIoU, _StaticIoUSubclass, _MetaclassIoU)
            ],
            # SORT and ByteTrack read ``update`` from the class.
            *[
                pytest.param(
                    tracker_id, {"state_estimator_class": _EstimatorWithInstanceMethods}, id=f"{tracker_id}-estimator"
                )
                for tracker_id in ("ocsort", "botsort", "mcbyte")
            ],
            *[
                pytest.param(
                    tracker_id, {"state_estimator_class": _EstimatorWithoutFrozenState}, id=f"{tracker_id}-no-freeze"
                )
                for tracker_id in ("sort", "bytetrack", "botsort", "mcbyte")
            ],
        ],
    )
    def test_component_used_by_some_trackers_keeps_tracking(self, tracker_id: str, settings: dict[str, object]) -> None:
        """A component that works with only some trackers is not rejected by the shared check."""
        self.test_custom_components_keep_tracking(tracker_id, settings)

    def test_subclass_may_store_settings_elsewhere(self) -> None:
        """Settings in a property or a slot are checked too, and other attributes of a subclass are not."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tracker = _PropertySORT(minimum_consecutive_frames=1)
        ids = [tracker.update(_detection(_TRACKED_BOX)).tracker_id for _ in range(2)]
        np.testing.assert_array_equal(ids[1], [0])

        with pytest.warns(UserWarning, match="minimum_iou_threshold=7"):
            _PropertySORT(minimum_iou_threshold=7)


class TestMissingFrameWithCameraMotionCompensation:
    """Trackers that compensate camera motion say so once when they get no frame."""

    @pytest.mark.parametrize("tracker_id", ["ocsort", "botsort", "mcbyte"])
    def test_warns_once_per_instance(self, tracker_id: str) -> None:
        """Three updates without a frame give one warning that points at the ``update()`` call."""
        tracker = _instantiate(tracker_id, enable_cmc=True)

        with pytest.warns(UserWarning, match="frame=None") as caught:
            for _ in range(3):
                tracker.update(_detection(_TRACKED_BOX))

        # NumPy can add RuntimeWarnings from its matrix products on some platforms.
        assert [warning.filename for warning in caught if warning.category is UserWarning] == [__file__]

    @pytest.mark.parametrize("tracker_id", ["ocsort", "botsort", "mcbyte"])
    def test_raised_warning_leaves_tracker_unchanged(self, tracker_id: str) -> None:
        """When warnings are errors, the rejected call does not use up the timestamp."""
        tracker = _instantiate(tracker_id, enable_cmc=True)
        expected = _state_snapshot(tracker)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="frame=None"):
                tracker.update(_detection(_TRACKED_BOX), timestamp=_BAD_TIMESTAMP)

        assert _state_snapshot(tracker) == expected

    @pytest.mark.parametrize(
        ("tracker_id", "settings", "update"),
        [
            pytest.param("botsort", {"enable_cmc": False}, {}, id="botsort-disabled"),
            pytest.param("mcbyte", {"enable_cmc": False}, {}, id="mcbyte-disabled"),
            pytest.param("cbiou", {}, {}, id="cbiou-never-compensates"),
            pytest.param("botsort", {}, {"cmc_transform": np.eye(2, 3)}, id="botsort-own-transform"),
        ],
    )
    def test_silent_when_no_frame_is_needed(
        self, tracker_id: str, settings: dict[str, object], update: dict[str, Any]
    ) -> None:
        """No warning when compensation is off or the caller supplies the camera motion."""
        tracker = _instantiate(tracker_id, **settings)

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            result = tracker.update(_detection(_TRACKED_BOX), **update)

        assert len(result) == 1

    @pytest.mark.parametrize("tracker_id", ["ocsort", "botsort", "mcbyte"])
    @pytest.mark.parametrize(
        ("first_detections", "unneeded_update"),
        [
            pytest.param(_detection(_TRACKED_BOX), {"timestamp": 0.5}, id="earlier-timestamp"),
            pytest.param(_detection(_TRACKED_BOX), {"timestamp": float("nan")}, id="non-finite-timestamp"),
            pytest.param(sv.Detections.empty(), {"timestamp": 1.5}, id="nothing-to-track"),
        ],
    )
    def test_update_that_needs_no_frame_keeps_the_warning(
        self, tracker_id: str, first_detections: sv.Detections, unneeded_update: dict[str, Any]
    ) -> None:
        """An update that returns before compensation does not warn, so the next real case still does."""
        tracker = _instantiate(tracker_id, enable_cmc=True)
        tracker.update(first_detections, frame=np.zeros((480, 640, 3), dtype=np.uint8), timestamp=1.0)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tracker.update(first_detections, **unneeded_update)
        assert not [warning for warning in caught if "frame=None" in str(warning.message)]

        with pytest.warns(UserWarning, match="frame=None"):
            tracker.update(_detection(_TRACKED_BOX), timestamp=2.0)


# ==========================================================================
# 8. Input fields on empty results
# ==========================================================================

# McByte is not in ALL_TRACKER_IDS but runs mask-free on a base install.
_EMPTY_RESULT_TRACKER_IDS = [*ALL_TRACKER_IDS, "mcbyte"]
_MASK_SHAPE = (60, 60)
# These trackers discard detections with confidence <= 0.1; the others return them with tracker_id=-1.
_DISCARDS_LOW_CONFIDENCE = ("botsort", "cbiou", "mcbyte")


def _detections_with_fields(confidence: list[float]) -> sv.Detections:
    """One row per confidence, with a mask, a data field and frame-level metadata."""
    count = len(confidence)
    detections = sv.Detections(
        xyxy=np.array([_TRACKED_BOX] * count, dtype=np.float32).reshape(-1, 4),
        mask=np.zeros((count, *_MASK_SHAPE), dtype=bool),
        confidence=np.array(confidence, dtype=np.float32),
        class_id=np.zeros(count, dtype=int),
        data={"class_name": np.array(["person"] * count, dtype=str)},
    )
    detections.metadata["camera"] = "cam-a"
    return detections


def _assert_keeps_fields(result: sv.Detections, class_names: list[str]) -> None:
    assert len(result) == len(class_names)
    assert result.tracker_id is not None
    assert len(result.tracker_id) == len(class_names)
    assert list(result.data) == ["class_name"], "update() must keep the input's data keys"
    np.testing.assert_array_equal(result.data["class_name"], class_names)
    assert result.mask is not None, "update() must keep the input's mask"
    assert result.mask.shape == (len(class_names), *_MASK_SHAPE)
    assert result.metadata == {"camera": "cam-a"}
    assert result.xyxy.dtype == np.float32, "update() must keep the input's dtypes"
    assert result.confidence is not None
    assert result.confidence.dtype == np.float32
    assert result.class_id is not None
    assert result.class_id.dtype == np.zeros(1, dtype=int).dtype
    assert result.mask.dtype == bool
    assert result.data["class_name"].dtype.kind == "U"
    assert result.tracker_id.dtype.kind == "i"


def _empty_input_variants() -> dict[str, sv.Detections]:
    """Zero-row inputs in the shapes that supervision versions index differently."""
    return {
        "empty": sv.Detections.empty(),
        "no_optional_fields": sv.Detections(xyxy=np.empty((0, 4), dtype=np.float64)),
        "with_fields": _detections_with_fields([]),
        "zero_row_data_key": sv.Detections(
            xyxy=np.empty((0, 4), dtype=np.float32), data={"class_name": np.array([], dtype=str)}
        ),
    }


@pytest.mark.parametrize("variant", list(_empty_input_variants()))
@pytest.mark.parametrize("tracker_id", _EMPTY_RESULT_TRACKER_IDS)
def test_empty_result_is_fresh_and_input_unchanged(tracker_id: str, variant: str) -> None:
    """An empty result is a new object and leaves the caller's detections unchanged."""
    detections = _empty_input_variants()[variant]
    expected_keys = list(detections.data)

    result = _instantiate(tracker_id).update(detections)

    assert result is not detections
    assert detections.tracker_id is None, "update() must not assign tracker_id on the caller's detections"
    assert list(detections.data) == expected_keys
    assert result.tracker_id is not None
    assert len(result.tracker_id) == 0


@pytest.mark.parametrize("tracker_id", _EMPTY_RESULT_TRACKER_IDS)
class TestEmptyResultKeepsInputFields:
    """An empty ``update()`` result keeps ``data`` keys, ``mask`` and ``metadata``, as a non-empty result does."""

    def test_without_tracks(self, tracker_id: str) -> None:
        result = _instantiate(tracker_id).update(_detections_with_fields([]))

        _assert_keeps_fields(result, [])

    def test_with_live_tracks(self, tracker_id: str) -> None:
        tracker = _warmed_up_tracker(tracker_id)

        result = tracker.update(_detections_with_fields([]), timestamp=_NEXT_TIMESTAMP)

        _assert_keeps_fields(result, [])

    def test_skipped_update(self, tracker_id: str) -> None:
        tracker = _warmed_up_tracker(tracker_id)

        with pytest.warns(UserWarning):
            result = tracker.update(_detections_with_fields([]), timestamp=_BACKWARDS_TIMESTAMP)

        _assert_keeps_fields(result, [])

    def test_missing_fields_stay_missing(self, tracker_id: str) -> None:
        result = _instantiate(tracker_id).update(sv.Detections(xyxy=np.empty((0, 4), dtype=np.float64)))

        assert len(result) == 0
        assert result.xyxy.dtype == np.float64, "update() must keep the input's dtypes"
        assert result.confidence is None
        assert result.class_id is None

    @pytest.mark.parametrize(
        "confidence",
        [
            pytest.param([0.05], id="below-threshold"),
            pytest.param([0.1], id="at-threshold"),
            pytest.param([0.05, 0.1], id="multi-row"),
        ],
    )
    def test_only_low_confidence_detections(self, tracker_id: str, confidence: list[float]) -> None:
        """Rows at or below the 0.1 confidence cut-off are dropped or kept per tracker, fields intact either way."""
        result = _instantiate(tracker_id).update(_detections_with_fields(confidence))

        kept = [] if tracker_id in _DISCARDS_LOW_CONFIDENCE else ["person"] * len(confidence)
        _assert_keeps_fields(result, kept)
        assert all(result.tracker_id == -1)


@pytest.fixture(params=[pytest.param((False, 0), id="active"), pytest.param((True, -1), id="missed")])
def low_confidence_track_history(tracker_id: str, request: pytest.FixtureRequest) -> tuple[BaseTracker, float, int]:
    """Provide an active or missed track, its last timestamp, and the expected match ID."""
    missed, expected_id = request.param
    tracker = _warmed_up_tracker(tracker_id)
    timestamp = _WARMUP_TIMESTAMPS[-1]
    if missed:
        timestamp = _NEXT_TIMESTAMP
        tracker.update(sv.Detections.empty(), timestamp=timestamp)
    return tracker, timestamp, expected_id


@pytest.mark.parametrize("tracker_id", ["botsort", "cbiou", "mcbyte"])
class TestLowConfidenceAssociationTiming:
    """Check that low-confidence detections match only active tracks."""

    def test_duplicate_timestamp(self, low_confidence_track_history: tuple[BaseTracker, float, int]) -> None:
        """Only an active track matches at a repeated timestamp, and prediction is skipped with a warning."""
        tracker, timestamp, expected_id = low_confidence_track_history
        with pytest.warns(UserWarning, match="duplicate timestamp"):
            result = tracker.update(_detections_with_fields([0.4]), timestamp=timestamp)
        np.testing.assert_array_equal(result.tracker_id, [expected_id])

    def test_advancing_timestamp(self, low_confidence_track_history: tuple[BaseTracker, float, int]) -> None:
        """Only an active track matches after time advances and prediction runs."""
        tracker, timestamp, expected_id = low_confidence_track_history
        result = tracker.update(_detections_with_fields([0.4]), timestamp=timestamp + 0.04)
        np.testing.assert_array_equal(result.tracker_id, [expected_id])
