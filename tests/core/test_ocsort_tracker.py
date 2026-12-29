# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""OC-SORT-specific tracker tests.

Generic lifecycle contracts are covered in test_trackers.py via ALL_TRACKER_IDS.
OC-SORT-specific contracts (confidence gating, OCR remap) also live in
test_trackers.py alongside the other tracker-specific one-offs.

This file covers the predict-reuse decode-once cache introduced to remove the
redundant ``get_state_bbox()`` decode after ``predict()`` (mirrors the
cache-contract tests for BoT-SORT/CBIoU in test_botsort_tracker.py and
test_cbiou_tracker.py):
  - Normal predict step: association reads predict()'s cached return, never
    re-decoding via get_state_bbox().
  - Duplicate timestamp: predict() is skipped and the cache is empty, so
    association must fall back to get_state_bbox().
  - Pre-association pruning: a track removed from self.tracks between the
    cache being built and the cache being read must not corrupt the
    surviving track's id()-keyed lookup.
"""

from __future__ import annotations

import numpy as np
import pytest
import supervision as sv

from trackers import IoU
from trackers.core.ocsort.tracker import OCSORTTracker
from trackers.core.ocsort.tracklet import OCSORTTracklet
from trackers.core.ocsort.utils import _speed_direction_batch


def _detection(xyxy: tuple[float, float, float, float], conf: float = 0.9) -> sv.Detections:
    return sv.Detections(
        xyxy=np.array([xyxy], dtype=np.float32),
        confidence=np.array([conf], dtype=np.float32),
    )


def test_update_reuses_predicted_box_without_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    """Association after a normal predict step reads predict()'s cached box, never re-decoding it.

    OC-SORT builds an id()-keyed cache of each tracklet's ``predict()`` return value once per ``update()`` call and
    reuses it for the primary (OCM) association stage. If association instead re-decoded state through
    ``get_state_bbox()``, this test's monkeypatch makes that call raise -- guarding against a silent revert to the pre-
    optimization per-track double-decode.
    """
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    tracker.update(_detection((100.0, 100.0, 200.0, 200.0)))  # frame 1: spawn track

    tracklet = tracker.tracks[0]

    def _fail() -> np.ndarray:
        raise AssertionError("get_state_bbox must not be called; boxes come from the predict() cache")

    monkeypatch.setattr(tracklet, "get_state_bbox", _fail)

    result = tracker.update(_detection((101.0, 101.0, 201.0, 201.0)))  # frame 2: normal predict + association

    assert result.tracker_id is not None
    assert int(result.tracker_id[0]) != -1


def test_duplicate_timestamp_falls_back_to_get_state_bbox(monkeypatch: pytest.MonkeyPatch) -> None:
    """A duplicate timestamp skips predict(), leaving the cache empty; association must decode via get_state_bbox().

    Duplicate timestamps set ``frame_step=0``, so ``_predict_tracklets`` returns an empty cache instead of calling
    ``predict()``. OC-SORT's fallback (``else [t.get_state_bbox() for t in self.tracks]``) must still run so association
    has a box to compare against -- an empty ``predicted_boxes`` array would silently drop every track from matching.
    """
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    box = (100.0, 100.0, 200.0, 200.0)
    tracker.update(_detection(box), timestamp=1.0)  # frame 1: spawn track

    tracklet = tracker.tracks[0]
    calls: list[None] = []
    original_get_state_bbox = tracklet.get_state_bbox

    def _spy() -> np.ndarray:
        calls.append(None)
        return original_get_state_bbox()

    monkeypatch.setattr(tracklet, "get_state_bbox", _spy)

    with pytest.warns(UserWarning, match="duplicate timestamp"):
        result = tracker.update(_detection(box), timestamp=1.0)  # frame 2: duplicate timestamp

    assert len(calls) == 1
    assert result.tracker_id is not None
    assert int(result.tracker_id[0]) != -1


def test_prune_between_predict_and_association_uses_correct_cached_box(monkeypatch: pytest.MonkeyPatch) -> None:
    """A track pruned between predict() and association must not corrupt the surviving track's cache entry.

    Two tracks are predicted in the same ``update()`` call and keyed into the cache by ``id(tracklet)``. Variable-FPS
    pruning then removes one track from ``self.tracks`` before the surviving track's predicted box is looked up. If the
    lookup ever degraded from id()-keyed to positional indexing, the surviving track would silently receive the pruned
    track's (far-away) predicted box and fail to re-associate with its detection.
    """
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    box_a = (10.0, 10.0, 50.0, 50.0)
    box_b = (500.0, 500.0, 540.0, 540.0)
    both = sv.Detections(
        xyxy=np.array([box_a, box_b], dtype=np.float32),
        confidence=np.array([0.9, 0.9], dtype=np.float32),
    )
    tracker.update(both, timestamp=0.0)  # frame 1: spawn A and B
    tracker.update(both, timestamp=1.0)  # frame 2: both match, real IDs assigned
    assert len(tracker.tracks) == 2

    track_a = next(t for t in tracker.tracks if t.last_observation[0] < 100.0)
    track_b = next(t for t in tracker.tracks if t.last_observation[0] >= 100.0)
    track_b_id = track_b.tracker_id

    # Force A past its lost-track time budget so it is pruned before association on the next
    # update, while B (just matched, time_since_update_seconds == 0) stays comfortably inside it.
    track_a.time_since_update_seconds = tracker.maximum_time_without_update + 100.0
    monkeypatch.setattr(track_a, "predict", lambda timing: np.array([-1000.0, -1000.0, -960.0, -960.0]))

    def _fail() -> np.ndarray:
        raise AssertionError("get_state_bbox must not be called; box comes from the predict() cache")

    monkeypatch.setattr(track_b, "get_state_bbox", _fail)

    result = tracker.update(_detection(box_b, conf=0.9), timestamp=1.0333)  # frame 3: A pruned pre-association

    assert len(tracker.tracks) == 1
    assert tracker.tracks[0] is track_b
    assert result.tracker_id is not None
    assert int(result.tracker_id[0]) == track_b_id


@pytest.mark.parametrize(
    ("dtype", "x", "dx", "dy"),
    [
        ("float16", 100, 300, 400),  # displacement squared exceeds the FP16 range
        ("float16", 1000, 1, 0),  # distinct centers round to the same value
        ("int16", 16350, 12, 16),  # x1 + x2 crosses the signed limit
        ("uint16", 32735, 12, 16),  # x1 + x2 wraps to a small positive number
        ("int64", 2**53, 1, 0),  # neighbouring corners round to the same float64
        ("int64", -(2**63), 3, 4),  # float64 rounds corners at the lowest int64 value
        ("uint64", 2**64 - 60, -3, 4),  # a leftward difference is negative
        ("float32", 2**24 - 52, 1, 0),  # exact corners whose sum rounds
    ],
)
def test_ocsort_motion_direction(dtype: str, x: int, dx: int, dy: int) -> None:
    """Stored velocity and pairwise directions must use the same unrounded centers."""
    start = np.array([x, 100, x + 51, 175], dtype=dtype)
    end = np.array([x + dx, 100 + dy, x + dx + 51, 175 + dy], dtype=dtype)
    expected = np.array([dy, dx]) / (np.hypot(dx, dy) + 1e-6)

    with np.errstate(over="raise", invalid="raise"):
        velocity = OCSORTTracklet._compute_velocity(start, end)
        y, x_dir = _speed_direction_batch(start[None], np.stack([start, end]))

    np.testing.assert_allclose(velocity, expected, rtol=1e-6)
    np.testing.assert_allclose(y, [[0, expected[0]]], rtol=1e-6)
    np.testing.assert_allclose(x_dir, [[0, expected[1]]], rtol=1e-6)


@pytest.mark.parametrize("integer_first", [True, False])
def test_ocsort_motion_direction_between_integer_and_float_boxes(integer_first: bool) -> None:
    """A one-pixel move survives when camera motion compensation left only one of the boxes in float64."""
    integer = np.array([2**53 + 1, 100, 2**53 + 52, 175], dtype=np.int64)
    floating = np.array([2**53, 100, 2**53 + 52, 175], dtype=np.float64)
    start, end = (integer, floating) if integer_first else (floating, integer)
    # Only the left corner differs, so the center moves by half a pixel along x.
    expected = -1.0 if integer_first else 1.0

    velocity = OCSORTTracklet._compute_velocity(start, end)
    y, x_dir = _speed_direction_batch(start[None], end[None])

    np.testing.assert_allclose(velocity, [0, expected], atol=1e-5)
    np.testing.assert_allclose([y[0, 0], x_dir[0, 0]], [0, expected], atol=1e-5)


@pytest.mark.parametrize("other_dtype", ["float64", "uint64"])
def test_ocsort_direction_consistency_ignores_dtype_of_other_tracks(other_dtype: str) -> None:
    """A track keeps the score of a one-pixel move beside a track whose detections came in another dtype."""
    left = 2**53 + 2
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    for frame in range(3):
        boxes = np.array([[left + frame, 0, left + frame + 100, 100]], dtype=np.int64)
        tracker.update(sv.Detections(xyxy=boxes))
    # The reference box starts at `left + 1`, which float64 rounds to `left + 2`.
    detection = np.array([[left + 2, 0, left + 102, 100]], dtype=np.int64)
    alone = tracker._compute_direction_consistency_matrix(detection, np.ones(1))
    assert alone[0, 0] > 0.49  # the detection lies one pixel along the direction of motion

    tracker.update(sv.Detections(xyxy=np.array([[0, 500, 100, 600]], dtype=other_dtype)))
    assert [track.last_observation.dtype.name for track in tracker.tracks] == ["int64", other_dtype]
    beside_other = tracker._compute_direction_consistency_matrix(detection, np.ones(1))

    np.testing.assert_array_equal(beside_other, [alone[0], [0]])


@pytest.mark.parametrize("other_dtype", ["float64", "uint64"])
def test_ocsort_keeps_id_in_second_pass_beside_another_dtype(other_dtype: str) -> None:
    """A one-pixel box above `2**53` is found again by its last observation beside a track of another dtype."""
    box = np.array([[2**53, 0, 2**53 + 1, 100]], dtype=np.int64)
    if IoU().compute(box, box)[0, 0] != 1:
        pytest.skip("this supervision version scores integer boxes in float64")
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    for _ in range(3):
        tracker.update(sv.Detections(xyxy=box))
    tracker.update(sv.Detections(xyxy=np.array([[0, 500, 100, 600]], dtype=other_dtype)))

    result = tracker.update(sv.Detections(xyxy=box))

    assert result.tracker_id.tolist() == [0]


@pytest.mark.parametrize("dtype, offset", [("float32", 1.6e38), ("float64", 8e307)])
def test_ocsort_motion_direction_stays_finite_for_boxes_at_opposite_float_limits(dtype: str, offset: float) -> None:
    """Differences that fit the dtype must not overflow while they are averaged."""
    start = np.array([-offset, 0, -offset, 10], dtype=dtype)
    end = np.array([offset, 0, offset, 10], dtype=dtype)

    y, x = _speed_direction_batch(start[None], end[None])

    assert np.isfinite([y[0, 0], x[0, 0]]).all()


def test_ocsort_keeps_ids_when_fp16_boxes_reverse_direction() -> None:
    """Rounding away a one-pixel reversal must not swap the two IDs."""
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    for frame, (left, right) in enumerate([(994, 1007), (996, 1005), (998, 1003), (997, 1004)]):
        boxes = np.array([[x, 100, x + 51, 175] for x in (left, right)], dtype=np.float16)
        result = tracker.update(sv.Detections(xyxy=boxes))
        if frame > 0:
            assert result.tracker_id is not None
            np.testing.assert_array_equal(result.tracker_id[np.argsort(result.xyxy[:, 0])], [0, 1])


def _tracker_after_empty_frames(empty_frames: int) -> OCSORTTracker:
    """Create a tracker that has processed only the requested empty frames."""
    tracker = OCSORTTracker(minimum_consecutive_frames=3)
    for _ in range(empty_frames):
        tracker.update(sv.Detections.empty())
    return tracker


def _repeat_detection_ids(tracker: OCSORTTracker, count: int) -> list[int]:
    """Report the IDs for a detection that stays in the same position."""
    ids = []
    for _ in range(count):
        result = tracker.update(_detection((100.0, 100.0, 150.0, 200.0)))
        assert result.tracker_id is not None
        ids.append(int(result.tracker_id[0]))
    return ids


@pytest.mark.parametrize("empty_frames", [3, 4, 30])
def test_leading_empty_frames_count_towards_confirmation_grace(empty_frames: int) -> None:
    """A first match outside startup grace must wait for three consecutive matches."""
    tracker = _tracker_after_empty_frames(empty_frames)

    assert _repeat_detection_ids(tracker, 4) == [-1, -1, -1, 0]


def test_startup_grace_id_stays_visible_through_consecutive_matches() -> None:
    """An uninterrupted track keeps its assigned ID when startup grace expires."""
    tracker = _tracker_after_empty_frames(2)

    assert _repeat_detection_ids(tracker, 4) == [-1, 0, 0, 0]


def test_startup_grace_id_requires_reconfirmation_after_miss() -> None:
    """A miss ends startup grace for a track that returns after the window."""
    tracker = _tracker_after_empty_frames(2)
    assert _repeat_detection_ids(tracker, 2) == [-1, 0]

    tracker.update(sv.Detections.empty())

    assert _repeat_detection_ids(tracker, 3) == [-1, -1, 0]


@pytest.mark.parametrize(
    ("miss_timestamp", "recovery_timestamp"),
    [
        pytest.param(2 / 30, 4 / 30, id="duplicate-on-miss"),
        pytest.param(3 / 30, 3 / 30, id="duplicate-on-recovery"),
    ],
)
def test_duplicate_timestamp_does_not_extend_startup_grace_across_miss(
    miss_timestamp: float, recovery_timestamp: float
) -> None:
    """A missed association breaks grace even when prediction skips a step."""
    tracker = OCSORTTracker(minimum_consecutive_frames=3)
    detection = _detection((100.0, 100.0, 150.0, 200.0))
    tracker.update(sv.Detections.empty(), timestamp=0.0)
    tracker.update(detection, timestamp=1 / 30)
    confirmed = tracker.update(detection, timestamp=2 / 30)
    np.testing.assert_array_equal(confirmed.tracker_id, [0])

    with pytest.warns(UserWarning, match="duplicate timestamp"):
        tracker.update(sv.Detections.empty(), timestamp=miss_timestamp)
        recovered = tracker.update(detection, timestamp=recovery_timestamp)

    np.testing.assert_array_equal(recovered.tracker_id, [-1])


@pytest.mark.parametrize(
    ("miss_timestamp", "recovery_timestamp"),
    [
        pytest.param(7 / 30, 8 / 30, id="distinct-timestamps"),
        pytest.param(6 / 30, 8 / 30, id="duplicate-on-miss"),
        pytest.param(7 / 30, 7 / 30, id="duplicate-on-recovery"),
    ],
)
@pytest.mark.filterwarnings("ignore:.*duplicate timestamp:UserWarning")
def test_miss_restarts_confirmation_streak_with_duplicate_timestamps(
    miss_timestamp: float, recovery_timestamp: float
) -> None:
    """Two matches before a miss don't count towards the three needed after it, even when prediction is skipped."""
    tracker = OCSORTTracker(minimum_consecutive_frames=3)
    detection = _detection((100.0, 100.0, 150.0, 200.0))
    for frame in range(4):  # leave startup grace, so only the match streak can confirm
        tracker.update(sv.Detections.empty(), timestamp=frame / 30)
    for frame in range(4, 7):  # one frame to create the track, then two matches
        tracker.update(detection, timestamp=frame / 30)

    tracker.update(sv.Detections.empty(), timestamp=miss_timestamp)
    timestamps = [recovery_timestamp, 9 / 30, 10 / 30]
    ids = [int(tracker.update(detection, timestamp=timestamp).tracker_id[0]) for timestamp in timestamps]

    assert ids == [-1, -1, 0]
