# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Timestamp plumbing and time-based pruning tests.

``_predict_timing`` unit tests run on SORT only (shared ``BaseTracker`` impl). Integration behaviour is parametrized
over timestamp-aware trackers.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
import supervision as sv

from trackers.core.base import BaseTracker
from trackers.core.botsort.tracker import BoTSORTTracker
from trackers.core.botsort.tracklet import BoTSORTTracklet
from trackers.core.bytetrack.tracker import ByteTrackTracker
from trackers.core.bytetrack.tracklet import ByteTrackTracklet
from trackers.core.cbiou.tracker import CBIoUTracker
from trackers.core.mcbyte.tracker import McByteTracker
from trackers.core.mcbyte.tracklet import McByteTracklet
from trackers.core.ocsort.tracker import OCSORTTracker
from trackers.core.ocsort.tracklet import OCSORTTracklet
from trackers.core.sort.tracker import SORTTracker
from trackers.core.sort.tracklet import SORTTracklet
from trackers.utils.base_tracklet import BaseTracklet
from trackers.utils.predict_timing import PredictTiming
from trackers.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
    XCYCWHStateEstimator,
    XYXYStateEstimator,
)

TIMESTAMP_AWARE_TRACKERS: list[Any] = [
    pytest.param(SORTTracker, SORTTracklet, {}, id="sort"),
    pytest.param(
        ByteTrackTracker,
        ByteTrackTracklet,
        {"track_activation_threshold": 0.5},
        id="bytetrack",
    ),
    pytest.param(
        OCSORTTracker,
        OCSORTTracklet,
        {"high_conf_det_threshold": 0.5},
        id="ocsort",
    ),
    pytest.param(
        BoTSORTTracker,
        BoTSORTTracklet,
        {"enable_cmc": False, "track_activation_threshold": 0.5},
        id="botsort",
    ),
    pytest.param(
        CBIoUTracker,
        BoTSORTTracklet,
        {"track_activation_threshold": 0.5},
        id="cbiou",
    ),
    pytest.param(
        McByteTracker,
        McByteTracklet,
        {"enable_cmc": False, "track_activation_threshold": 0.5},
        id="mcbyte",
    ),
]

PREDICT_TIMING_TRACKER: list[Any] = [
    pytest.param(SORTTracker, SORTTracklet, {}, id="sort"),
]

FRAME_BUDGET_TRACKERS: list[Any] = [
    pytest.param(SORTTracker, SORTTracklet, {}, id="sort"),
    pytest.param(
        BoTSORTTracker,
        BoTSORTTracklet,
        {"enable_cmc": False, "track_activation_threshold": 0.5},
        id="botsort",
    ),
    pytest.param(
        CBIoUTracker,
        BoTSORTTracklet,
        {"track_activation_threshold": 0.5},
        id="cbiou",
    ),
    pytest.param(
        McByteTracker,
        McByteTracklet,
        {"enable_cmc": False, "track_activation_threshold": 0.5},
        id="mcbyte",
    ),
]


def _make_detections(boxes: list[list[float]], confidences: list[float] | None = None) -> sv.Detections:
    if not boxes:
        empty = sv.Detections.empty()
        if confidences is not None:
            empty.confidence = np.array([], dtype=np.float32)
        return empty
    xyxy = np.array(boxes, dtype=np.float32)
    det = sv.Detections(xyxy=xyxy)
    if confidences is not None:
        det.confidence = np.array(confidences, dtype=np.float32)
    return det


def _make_timestamp_aware_tracker(
    tracker_cls: type[BaseTracker],
    _tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    **kwargs: Any,
) -> BaseTracker:
    params = {
        "minimum_consecutive_frames": 1,
        "frame_rate": 30.0,
        "lost_track_buffer": 30,
        **extra_kwargs,
        **kwargs,
    }
    return tracker_cls(**params)


def _read_clock(seconds: float, clock: str) -> float:
    """Return a capture time as the given clock reports it."""
    return round(seconds * 1000.0) / 1000.0 if clock == "milliseconds" else seconds


_BOX = [[100.0, 100.0, 200.0, 200.0]]
_DET = _make_detections(_BOX, [0.9])
_EMPTY = _make_detections([])


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_explicit_none_timestamp_matches_omitted(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    frame_rate = 30.0
    t1 = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=frame_rate)
    r1 = t1.update(_DET)

    t2 = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=frame_rate)
    r2 = t2.update(_DET, timestamp=None)

    assert r1.tracker_id is not None and r2.tracker_id is not None and list(r1.tracker_id) == list(r2.tracker_id)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_no_timestamp_uses_one_frame_step(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    timing = tracker._predict_timing(None)
    assert timing.frame_step == 1.0
    assert timing.elapsed_seconds is None
    assert not timing.skip_predict


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_first_timestamp_bootstraps(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=30.0)
    timing = tracker._predict_timing(1000.0)
    assert timing.elapsed_seconds == pytest.approx(1.0 / 30.0)
    assert timing.frame_step == pytest.approx(1.0)
    assert not timing.skip_predict


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_second_timestamp_returns_gap(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=30.0)
    tracker._predict_timing(1000.0)
    timing = tracker._predict_timing(1000.1)
    assert timing.elapsed_seconds == pytest.approx(0.1, abs=1e-9)
    assert timing.frame_step == pytest.approx(3.0)
    assert not timing.skip_predict


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_constant_fps_maps_to_one_frame_step(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=25.0)
    timing = tracker._predict_timing(0.04)
    assert timing.elapsed_seconds == pytest.approx(0.04)
    assert timing.frame_step == pytest.approx(1.0)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_frame_gap_scales_frame_step(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=25.0)
    tracker._predict_timing(0.04)
    timing = tracker._predict_timing(0.24)
    assert timing.elapsed_seconds == pytest.approx(0.20)
    assert timing.frame_step == pytest.approx(5.0)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_earlier_timestamp_skips_update_and_warns(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker._predict_timing(1000.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        timing = tracker._predict_timing(999.9)
    assert timing.skip_update
    assert timing.skip_predict
    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    assert "earlier than the previous timestamp" in str(caught[0].message)
    assert tracker._last_timestamp == 1000.0


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_duplicate_timestamp_skips_predict_and_warns(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker._predict_timing(1000.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        timing = tracker._predict_timing(1000.0)
    assert timing.skip_predict
    assert not timing.skip_update
    assert timing.elapsed_seconds == 0.0
    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    assert "duplicate" in str(caught[0].message).lower()


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_update_earlier_timestamp_skips_without_mutating_tracks(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker.update(_DET, timestamp=0.0)
    x_before = tracker.tracks[0].state_estimator.kf.state.copy()
    hits_before = tracker.tracks[0].time_since_update

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = tracker.update(_DET, timestamp=-1.0)

    assert result.tracker_id is not None
    assert (result.tracker_id == -1).all()
    assert tracker.tracks[0].time_since_update == hits_before
    np.testing.assert_array_equal(tracker.tracks[0].state_estimator.kf.state, x_before)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    PREDICT_TIMING_TRACKER,
)
def test_predict_timing_reset_clears_timestamp_state(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker._predict_timing(1000.0)
    tracker._predict_timing(1000.1)
    tracker.reset()
    timing = tracker._predict_timing(500.0)
    assert timing.elapsed_seconds == pytest.approx(1.0 / 30.0)
    assert timing.frame_step == pytest.approx(1.0)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_fixed_mode_does_not_accumulate_seconds(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker.update(_DET)
    tracker.update(_EMPTY)
    assert tracker.tracks[0].time_since_update_seconds == 0.0


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_seconds_reset_on_match(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker.update(_DET)
    tracker.update(_EMPTY)
    tracker.update(_DET)
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].time_since_update_seconds == 0.0


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_timestamp_mode_accumulates_elapsed_seconds_on_miss(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs)
    tracker.update(_DET, timestamp=0.0)
    assert tracker.tracks[0].time_since_update_seconds == 0.0
    tracker.update(_EMPTY, timestamp=0.5)
    assert tracker.tracks[0].time_since_update_seconds == pytest.approx(0.5)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_time_pruning_keeps_track_within_budget(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        lost_track_buffer=30,
    )
    assert tracker.maximum_time_without_update == pytest.approx(1.0)
    tracker.update(_DET, timestamp=0.0)
    tracker.update(_make_detections([], []), timestamp=0.9)
    assert len(tracker.tracks) == 1


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_time_pruning_removes_track_past_budget(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        lost_track_buffer=30,
    )
    tracker.update(_DET, timestamp=0.0)
    tracker.update(_make_detections([], []), timestamp=1.5)
    assert len(tracker.tracks) == 0


@pytest.mark.parametrize("clock", ["float", "milliseconds"])
@pytest.mark.parametrize(
    "frame_rate, lost_track_buffer", [(0.5, 30), (5.0, 5), (30.0, 1), (30.0, 0), (600.0, 0), (800.0, 0)]
)
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_track_seen_on_every_frame_survives_budget_shorter_than_a_frame(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    frame_rate: float,
    lost_track_buffer: int,
    clock: str,
) -> None:
    """A track updated on the previous frame isn't lost, however long one frame lasts."""

    def track_ids(timestamps: list[float] | list[None]) -> list[int]:
        tracker = _make_timestamp_aware_tracker(
            tracker_cls,
            tracklet_cls,
            extra_kwargs,
            frame_rate=frame_rate,
            lost_track_buffer=lost_track_buffer,
        )
        return [int(tracker.update(_DET, timestamp=timestamp).tracker_id[0]) for timestamp in timestamps]

    with_timestamps = track_ids([_read_clock(frame / frame_rate, clock) for frame in range(8)])
    assert with_timestamps == track_ids([None] * 8)
    assert with_timestamps[-1] == 0


@pytest.mark.parametrize("missed_frames", [1, 3])
@pytest.mark.parametrize("skip_update", [True, False])
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_missed_frame_expires_track_when_budget_is_shorter_than_a_frame(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    skip_update: bool,
    missed_frames: int,
) -> None:
    """The ID isn't revived after a missed frame, whether `update` was skipped or got no detections."""
    frame_rate = 5.0
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        frame_rate=frame_rate,
        lost_track_buffer=5,
    )
    for frame in range(4):
        result = tracker.update(_DET, timestamp=frame / frame_rate)
    assert result.tracker_id.tolist() == [0]

    for frame in range(4, 4 + missed_frames):
        if not skip_update:
            tracker.update(_EMPTY, timestamp=frame / frame_rate)
    result = tracker.update(_DET, timestamp=(4 + missed_frames) / frame_rate)
    assert 0 not in result.tracker_id


@pytest.mark.parametrize(
    "frame_rate, start_time, clock, first_frame",
    [
        pytest.param(rate, start, "float", 0, id=f"{rate:g}fps-{name}")
        for name, start in [("zero-based-clock", 0.0), ("unix-clock", 1_700_000_000.0)]
        for rate in [30.0, 300.0, 600.0, 1000.0]
    ]
    # A frame period below the float tolerance; a Unix clock cannot resolve it.
    + [pytest.param(5_000_000.0, 0.0, "float", 0, id="5e+06fps-zero-based-clock")]
    # The first frame decides whether the gap over the skipped frame is rounded up or down.
    + [
        pytest.param(rate, 0.0, "milliseconds", first, id=f"{rate:g}fps-millisecond-clock-from-frame-{first}")
        for rate in [300.0, 400.0, 480.0, 600.0]
        for first in range(3)
    ]
    # Two frames last 3.9992 ms here and read 3 ms only when the rounding drifts over a boundary, as at this frame.
    + [pytest.param(500.1, 0.0, "milliseconds", 1246, id="500.1fps-millisecond-clock-rounding-drift")]
    # Two frames read 3 ms here too, and subtracting the Unix timestamps gives less than 1.5 frame periods (2.99994 ms).
    # Neighbouring floats are twice as far apart from 2038 on.
    + [
        pytest.param(500.01, 1_700_000_000.009, "milliseconds", 12495, id="500.01fps-millisecond-unix-clock"),
        pytest.param(500.01, 2_200_000_000.0, "milliseconds", 12499, id="500.01fps-millisecond-unix-clock-after-2038"),
    ],
)
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_skipped_update_expires_track_with_zero_budget(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    frame_rate: float,
    start_time: float,
    clock: str,
    first_frame: int,
) -> None:
    """With ``lost_track_buffer=0`` an ID survives a one-frame gap but not a two-frame gap, also at high FPS."""

    def timestamp(frame: int) -> float:
        return _read_clock(start_time + (first_frame + frame) / frame_rate, clock)

    tracker = _make_timestamp_aware_tracker(
        tracker_cls, tracklet_cls, extra_kwargs, frame_rate=frame_rate, lost_track_buffer=0
    )
    seen = [tracker.update(_DET, timestamp=timestamp(frame)).tracker_id.tolist() for frame in range(4)]
    assert seen[-1] == [0]

    # Frame 4 never reaches the tracker.
    result = tracker.update(_DET, timestamp=timestamp(5))
    assert 0 not in result.tracker_id


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_two_frame_gap_rounded_short_expires_track(
    tracker_cls: type, tracklet_cls: type[BaseTracklet], extra_kwargs: dict[str, Any]
) -> None:
    """A skipped frame whose two periods round one float step short still expires the track."""
    # One period is 8.5 float steps of a Unix timestamp, and frames 3 and 5 read 16 steps apart, not 17.
    frame_rate = 2**23 / 17
    tracker = _make_timestamp_aware_tracker(
        tracker_cls, tracklet_cls, extra_kwargs, frame_rate=frame_rate, lost_track_buffer=0
    )
    for frame in range(4):
        tracker.update(_DET, timestamp=1_700_000_000.0 + frame / frame_rate)

    result = tracker.update(_DET, timestamp=1_700_000_000.0 + 5 / frame_rate)

    assert 0 not in result.tracker_id


@pytest.mark.parametrize(
    "frame_rate, start_time",
    [
        pytest.param(500.01, 0.0, id="500.01fps"),
        pytest.param(500.1, 0.0, id="500.1fps"),
        # In the cases below, subtracting the timestamps gives slightly more than 1.5 frame periods.
        pytest.param(500.15, 0.0, id="500.15fps-gap-rounds-up"),
        pytest.param(500.12, 1_700_000_000.0, id="500.12fps-unix-clock-gap-rounds-up"),
        # Less than 2 us per frame, where only the minimum of 1.5 periods sets the limit.
        pytest.param(700_000.0, 1_700_000_000.0, id="700000fps-unix-clock-gap-rounds-up"),
    ],
)
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_gap_of_one_and_a_half_frames_keeps_track_just_below_two_ms_per_frame(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    frame_rate: float,
    start_time: float,
) -> None:
    """On a clock that resolves the gap, neither a cap nor timestamp rounding cuts the limit below 1.5 frame periods."""
    tracker = _make_timestamp_aware_tracker(
        tracker_cls, tracklet_cls, extra_kwargs, frame_rate=frame_rate, lost_track_buffer=0
    )
    for frame in range(4):
        tracker.update(_DET, timestamp=start_time + frame / frame_rate)

    result = tracker.update(_DET, timestamp=start_time + 4.5 / frame_rate)
    assert result.tracker_id.tolist() == [0]


@pytest.mark.parametrize("tracker_cls, tracklet_cls, extra_kwargs", TIMESTAMP_AWARE_TRACKERS)
def test_extreme_frame_rate_does_not_overflow(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    """A positive frame rate whose period overflows in milliseconds still updates."""
    tracker = _make_timestamp_aware_tracker(tracker_cls, tracklet_cls, extra_kwargs, frame_rate=1e-305)
    tracker.update(_DET, timestamp=0.0)

    result = tracker.update(_DET, timestamp=1.0)
    assert len(result) == 1


@pytest.mark.parametrize("tracker_cls, tracklet_cls, extra_kwargs", TIMESTAMP_AWARE_TRACKERS)
def test_observed_miss_uses_configured_budget_at_irregular_cadence(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    """Expire an already-missed track before the relaxed cutoff for an active track."""
    tracker = _make_timestamp_aware_tracker(
        tracker_cls, tracklet_cls, extra_kwargs, frame_rate=5.0, lost_track_buffer=5
    )
    seen = [tracker.update(_DET, timestamp=t).tracker_id.tolist() for t in (0.0, 0.2, 0.4, 0.6)]
    assert seen[-1] == [0]

    assert len(tracker.update(_EMPTY, timestamp=0.7)) == 0
    assert [track.tracker_id for track in tracker.tracks] == [0]
    # The observed miss fits the 5/30 s budget, but the accumulated 0.2 s does not.
    # It still fits the 0.3 s cutoff reserved for a track matched on the preceding frame.
    result = tracker.update(_DET, timestamp=0.8)
    assert len(result) == 1
    assert 0 not in result.tracker_id
    assert tracker.update(_DET, timestamp=0.85).tracker_id.tolist() == [1]


@pytest.mark.parametrize("clock", ["float", "milliseconds"])
@pytest.mark.parametrize("last_seen_frame", [1, 2, 3])
@pytest.mark.parametrize("lost_track_buffer", [5, 10, 20, 30])
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_time_pruning_keeps_track_for_whole_budget_at_reference_fps(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    lost_track_buffer: int,
    last_seen_frame: int,
    clock: str,
) -> None:
    """A track unseen for exactly its budget is kept, and dropped one frame later.

    At 30 FPS the budget is ``lost_track_buffer`` frame periods, so the last kept step sits right on it. The elapsed
    time is a sum of timestamp differences and comes out a hair over or under depending on the budget and on which frame
    the track was last seen at.
    """
    frame_rate = 30.0
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        frame_rate=frame_rate,
        lost_track_buffer=lost_track_buffer,
    )

    def timestamp(frame: int) -> float:
        if clock == "milliseconds":
            # cv2.CAP_PROP_POS_MSEC reports whole milliseconds.
            return round(frame / frame_rate * 1000.0) / 1000.0
        return frame / frame_rate

    # Two detections, so trackers that confirm on consecutive updates hold a confirmed track.
    tracker.update(_DET, timestamp=timestamp(last_seen_frame - 1))
    tracker.update(_DET, timestamp=timestamp(last_seen_frame))
    for frame in range(last_seen_frame + 1, last_seen_frame + lost_track_buffer + 1):
        tracker.update(_EMPTY, timestamp=timestamp(frame))
    assert len(tracker.tracks) == 1

    tracker.update(_EMPTY, timestamp=timestamp(last_seen_frame + lost_track_buffer + 1))
    assert len(tracker.tracks) == 0


@pytest.mark.parametrize(
    "start_time, lost_track_buffer, overrun, keeps_id",
    [
        pytest.param(1_700_000_000.0, 5, 0.001, True, id="unix-clock-rounding-boundary"),
        pytest.param(0.0, 1, 0.00125, False, id="beyond-clock-rounding"),
    ],
)
def test_timestamp_reassociation_respects_clock_rounding_allowance(
    start_time: float, lost_track_buffer: int, overrun: float, keeps_id: bool
) -> None:
    """Apply the clock allowance before reusing a confirmed track ID."""
    tracker = ByteTrackTracker(lost_track_buffer=lost_track_buffer, track_activation_threshold=0.5)
    tracker.update(_DET, timestamp=start_time)
    confirmed = tracker.update(_DET, timestamp=start_time + 1 / 30)
    returned = tracker.update(_DET, timestamp=start_time + (1 + lost_track_buffer) / 30 + overrun)

    assert confirmed.tracker_id is not None
    assert confirmed.tracker_id[0] >= 0
    assert returned.tracker_id is not None
    assert (confirmed.tracker_id[0] == returned.tracker_id[0]).item() is keeps_id


@pytest.mark.parametrize("frame_rate", [30.0, 300.0, 1000.0])
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_zero_time_budget_prunes_on_first_missed_frame(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    frame_rate: float,
) -> None:
    """``lost_track_buffer=0`` gets no clock slack, so the first miss prunes the track.

    Above a few hundred FPS a frame is shorter than the slack a positive budget gets, so the slack must not apply here.
    """
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        frame_rate=frame_rate,
        lost_track_buffer=0,
    )

    tracker.update(_DET, timestamp=0.0)
    tracker.update(_DET, timestamp=1 / frame_rate)
    assert len(tracker.tracks) == 1

    tracker.update(_EMPTY, timestamp=2 / frame_rate)
    assert len(tracker.tracks) == 0


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    FRAME_BUDGET_TRACKERS,
)
def test_no_timestamp_uses_frame_budget(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        lost_track_buffer=5,
    )
    tracker.update(_DET)
    for _ in range(5):
        tracker.update(_make_detections([], []))
    assert len(tracker.tracks) == 1
    tracker.update(_make_detections([], []))
    assert len(tracker.tracks) == 0


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    FRAME_BUDGET_TRACKERS,
)
def test_mixed_timestamp_then_fixed_uses_frame_budget(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        lost_track_buffer=3,
    )
    tracker.update(_DET, timestamp=0.0)
    assert tracker.tracks[0].time_since_update_seconds == 0.0
    for _ in range(3):
        tracker.update(_make_detections([], []))
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].time_since_update_seconds == 0.0
    tracker.update(_make_detections([], []))
    assert len(tracker.tracks) == 0


def _confirmation_pattern(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    *,
    use_timestamps: bool,
    n_frames: int = 10,
    frame_rate: float = 30.0,
) -> list[bool]:
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        frame_rate=frame_rate,
        lost_track_buffer=30,
    )
    confirmed: list[bool] = []
    for i in range(n_frames):
        ts = i / frame_rate if use_timestamps else None
        result = tracker.update(_DET, timestamp=ts)
        if result.tracker_id is not None and len(result.tracker_id):
            confirmed.append(int(result.tracker_id[0]) >= 0)
        else:
            confirmed.append(False)
    return confirmed


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_same_confirmation_pattern_at_reference_fps(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    fixed_pattern = _confirmation_pattern(tracker_cls, tracklet_cls, extra_kwargs, use_timestamps=False)
    dynamic_pattern = _confirmation_pattern(tracker_cls, tracklet_cls, extra_kwargs, use_timestamps=True)
    assert fixed_pattern == dynamic_pattern


def _process_noise_after_a_few_frames(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    *,
    clock: str,
    frame_rate: float = 30.0,
) -> np.ndarray:
    """Return the ``Q`` a tracklet ends up running with under the given clock."""
    tracker = _make_timestamp_aware_tracker(
        tracker_cls,
        tracklet_cls,
        extra_kwargs,
        frame_rate=frame_rate,
        lost_track_buffer=30,
    )
    for i in range(6):
        if clock == "fixed":
            timestamp = None
        elif clock == "float":
            timestamp = i / frame_rate
        elif clock == "milliseconds":
            # cv2.CAP_PROP_POS_MSEC reports whole milliseconds.
            timestamp = round(i / frame_rate * 1000.0) / 1000.0
        elif clock == "double-rate":
            timestamp = i / (2.0 * frame_rate)
        else:
            raise ValueError(clock)
        x = 100.0 + 6.0 * i
        tracker.update(_make_detections([[x, 100.0, x + 50.0, 200.0]], [0.9]), timestamp=timestamp)
    return np.asarray(tracker.tracks[0].state_estimator.kf.process_noise, dtype=np.float64).copy()


@pytest.mark.parametrize("clock", ["float", "milliseconds"])
@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_same_process_noise_at_reference_fps(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
    clock: str,
) -> None:
    """A steady stream at the reference FPS runs the tracker's configured ``Q``.

    ``frame_step`` is ``(t - t_prev) * frame_rate``, which lands near ``1.0``
    but never on it, so this is the case an exact ``== 1.0`` comparison misses:
    every step took the gap path and ran a ``Q`` rebuilt from the velocity
    diagonal instead of the configured one.

    ``Q`` is asserted rather than the output boxes on purpose. ``Q`` does not
    enter the predicted state (``x = F @ x``) — it enters the covariance, which
    sets the Kalman gain, so its effect on the boxes only becomes measurable
    once detections compete for association in a crowded scene. Asserting the
    matrix keeps the regression observable in a unit test.
    """
    fixed = _process_noise_after_a_few_frames(tracker_cls, tracklet_cls, extra_kwargs, clock="fixed")
    dynamic = _process_noise_after_a_few_frames(tracker_cls, tracklet_cls, extra_kwargs, clock=clock)

    np.testing.assert_array_equal(dynamic, fixed)


@pytest.mark.parametrize(
    "tracker_cls, tracklet_cls, extra_kwargs",
    TIMESTAMP_AWARE_TRACKERS,
)
def test_position_noise_is_kept_when_source_is_faster_than_frame_rate(
    tracker_cls: type[BaseTracker],
    tracklet_cls: type[BaseTracklet],
    extra_kwargs: dict[str, Any],
) -> None:
    """A 60 FPS source with ``frame_rate=30`` keeps position noise and scales velocity noise."""
    fixed = _process_noise_after_a_few_frames(tracker_cls, tracklet_cls, extra_kwargs, clock="fixed")
    fast = _process_noise_after_a_few_frames(tracker_cls, tracklet_cls, extra_kwargs, clock="double-rate")

    ratio = np.diag(fast) / np.diag(fixed)
    velocity = np.arange(len(ratio)) >= 4
    np.testing.assert_allclose(ratio, np.where(velocity, 4.0, 1.0))


def test_mcbyte_predict_forwards_frame_rate_for_mid_band_gap() -> None:
    """McByte's ``predict()`` must forward ``frame_rate`` for a mid-band gap.

    ``frame_step=1.15`` sits outside the fixed 0.1 frame-unit fallback tolerance but inside the fps-scaled ``0.004 *
    frame_rate`` band at 60 FPS (0.24) — the exact divergence zone a dropped ``frame_rate`` falls out of.

    Asserted directly on the tracklet right after ``predict()``: McByte's ``predict()`` rebuilds ``Q`` from the current
    bbox scale via ``_refresh_process_noise_from_state`` before running the motion model, and the next ``predict()``
    call would recalibrate it again — so the tracklet's state right after this single ``predict()`` call is the only
    place the ``frame_step`` handling is observable in isolation.
    """
    box = np.array([100.0, 100.0, 150.0, 200.0], dtype=np.float32)
    nominal = McByteTracklet(initial_bbox=box)
    nominal.predict(PredictTiming(frame_step=1.0, elapsed_seconds=1.0 / 60.0, frame_rate=60.0))

    gapped = McByteTracklet(initial_bbox=box)
    gapped.predict(PredictTiming(frame_step=1.15, elapsed_seconds=1.15 / 60.0, frame_rate=60.0))

    np.testing.assert_array_equal(
        np.asarray(gapped.state_estimator.kf.process_noise, dtype=np.float64),
        np.asarray(nominal.state_estimator.kf.process_noise, dtype=np.float64),
    )


@pytest.mark.parametrize(
    ("tracker_cls", "extra_kwargs"),
    [
        pytest.param(OCSORTTracker, {}, id="ocsort-default-xcycsr"),
        pytest.param(
            SORTTracker,
            {"state_estimator_class": XCYCSRStateEstimator},
            id="sort-xcycsr",
        ),
        pytest.param(
            ByteTrackTracker,
            {"state_estimator_class": XCYCSRStateEstimator},
            id="bytetrack-xcycsr",
        ),
        pytest.param(
            BoTSORTTracker,
            {"state_estimator_class": XCYCSRStateEstimator, "enable_cmc": False},
            id="botsort-xcycsr",
        ),
        pytest.param(
            CBIoUTracker,
            {"state_estimator_class": XCYCSRStateEstimator},
            id="cbiou-xcycsr",
        ),
        pytest.param(
            McByteTracker,
            {"state_estimator_class": XCYCSRStateEstimator, "enable_cmc": False},
            id="mcbyte-xcycsr",
        ),
    ],
)
def test_xcycsr_shrinking_box_survives_timestamp_gap_without_nan(
    tracker_cls: type[BaseTracker], extra_kwargs: dict[str, Any]
) -> None:
    """A shrinking box plus a sub-second timestamp gap must not crash XCYCSR trackers.

    The XCYCSR filter tracks scale (area) with a velocity term. A box that
    shrinks each frame builds a negative scale velocity ``vs`` that still passes
    the one-frame guard (``s + vs > 0``). In timestamp mode a gap produces
    ``frame_step = elapsed * frame_rate > 1``, and ``predict`` extrapolates scale
    as ``s + frame_step * vs``. Guarding only the one-frame case let the scale go
    negative, so ``xcycsr_to_xyxy`` took ``sqrt`` of it and emitted NaN boxes,
    crashing association with ``ValueError: boxes_1 contains non-finite values``.
    The clamp now guards the projected scale over ``frame_step``. OC-SORT uses
    XCYCSR by default; SORT and ByteTrack hit the same path when configured
    with it.
    """
    params: dict[str, Any] = {"frame_rate": 30.0, **extra_kwargs}  # defaults otherwise
    tracker = tracker_cls(**params)
    fps = 30.0
    t = 0.0
    w, h = 120.0, 260.0
    for _ in range(8):  # establish a shrinking track -> negative scale velocity
        x1, y1 = 500 - w / 2, 300 - h / 2
        tracker.update(_make_detections([[x1, y1, x1 + w, y1 + h]], [0.9]), timestamp=t)
        t += 1.0 / fps
        w *= 0.97
        h *= 0.97

    # NOTE: Large frame-step gaps may trigger pre-existing Kalman covariance
    # RuntimeWarnings in dt^4 propagation; this is intentionally out of scope.
    # Half-second gap: frame_step = 15, well within the lost-track horizon.
    result = tracker.update(sv.Detections.empty(), timestamp=t + 0.5)

    assert result is not None
    assert len(tracker.tracks) > 0, "Tracker lost all tracks after timestamp gap"
    for tracklet in tracker.tracks:
        assert np.all(np.isfinite(tracklet.get_state_bbox()))


def test_ocsort_keeps_speed_when_lost_track_returns_on_repeated_timestamp() -> None:
    """A track matched on a repeated timestamp replays the time it was lost, not a zero step."""
    tracker = OCSORTTracker(frame_rate=30.0)

    def box_at(frame: int) -> sv.Detections:
        return _make_detections([[100.0 + 5 * frame, 100.0, 160.0 + 5 * frame, 280.0]])

    for frame in range(30):
        tracker.update(box_at(frame), timestamp=frame / 30)
    for frame in (30, 31, 39):
        tracker.update(_make_detections([]), timestamp=frame / 30)
    with pytest.warns(UserWarning, match="duplicate timestamp"):
        tracker.update(box_at(39), timestamp=39 / 30)

    before = tracker.tracks[0].get_state_bbox().copy()
    after = tracker.tracks[0].predict()
    np.testing.assert_allclose(after - before, [5.0, 0.0, 5.0, 0.0], atol=0.05)


def _ocsort_before_occlusion() -> OCSORTTracker:
    """Return a mature track moving five pixels per frame."""
    tracker = OCSORTTracker(frame_rate=30.0, minimum_consecutive_frames=1)
    for frame in range(30):
        x1 = 100.0 + 5.0 * frame
        tracker.update(_make_detections([[x1, 100.0, x1 + 120.0, 280.0]]), timestamp=frame / 30)
    return tracker


def test_ocsort_duplicate_rematch_replays_single_timed_miss() -> None:
    """A repeated-timestamp recovery has the posterior of an equally long advancing recovery."""
    duplicate = _ocsort_before_occlusion()
    advancing = _ocsort_before_occlusion()
    duplicate_tracklet = duplicate.tracks[0]
    detection = _make_detections([[250.0, 100.0, 370.0, 280.0]])
    duplicate.update(sv.Detections.empty(), timestamp=33 / 30)
    advancing.update(sv.Detections.empty(), timestamp=30 / 30)

    with pytest.warns(UserWarning, match="duplicate timestamp"):
        result = duplicate.update(detection, timestamp=33 / 30)
    expected_result = advancing.update(detection, timestamp=33 / 30)

    assert duplicate.tracks[0] is duplicate_tracklet
    np.testing.assert_array_equal(result.tracker_id, expected_result.tracker_id)
    actual = duplicate_tracklet.state_estimator.get_state()
    expected = advancing.tracks[0].state_estimator.get_state()
    np.testing.assert_allclose(actual["state"], expected["state"])
    np.testing.assert_allclose(actual["state_covariance"], expected["state_covariance"])


@pytest.mark.parametrize(
    ("rematch_frame", "duplicate_rematch"),
    [pytest.param(29, True, id="same-time"), pytest.param(30, False, id="advancing-time")],
)
def test_ocsort_duplicate_only_miss_adds_no_replay(rematch_frame: int, duplicate_rematch: bool) -> None:
    """A zero-duration miss preserves the posterior on a repeated or advancing rematch."""
    missed = _ocsort_before_occlusion()
    direct = _ocsort_before_occlusion()
    detection = _make_detections([[251.0, 100.0, 371.0, 280.0]])
    with pytest.warns(UserWarning, match="duplicate timestamp"):
        missed.update(sv.Detections.empty(), timestamp=29 / 30)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        missed.update(detection, timestamp=rematch_frame / 30)
        direct.update(detection, timestamp=rematch_frame / 30)

    assert sum("duplicate timestamp" in str(warning.message) for warning in caught) == 2 * duplicate_rematch

    actual = missed.tracks[0].state_estimator.get_state()
    expected = direct.tracks[0].state_estimator.get_state()
    np.testing.assert_array_equal(actual["state"], expected["state"])
    np.testing.assert_array_equal(actual["state_covariance"], expected["state_covariance"])


@pytest.mark.parametrize(
    "estimator_class",
    [XCYCSRStateEstimator, XCYCWHStateEstimator, XYXYStateEstimator],
)
@pytest.mark.parametrize(
    "degenerate",
    [
        pytest.param([130.0, 100.0, 130.0, 280.0], id="zero-width"),
        pytest.param([100.0, 100.0, 160.0, 100.0], id="zero-height"),
        pytest.param([100.0, 0.0, 160.0, 0.000001], id="tiny-height"),
    ],
)
@pytest.mark.parametrize("rematch_frame", [pytest.param(1, id="repeated"), pytest.param(2, id="later")])
def test_ocsort_lost_track_survives_a_degenerate_rematch(
    estimator_class: type[BaseStateEstimator], degenerate: list[float], rematch_frame: int
) -> None:
    """Replaying towards a box without area keeps the filter finite, so the next frame still tracks."""
    tracker = OCSORTTracker(
        minimum_iou_threshold=0.0, minimum_consecutive_frames=1, state_estimator_class=estimator_class
    )
    box = [100.0, 100.0, 160.0, 280.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tracker.update(_make_detections([box]), timestamp=0.0)
        tracker.update(_make_detections([]), timestamp=1 / 30)
        tracker.update(_make_detections([degenerate]), timestamp=rematch_frame / 30)
        result = tracker.update(_make_detections([box]), timestamp=3 / 30)

    assert result.tracker_id is not None
    assert result.tracker_id.tolist() == [0]
    for track in tracker.tracks:
        assert np.isfinite(track.get_state_bbox()).all()
        assert np.isfinite(track.state_estimator.kf.state_covariance).all()


@pytest.mark.parametrize(
    "box", [pytest.param([0.0, 0.0, 2e19, 10.0], id="wide"), pytest.param([0.0, 0.0, 10.0, 2e19], id="tall")]
)
@pytest.mark.parametrize("rematch_frame", [pytest.param(1, id="repeated"), pytest.param(2, id="later")])
def test_ocsort_replay_of_a_very_large_float32_box_stays_finite(box: list[float], rematch_frame: int) -> None:
    """The squared width or height of such a box does not fit float32."""
    tracker = OCSORTTracker(minimum_consecutive_frames=1)
    detections = sv.Detections(
        xyxy=np.array([box], dtype=np.float32), confidence=np.array([0.9]), class_id=np.array([0])
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        tracker.update(detections, timestamp=0.0)
        tracker.update(sv.Detections.empty(), timestamp=1 / 30)
        tracker.update(detections, timestamp=rematch_frame / 30)
        result = tracker.update(detections, timestamp=3 / 30)

    assert result.tracker_id is not None
    assert result.tracker_id.tolist() == [0]
    for track in tracker.tracks:
        assert np.isfinite(track.state_estimator.kf.state).all()
        assert np.isfinite(track.state_estimator.kf.state_covariance).all()


def _ocsort_filter_after_half_frame_replay(clock: float) -> tuple[np.ndarray, np.ndarray]:
    """Lose a track for one and a half frames, match it again and return its filter state and covariance."""
    tracker = OCSORTTracker(frame_rate=30.0, minimum_consecutive_frames=1)
    box = [100.0, 100.0, 160.0, 280.0]
    for frame in range(-29, 1):
        tracker.update(_make_detections([box]), timestamp=clock + frame / 30)

    tracker.update(_make_detections([]), timestamp=clock + 0.025)
    result = tracker.update(_make_detections([[130.0, 100.0, 190.0, 280.0]]), timestamp=clock + 0.05)

    assert result.tracker_id is not None
    assert result.tracker_id.tolist() == [0]
    kalman_filter = tracker.tracks[0].state_estimator.kf
    return kalman_filter.state.copy(), kalman_filter.state_covariance.copy()


@pytest.mark.parametrize("clock", [1.0, 2.0, 100.0, 1_700_000_000.0])
def test_ocsort_half_frame_gap_replays_alike_on_any_clock(clock: float) -> None:
    """A lost time of one and a half frames takes the same replay steps wherever the clock starts."""
    state, covariance = _ocsort_filter_after_half_frame_replay(clock)
    expected_state, expected_covariance = _ocsort_filter_after_half_frame_replay(0.0)

    # One replay step more or fewer moves both by far more than clock rounding does.
    np.testing.assert_allclose(state, expected_state, atol=1e-3)
    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-3)


def test_ocsort_replay_keeps_float32_precision_of_ordinary_boxes() -> None:
    """A borderline match after a replay keeps the ID that 2.7.2 gave it."""
    tracker = OCSORTTracker(minimum_consecutive_frames=1)

    def box_at(x: float) -> sv.Detections:
        xyxy = np.array([[x, 0.0, x + 60.0, 180.0]], dtype=np.float32)
        return sv.Detections(xyxy=xyxy, confidence=np.array([0.9]), class_id=np.array([0]))

    tracker.update(box_at(0.0))
    tracker.update(sv.Detections.empty())
    tracker.update(sv.Detections.empty())
    tracker.update(box_at(7.0))
    result = tracker.update(box_at(41.6408))

    assert result.tracker_id is not None
    assert result.tracker_id.tolist() == [0]
