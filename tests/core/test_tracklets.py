# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Shared and tracker-specific contracts for tracklet objects.

Tracklets are the internal per-object state managed by a tracker.  The
tests here operate directly on tracklet instances rather than going through
the tracker's update() loop.

Sections
--------
1. Shared contracts: parametrized over all concrete tracklet classes
2. Tracklet-specific contracts: tests tied to a single tracklet class
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest

from trackers.core.botsort.tracklet import BoTSORTTracklet
from trackers.core.bytetrack.tracklet import ByteTrackTracklet
from trackers.core.ocsort.tracklet import OCSORTTracklet
from trackers.core.sort.tracklet import SORTTracklet
from trackers.utils.base_tracklet import BaseTracklet
from trackers.utils.predict_timing import PredictTiming
from trackers.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
    XCYCWHStateEstimator,
    XYXYStateEstimator,
)

# All concrete tracklet classes and their short IDs used as test suffixes.
_TRACKLET_PARAMS = [
    pytest.param(SORTTracklet, id="sort"),
    pytest.param(ByteTrackTracklet, id="bytetrack"),
    pytest.param(OCSORTTracklet, id="ocsort"),
    pytest.param(BoTSORTTracklet, id="botsort"),
]
_SUCCESSFUL_UPDATES_PARAMS = [
    pytest.param(SORTTracklet, id="sort"),
    pytest.param(BoTSORTTracklet, id="botsort"),
]

_BBOX = np.array([10.0, 20.0, 30.0, 40.0])
_BBOX2 = np.array([12.0, 22.0, 32.0, 42.0])


@pytest.fixture
def bbox() -> np.ndarray:
    return _BBOX.copy()


def _new_tracklet(tracklet_class: type[BaseTracklet], bbox: np.ndarray) -> BaseTracklet:
    """Construct a concrete tracklet class with default constructor params."""
    return tracklet_class(bbox)  # type: ignore[call-arg]


# ==========================================================================
# 1. Shared tracklet contracts
# ==========================================================================


@pytest.mark.parametrize("tracklet_class", _TRACKLET_PARAMS)
def test_tracklet_starts_with_zero_time_since_update(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Every tracklet must start with time_since_update == 0."""
    assert _new_tracklet(tracklet_class, _BBOX).time_since_update == 0


@pytest.mark.parametrize("tracklet_class", _TRACKLET_PARAMS)
def test_tracklet_predict_increments_time_since_update(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Predict() must increment time_since_update by 1 each call."""
    t = _new_tracklet(tracklet_class, _BBOX)
    t.predict()
    assert t.time_since_update == 1
    t.predict()
    assert t.time_since_update == 2


@pytest.mark.parametrize("tracklet_class", _TRACKLET_PARAMS)
def test_tracklet_predict_increments_age(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Predict() must increment age by 1 each call."""
    t = _new_tracklet(tracklet_class, _BBOX)
    initial_age = t.age
    t.predict()
    assert t.age == initial_age + 1


@pytest.mark.parametrize("tracklet_class", _TRACKLET_PARAMS)
def test_tracklet_predict_returns_finite_bbox(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Predict() must always return finite bbox coordinates."""
    t = _new_tracklet(tracklet_class, _BBOX)
    for _ in range(10):
        bbox_out = t.predict()
        assert np.all(np.isfinite(bbox_out))


@pytest.mark.parametrize("tracklet_class", _TRACKLET_PARAMS)
def test_tracklet_update_resets_time_since_update(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Update(bbox) must reset time_since_update to 0."""
    t = _new_tracklet(tracklet_class, _BBOX)
    t.predict()
    assert t.time_since_update == 1
    t.update(_BBOX2)
    assert t.time_since_update == 0


@pytest.mark.parametrize("tracklet_class", _SUCCESSFUL_UPDATES_PARAMS)
def test_tracklet_starts_with_one_successful_update(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Construction counts as the first successful update for SORT-like counters."""
    tracklet = _new_tracklet(tracklet_class, _BBOX)
    assert getattr(tracklet, "number_of_successful_updates") == 1


@pytest.mark.parametrize("tracklet_class", _SUCCESSFUL_UPDATES_PARAMS)
def test_tracklet_update_increments_successful_updates(
    tracklet_class: type[BaseTracklet],
) -> None:
    """Update(bbox) increments number_of_successful_updates for SORT-like counters."""
    tracklet = _new_tracklet(tracklet_class, _BBOX)
    before = getattr(tracklet, "number_of_successful_updates")
    tracklet.update(_BBOX2)
    assert getattr(tracklet, "number_of_successful_updates") == before + 1


# ==========================================================================
# 2. Tracklet-specific contracts
# ==========================================================================


def test_sort_tracklet_predict_does_not_drift_bbox(bbox: np.ndarray) -> None:
    """A single predict() step must not move the bbox of a freshly created tracklet."""
    tracklet = SORTTracklet(bbox)
    initial_bbox = tracklet.get_state_bbox().copy()

    tracklet.predict()

    assert tracklet.time_since_update == 1
    np.testing.assert_allclose(tracklet.get_state_bbox(), initial_bbox, atol=1e-6)


def test_bytetrack_tracklet_starts_with_one_successful_consecutive_update(
    bbox: np.ndarray,
) -> None:
    """Construction counts as the first successful consecutive update."""
    tracklet = ByteTrackTracklet(bbox)
    assert tracklet.number_of_successful_consecutive_updates == 1


def test_ocsort_oru_triggers_on_single_frame_gap(bbox: np.ndarray) -> None:
    """A direct tracklet update replays a missed frame even without an explicit miss notification."""
    tracklet = OCSORTTracklet(bbox)

    # Provide a second observation so last_observation / velocity are set.
    second_bbox = np.array([15.0, 25.0, 35.0, 45.0])
    tracklet.predict()
    tracklet.update(second_bbox)
    assert tracklet._observed is True
    assert tracklet._frozen_state is None

    last_match_state = tracklet.state_estimator.get_state()["state"]
    # No association notification follows this direct prediction.
    tracklet.predict()
    assert tracklet._observed is True
    assert tracklet._frozen_state is None

    # Re-match frame: predict() fires the freeze at its very start
    # (time_since_update > 0 AND _observed), then update() unfreezes.
    re_match_bbox = np.array([20.0, 30.0, 40.0, 50.0])
    tracklet.predict()
    assert tracklet._observed is False
    assert tracklet._frozen_state is not None
    np.testing.assert_array_equal(tracklet._frozen_state["state"], last_match_state)

    tracklet.update(re_match_bbox)
    assert tracklet._frozen_state is None  # _unfreeze() cleared it
    assert tracklet._observed is True


_ORU_ESTIMATOR_PARAMS = [
    pytest.param(XCYCSRStateEstimator, id="xcycsr"),
    pytest.param(XYXYStateEstimator, id="xyxy"),
    pytest.param(XCYCWHStateEstimator, id="xcycwh"),
]
_ORU_START_BBOX = np.array([100.0, 100.0, 150.0, 200.0])
_ORU_REMATCH_BBOX = np.array([140.0, 100.0, 190.0, 200.0])
# Same centre track as above but 60x120 instead of 50x100, so the w/h interpolation is exercised.
_ORU_RESIZED_REMATCH_BBOX = np.array([140.0, 100.0, 200.0, 220.0])


def _ocsort_tracklet_awaiting_rematch(
    estimator_class: type[BaseStateEstimator], dtype: str = "float64"
) -> OCSORTTracklet:
    """Build an OC-SORT tracklet moving right 5 px/frame that missed two frames.

    The re-match frame's ``predict()`` has already run, so the next ``update()`` triggers ORU over a three-frame gap.
    """
    tracklet = OCSORTTracklet(_ORU_START_BBOX.astype(dtype), state_estimator_class=estimator_class)
    for step in range(1, 6):
        tracklet.predict()
        tracklet.update((_ORU_START_BBOX + np.array([5.0 * step, 0.0, 5.0 * step, 0.0])).astype(dtype))
    for _ in range(3):  # two missed frames plus the re-match frame
        tracklet.predict()
    return tracklet


class TestOCSORTOruMeasurementEncoding:
    """ORU virtual observations must be encoded in the estimator's measurement space."""

    @pytest.mark.parametrize("estimator_class", _ORU_ESTIMATOR_PARAMS)
    def test_rematch_posterior_matches_observation(self, estimator_class: type[BaseStateEstimator]) -> None:
        tracklet = _ocsort_tracklet_awaiting_rematch(estimator_class)
        assert tracklet._frozen_state is not None

        tracklet.update(_ORU_REMATCH_BBOX.copy())

        expected = _ORU_REMATCH_BBOX
        np.testing.assert_allclose(tracklet.get_state_bbox(), expected, atol=1.0)

    @pytest.mark.parametrize(
        ("dtype", "wider_dtype"),
        [("uint8", "float64"), ("uint16", "float64"), ("uint64", "float64"), ("float16", "float32")],
    )
    @pytest.mark.parametrize("estimator_class", _ORU_ESTIMATOR_PARAMS)
    def test_rematch_to_the_left_matches_wider_boxes(
        self, estimator_class: type[BaseStateEstimator], dtype: str, wider_dtype: str
    ) -> None:
        """Unsigned boxes must not wrap, nor float16 boxes round, when a lost track returns with smaller corners."""
        rematch_bbox = np.array([90.0, 80.0, 140.0, 180.0])
        tracklet = _ocsort_tracklet_awaiting_rematch(estimator_class, dtype)
        reference = _ocsort_tracklet_awaiting_rematch(estimator_class, wider_dtype)

        tracklet.update(rematch_bbox.astype(dtype))
        reference.update(rematch_bbox.astype(wider_dtype))

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state, reference.state_estimator.kf.state)

    @pytest.mark.parametrize("estimator_class", _ORU_ESTIMATOR_PARAMS)
    def test_virtual_observations_use_estimator_measurement_encoding(
        self, estimator_class: type[BaseStateEstimator]
    ) -> None:
        tracklet = _ocsort_tracklet_awaiting_rematch(estimator_class)
        encode = tracklet.state_estimator.bbox_to_measurement
        time_gap = tracklet.time_since_update
        last_bbox = tracklet.last_observation.copy()
        delta = (_ORU_RESIZED_REMATCH_BBOX - last_bbox) / time_gap
        virtual_bboxes = [last_bbox + (i + 1) * delta for i in range(time_gap)]
        expected = [encode(bbox) for bbox in [*virtual_bboxes, _ORU_RESIZED_REMATCH_BBOX]]

        with patch.object(tracklet.state_estimator.kf, "update", wraps=tracklet.state_estimator.kf.update) as spy:
            tracklet.update(_ORU_RESIZED_REMATCH_BBOX.copy())

        assert spy.call_count == time_gap + 1  # virtual updates plus the final real one
        actual = [np.asarray(call.args[0]).reshape(4) for call in spy.call_args_list]
        np.testing.assert_allclose(actual, expected, rtol=1e-9)

    def test_xyxy_virtual_observations_are_raw_linear_interpolation(self) -> None:
        """XYXY measurements are the identity encoding, so ORU output must stay bit-identical to the raw boxes."""
        tracklet = _ocsort_tracklet_awaiting_rematch(XYXYStateEstimator)
        time_gap = tracklet.time_since_update
        last_bbox = tracklet.last_observation.copy()
        delta = (_ORU_RESIZED_REMATCH_BBOX - last_bbox) / time_gap
        expected = [last_bbox + (i + 1) * delta for i in range(time_gap)]

        with patch.object(tracklet.state_estimator.kf, "update", wraps=tracklet.state_estimator.kf.update) as spy:
            tracklet.update(_ORU_RESIZED_REMATCH_BBOX.copy())

        assert spy.call_count == time_gap + 1
        actual = [np.asarray(call.args[0]).reshape(4) for call in spy.call_args_list[:time_gap]]
        np.testing.assert_array_equal(actual, expected)


class TestOCSORTOruUnevenGaps:
    """ORU must replay the time that really passed while the track was lost."""

    @pytest.mark.parametrize(
        "gaps",
        [
            pytest.param([1.0, 1.0, 1.0], id="even"),
            pytest.param([1.0, 1.0, 8.0], id="long-last"),
            pytest.param([8.0, 1.0, 1.0], id="long-first"),
            pytest.param([1.0, 30.0], id="long-stall"),
            pytest.param([0.5, 0.5, 2.0], id="sub-frame"),
            pytest.param([1.0, 1.25], id="fractional-total"),
            pytest.param([0.15, 0.15], id="under-half-a-frame"),
        ],
    )
    @pytest.mark.parametrize("estimator_class", _ORU_ESTIMATOR_PARAMS)
    def test_rematch_keeps_constant_speed(self, estimator_class: type[BaseStateEstimator], gaps: list[float]) -> None:
        """An object moving at a constant speed keeps that speed after it was lost."""
        speed = np.array([5.0, 0.0, 5.0, 0.0])
        tracklet = OCSORTTracklet(_ORU_START_BBOX, state_estimator_class=estimator_class)
        for step in range(1, 31):
            tracklet.predict()
            tracklet.update(_ORU_START_BBOX + step * speed)
        for gap in gaps:
            tracklet.predict(PredictTiming(frame_step=gap, elapsed_seconds=gap / 30, frame_rate=30.0))

        tracklet.update(_ORU_START_BBOX + (30 + sum(gaps)) * speed)

        before = tracklet.get_state_bbox().copy()
        tracklet.state_estimator.predict()
        np.testing.assert_allclose(tracklet.get_state_bbox() - before, speed, atol=0.05)

    @pytest.mark.parametrize(
        "gaps", [pytest.param(g, id="-".join(map(str, g))) for g in ([1, 1, 8], [8, 1, 1], [1, 8, 1], [9, 1])]
    )
    @pytest.mark.parametrize("estimator_class", _ORU_ESTIMATOR_PARAMS)
    def test_rematch_matches_equivalent_unit_step_occlusion(
        self, estimator_class: type[BaseStateEstimator], gaps: list[int]
    ) -> None:
        """Equal whole-frame gaps give the same replay result across schedules, even after a turn."""

        def rematch(steps: list[int]) -> dict:
            tracklet = OCSORTTracklet(_ORU_START_BBOX, state_estimator_class=estimator_class)
            for step in range(1, 6):
                tracklet.predict()
                tracklet.update(_ORU_START_BBOX + np.array([5.0 * step, 0.0, 5.0 * step, 0.0]))
            for step in steps:
                tracklet.predict(PredictTiming(frame_step=step, elapsed_seconds=step / 30, frame_rate=30.0))
            tracklet.update(_ORU_START_BBOX + np.array([0.0, 20.0, 5.0, 30.0]))
            return tracklet.state_estimator.get_state()

        actual, expected = rematch(gaps), rematch([1] * sum(gaps))

        np.testing.assert_allclose(actual["state"], expected["state"], rtol=1e-9)
        np.testing.assert_allclose(actual["state_covariance"], expected["state_covariance"], rtol=1e-9)

    @pytest.mark.parametrize("estimator_class", _ORU_ESTIMATOR_PARAMS)
    def test_replay_uses_tracker_frame_rate(self, estimator_class: type[BaseStateEstimator]) -> None:
        """Replayed predicts get the frame rate, which sets how close to one frame counts as nominal."""
        tracklet = OCSORTTracklet(_ORU_START_BBOX, state_estimator_class=estimator_class)
        for _ in range(2):
            tracklet.predict(PredictTiming(frame_step=1.15, elapsed_seconds=1.15 / 60, frame_rate=60.0))

        with patch.object(tracklet.state_estimator, "predict", wraps=tracklet.state_estimator.predict) as spy:
            # A repeated timestamp has no frame rate of its own
            tracklet.update(_ORU_REMATCH_BBOX, PredictTiming(frame_step=0.0, elapsed_seconds=0.0))

        np.testing.assert_allclose([call.args for call in spy.call_args_list], [(1.15, 60.0)] * 2)


def test_ocsort_replay_and_forward_prediction_use_timestamp_noise(bbox: np.ndarray) -> None:
    """Fractional replay and forward prediction use the same reference FPS."""
    tracklet = OCSORTTracklet(bbox)
    tracklet.predict(PredictTiming(frame_step=1.0, elapsed_seconds=1 / 64, frame_rate=64.0))
    tracklet.predict(PredictTiming(frame_step=1.5, elapsed_seconds=1.5 / 64, frame_rate=64.0))
    timing = PredictTiming(frame_step=1.25, elapsed_seconds=1.25 / 64, frame_rate=64.0)
    estimator = tracklet.state_estimator
    expected = estimator.motion.process_noise.build_process_noise(timing.frame_step, timing.frame_rate)

    tracklet.update(bbox)
    replay_noise = estimator.kf.process_noise.copy()
    tracklet.predict(timing)

    np.testing.assert_array_equal(replay_noise, expected)
    np.testing.assert_array_equal(estimator.kf.process_noise, expected)


def test_ocsort_sparse_replay_bounds_work_and_preserves_elapsed_frames(bbox: np.ndarray) -> None:
    """Sparse high-rate replay uses bounded steps covering the entire elapsed interval."""
    tracklet = OCSORTTracklet(bbox)
    timing = PredictTiming(frame_step=500_000.0, elapsed_seconds=0.1, frame_rate=5_000_000.0)
    tracklet.predict(timing)
    tracklet.predict(timing)

    with patch.object(tracklet.state_estimator, "predict", autospec=True) as predict:

        def count_step(*_args: float) -> None:
            if predict.call_count > 120:
                pytest.fail("Replay exceeded the step budget.")

        predict.side_effect = count_step
        tracklet.update(bbox)

    assert 1 < predict.call_count <= 120
    assert sum(call.args[0] for call in predict.call_args_list) == pytest.approx(1_000_000.0)


def test_ocsort_tracklet_accepts_positional_update_timing(bbox: np.ndarray) -> None:
    """A subclass forwarding timing can still update the parent tracklet."""
    tracklet = OCSORTTracklet(bbox)
    timing = PredictTiming(frame_step=1.0, elapsed_seconds=1 / 30, frame_rate=30.0)
    tracklet.predict(timing)

    tracklet.update(bbox, timing)

    np.testing.assert_allclose(tracklet.get_state_bbox(), bbox)
