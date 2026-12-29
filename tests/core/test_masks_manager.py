# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import supervision as sv

from trackers.core.masks import TrackletSnapshot
from trackers.core.masks.base import MaskOutput
from trackers.core.masks.dummy import DummyBoxMaskGenerator, DummyIdentityMaskPropagator
from trackers.core.masks.manager import MaskManager
from trackers.core.mcbyte.tracker import McByteTracker


class _FlakyMaskPropagator(DummyIdentityMaskPropagator):
    """Propagator that succeeds a bounded number of times, then fails.

    Unlike ``DummyIdentityMaskPropagator``, which never returns ``None`` once initialized, this test double reproduces a
    propagation-runtime failure (e.g. an external backend such as Cutie losing its internal memory) occurring mid-
    sequence, after the manager has already been initialized.
    """

    def __init__(self, succeed_calls: int = 1) -> None:
        super().__init__()
        self._succeed_calls = succeed_calls
        self._propagate_calls = 0

    def propagate(self, frame: np.ndarray) -> MaskOutput | None:
        self._propagate_calls += 1
        if self._propagate_calls > self._succeed_calls:
            return None
        return super().propagate(frame)


class _WrongResolutionMaskPropagator(DummyIdentityMaskPropagator):
    """Propagator that returns masks at a resolution different from the frame.

    Reproduces a backend that internally resizes or pads without upsampling back to the input frame grid, which would
    make mask-conditioning gate associations in the wrong coordinate space.
    """

    def propagate(self, frame: np.ndarray) -> MaskOutput | None:
        output = super().propagate(frame)
        if output is None or output.masks is None:
            return output
        num_masks = output.masks.shape[0]
        resized = np.zeros((num_masks, frame.shape[0] + 5, frame.shape[1]), dtype=output.masks.dtype)
        return MaskOutput(
            masks=resized,
            tracklet_mask_dict=output.tracklet_mask_dict,
            mask_avg_prob_dict=output.mask_avg_prob_dict,
        )


def _make_frame(h: int = 100, w: int = 120) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.uint8)


def _tracklet(
    tracker_id: int,
    xyxy: tuple[float, float, float, float],
) -> TrackletSnapshot:
    return TrackletSnapshot(
        tracker_id=tracker_id,
        xyxy=np.array(xyxy, dtype=np.float32),
    )


def test_dummy_box_mask_generator_returns_expected_shape() -> None:
    generator = DummyBoxMaskGenerator()
    frame = _make_frame()

    output = generator.generate(
        frame=frame,
        tracklets=[
            TrackletSnapshot(
                tracker_id=7,
                xyxy=np.array([10, 20, 30, 40], dtype=np.float32),
            )
        ],
    )

    assert output.masks is not None
    assert output.masks.shape == (1, 100, 120)
    assert output.tracklet_mask_dict == {7: 0}


def test_dummy_box_mask_generator_fills_detection_box() -> None:
    generator = DummyBoxMaskGenerator()
    frame = _make_frame()

    output = generator.generate(
        frame=frame,
        tracklets=[
            TrackletSnapshot(
                tracker_id=7,
                xyxy=np.array([10, 20, 30, 40], dtype=np.float32),
            )
        ],
    )

    assert output.masks is not None
    assert output.masks[0, 20:40, 10:30].all()
    assert not output.masks[0, :10, :10].any()
    assert output.masks.sum() == 20 * 20


def test_mask_manager_returns_none_without_previous_frame_or_tracklets() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=None,
        previous_tracklets=[],
    )

    assert output is None


def test_mask_manager_returns_none_without_propagator() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=None,
    )

    output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(
                tracker_id=3,
                xyxy=np.array([5, 6, 25, 30], dtype=np.float32),
            )
        ],
    )

    assert output is None


def test_mask_manager_uses_propagator_after_initialization() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    previous_tracklets = [
        TrackletSnapshot(
            tracker_id=3,
            xyxy=np.array([5, 6, 25, 30], dtype=np.float32),
        )
    ]

    first_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=previous_tracklets,
    )

    second_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(
                tracker_id=99,
                xyxy=np.array([50, 50, 70, 70], dtype=np.float32),
            )
        ],
    )

    assert first_output is not None
    assert second_output is not None
    assert second_output.tracklet_mask_dict == first_output.tracklet_mask_dict


def test_mask_manager_propagates_after_initialization_without_visible_tracklets() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    first_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
        ],
    )

    second_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[],
    )

    assert first_output is not None
    assert second_output is not None
    assert second_output.tracklet_mask_dict == {3: 0}


def test_mask_manager_rejects_propagated_masks_at_wrong_resolution() -> None:
    """A propagator returning masks whose (H, W) differ from the frame raises ValueError at the propagate boundary."""
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=_WrongResolutionMaskPropagator(),
    )

    with pytest.raises(ValueError, match="match the frame resolution"):
        manager.get_updated_masks(
            frame=_make_frame(),
            previous_frame=_make_frame(),
            previous_tracklets=[
                TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
            ],
        )


def test_mask_manager_reset_clears_state() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    output_before_reset = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(
                tracker_id=3,
                xyxy=np.array([5, 6, 25, 30], dtype=np.float32),
            )
        ],
    )

    manager.reset()

    output_after_reset = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(
                tracker_id=9,
                xyxy=np.array([40, 40, 60, 60], dtype=np.float32),
            )
        ],
    )

    assert output_before_reset is not None
    assert output_after_reset is not None
    assert output_after_reset.tracklet_mask_dict == {9: 0}


def test_mask_manager_adds_new_tracklets_after_initialization() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    first_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
        ],
    )

    second_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
        ],
        new_tracklets=[
            TrackletSnapshot(9, np.array([40, 40, 60, 60], dtype=np.float32)),
        ],
    )

    assert first_output is not None
    assert second_output is not None
    assert second_output.masks is not None
    assert second_output.masks.shape == (2, 100, 120)
    assert second_output.tracklet_mask_dict == {3: 0, 9: 1}


def test_mask_manager_removes_tracklets_after_initialization() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
            TrackletSnapshot(9, np.array([40, 40, 60, 60], dtype=np.float32)),
        ],
    )

    output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
            TrackletSnapshot(9, np.array([40, 40, 60, 60], dtype=np.float32)),
        ],
        removed_tracklet_ids=[3],
    )

    assert output is not None
    assert output.masks is not None
    assert output.masks.shape == (1, 100, 120)
    assert output.tracklet_mask_dict == {9: 0}


def test_mask_manager_initializes_clean_tracklets_and_delays_occluded_ones() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
        mask_creation_bbox_overlap_threshold=0.6,
    )

    output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(1, (10, 10, 30, 50)),  # upper / occluded
            _tracklet(2, (10, 20, 30, 60)),  # lower-bottom occluder
        ],
    )

    assert output is not None
    assert output.tracklet_mask_dict == {2: 0}
    assert manager._pending_tracklet_ids == {1}


def test_mask_manager_late_initializes_when_first_valid_tracklets_appear_later() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )

    first_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=None,
        previous_tracklets=[],
    )

    second_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[],
    )

    third_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(7, (10, 20, 30, 40)),
        ],
    )

    assert first_output is None
    assert second_output is None
    assert third_output is not None
    assert third_output.tracklet_mask_dict == {7: 0}


def test_mask_manager_initialization_retries_pending_tracklet_with_latest_box() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
        mask_creation_bbox_overlap_threshold=0.6,
    )

    first_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(1, (10, 10, 30, 50)),  # occluded
            _tracklet(2, (10, 20, 30, 60)),
        ],
    )

    assert manager._pending_tracklet_ids == {1}
    assert first_output is not None
    assert first_output.tracklet_mask_dict == {2: 0}

    second_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(1, (60, 10, 80, 50)),  # now clean
            _tracklet(2, (10, 20, 30, 60)),
        ],
    )

    assert manager._pending_tracklet_ids == set()
    assert second_output is not None
    assert second_output.tracklet_mask_dict == {2: 0, 1: 1}


def test_mask_manager_delays_and_retries_new_tracklet_after_initialization() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
        mask_creation_bbox_overlap_threshold=0.6,
    )

    manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(2, (10, 20, 30, 60)),
        ],
    )

    delayed_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(1, (10, 10, 30, 50)),
            _tracklet(2, (10, 20, 30, 60)),
        ],
        new_tracklets=[
            _tracklet(1, (10, 10, 30, 50)),
        ],
    )

    assert delayed_output is not None
    assert delayed_output.tracklet_mask_dict == {2: 0}
    assert manager._pending_tracklet_ids == {1}

    retried_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(1, (60, 10, 80, 50)),
            _tracklet(2, (10, 20, 30, 60)),
        ],
    )

    assert retried_output is not None
    assert retried_output.tracklet_mask_dict == {2: 0, 1: 1}
    assert manager._pending_tracklet_ids == set()


def test_mask_manager_removes_terminated_tracklet_from_pending_pool() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
        mask_creation_bbox_overlap_threshold=0.6,
    )

    manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(2, (10, 20, 30, 60)),
        ],
    )

    manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(1, (10, 10, 30, 50)),
            _tracklet(2, (10, 20, 30, 60)),
        ],
        new_tracklets=[
            _tracklet(1, (10, 10, 30, 50)),
        ],
    )

    assert manager._pending_tracklet_ids == {1}

    output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            _tracklet(2, (10, 20, 30, 60)),
        ],
        removed_tracklet_ids=[1],
    )

    assert output is not None
    assert output.tracklet_mask_dict == {2: 0}
    assert manager._pending_tracklet_ids == set()


def test_mask_manager_removes_terminated_tracklet_from_pending_pool_before_initialization() -> None:
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
        mask_creation_bbox_overlap_threshold=0.6,
    )

    manager._pending_tracklet_ids = {1}

    output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[],
        removed_tracklet_ids=[1],
    )

    assert output is None
    assert manager._pending_tracklet_ids == set()


def test_mask_manager_resets_initialized_flag_when_propagation_fails_after_init() -> None:
    """Scenario: propagate() returns None after a prior successful init.

    The manager must reset ``_initialized`` to False so that a later call re-attempts mask creation from scratch instead
    of assuming a still-valid propagator state.
    """
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=_FlakyMaskPropagator(succeed_calls=1),
    )

    first_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
        ],
    )

    assert first_output is not None
    assert manager._initialized is True

    second_output = manager.get_updated_masks(
        frame=_make_frame(),
        previous_frame=_make_frame(),
        previous_tracklets=[
            TrackletSnapshot(3, np.array([5, 6, 25, 30], dtype=np.float32)),
        ],
    )

    assert second_output is None
    assert manager._initialized is False


def test_mask_manager_init_raises_value_error_for_out_of_range_threshold() -> None:
    """Scenario: constructing MaskManager with an overlap threshold outside [0, 1] must raise ValueError instead of
    silently accepting it."""
    with pytest.raises(ValueError, match="mask_creation_bbox_overlap_threshold"):
        MaskManager(
            mask_generator=DummyBoxMaskGenerator(),
            mask_propagator=DummyIdentityMaskPropagator(),
            mask_creation_bbox_overlap_threshold=1.5,
        )


def test_mask_manager_pending_tracklet_ids_property_snapshots_the_pool() -> None:
    """Scenario: the public property mirrors the deferral pool and hands back a read-only copy, so a caller cannot
    mutate the manager through it."""
    manager = MaskManager(
        mask_generator=DummyBoxMaskGenerator(),
        mask_propagator=DummyIdentityMaskPropagator(),
    )
    manager._pending_tracklet_ids = {1, 2}

    pending = manager.pending_tracklet_ids

    assert pending == frozenset({1, 2})
    assert isinstance(pending, frozenset)
    assert manager._pending_tracklet_ids == {1, 2}


class _StrictMaskPropagator(DummyIdentityMaskPropagator):
    """Propagator that, like Cutie, rejects a second mask for a tracklet it already follows."""

    def add_masks(self, frame: np.ndarray, mask_output: MaskOutput) -> None:
        assert self._mask_output is not None
        duplicates = set(mask_output.tracklet_mask_dict) & set(self._mask_output.tracklet_mask_dict)
        if duplicates:
            raise ValueError(f"tracklets already have masks: {sorted(duplicates)}")
        super().add_masks(frame, mask_output)


def _fail_once(owner: object, name: str, error: Exception) -> None:
    """Make the next call of a method do its work and then raise, so that the owner is left half updated."""
    original = getattr(owner, name)

    def failing(*args: Any) -> None:
        setattr(owner, name, original)
        original(*args)
        raise error

    setattr(owner, name, failing)


_BOXES = {index: (5.0 + 25 * index, 10.0, 25.0 + 25 * index, 40.0) for index in range(4)}


def _lifecycle_call(visible: list[int], new: list[int], removed: list[int]) -> dict[str, Any]:
    """Arguments of one ``get_updated_masks`` call for side-by-side boxes."""
    return {
        "frame": _make_frame(),
        "previous_frame": _make_frame(),
        "previous_tracklets": [_tracklet(index, _BOXES[index]) for index in visible],
        "new_tracklets": [_tracklet(index, _BOXES[index]) for index in new],
        "removed_tracklet_ids": removed,
    }


@pytest.mark.parametrize(
    ("failing_call", "component", "step"),
    [
        pytest.param(0, "mask_generator", "generate", id="first-generate"),
        pytest.param(0, "mask_propagator", "initialize", id="initialize"),
        pytest.param(0, "mask_propagator", "propagate", id="first-propagate"),
        pytest.param(1, "mask_generator", "generate", id="generate"),
        pytest.param(1, "mask_propagator", "add_masks", id="add"),
        pytest.param(1, "mask_propagator", "remove_masks", id="remove"),
        pytest.param(1, "mask_propagator", "propagate", id="propagate"),
    ],
)
def test_mask_manager_call_can_be_repeated_after_a_failure(failing_call: int, component: str, step: str) -> None:
    """A repeated call gives the visible tracklets one mask each, and a hidden one gets its mask back on return."""
    manager = MaskManager(DummyBoxMaskGenerator(), _StrictMaskPropagator())
    calls = [
        _lifecycle_call(visible=[0, 1, 2], new=[0, 1, 2], removed=[]),
        # Tracklet 1 ended, 3 is new, and 2 is lost for the moment but still alive.
        _lifecycle_call(visible=[0, 3], new=[3], removed=[1]),
        _lifecycle_call(visible=[0, 2, 3], new=[], removed=[]),
    ]

    outputs = []
    for index, call in enumerate(calls):
        if index == failing_call:
            _fail_once(getattr(manager, component), step, RuntimeError("step failed"))
            with pytest.raises(RuntimeError, match="step failed"):
                manager.get_updated_masks(**call)
        outputs.append(manager.get_updated_masks(**call))

    assert all(output is not None and output.masks is not None for output in outputs)
    assert set(outputs[0].tracklet_mask_dict) == {0, 1, 2}  # type: ignore[union-attr]
    assert {0, 3} <= set(outputs[1].tracklet_mask_dict) <= {0, 2, 3}  # type: ignore[union-attr]
    assert set(outputs[2].tracklet_mask_dict) == {0, 2, 3}  # type: ignore[union-attr]
    assert len(outputs[2].masks) == 3  # type: ignore[arg-type, union-attr]
    assert manager.pending_tracklet_ids == frozenset()


def test_mask_manager_keeps_propagated_masks_when_generation_fails() -> None:
    """An error in the mask generator does not reach the propagator, so existing masks are not made again."""
    propagator = _StrictMaskPropagator()
    manager = MaskManager(DummyBoxMaskGenerator(), propagator)
    manager.get_updated_masks(**_lifecycle_call(visible=[0], new=[0], removed=[]))
    before = propagator._mask_output

    _fail_once(manager.mask_generator, "generate", RuntimeError("step failed"))
    with pytest.raises(RuntimeError, match="step failed"):
        manager.get_updated_masks(**_lifecycle_call(visible=[0, 1], new=[1], removed=[]))

    assert propagator._mask_output is before


@pytest.mark.parametrize("step", ["add_masks", "propagate"])
@pytest.mark.parametrize(
    "error",
    [
        pytest.param(RuntimeError("CUDA out of memory"), id="out-of-memory"),
        pytest.param(ValueError("step failed"), id="other-error"),
    ],
)
def test_mcbyte_tracks_on_after_mask_manager_failure(step: str, error: Exception) -> None:
    """McByte keeps both IDs and masks when the mask step that adds the second object fails.

    ``update()`` handles running out of memory itself; after any other error the caller repeats the call.
    """
    manager = MaskManager(DummyBoxMaskGenerator(), _StrictMaskPropagator())
    tracker = McByteTracker(enable_cmc=False, mask_manager=manager, minimum_mask_creation_frames=1)

    for step_index in range(6):
        boxes = [_BOXES[0]] if step_index == 0 else [_BOXES[0], _BOXES[2]]
        detections = sv.Detections(xyxy=np.array(boxes), confidence=np.full(len(boxes), 0.9))
        # The second object gets its ID in step 2, so step 3 adds its mask.
        if step_index == 3:
            _fail_once(manager.mask_propagator, step, error)
            if isinstance(error, ValueError):
                with pytest.raises(ValueError, match="step failed"):
                    tracker.update(detections, frame=_make_frame())
        result = tracker.update(detections, frame=_make_frame())

    np.testing.assert_array_equal(result.tracker_id, [0, 1])
    assert tracker._last_mask_output is not None
    assert set(tracker._last_mask_output.tracklet_mask_dict) == {0, 1}
