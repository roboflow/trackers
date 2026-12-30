# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

import subprocess
import sys
import warnings
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import pytest
import supervision as sv
import supervision.annotators.utils as sv_utils

from trackers import HomographyTransformation, IdentityTransformation, MotionAwareTraceAnnotator


def _detection_at(x: int, y: int) -> sv.Detections:
    """Create one tracked box centered at a fixed point."""
    return sv.Detections(
        xyxy=np.array([[x - 2, y - 2, x + 2, y + 2]], dtype=np.float32),
        tracker_id=np.array([7]),
    )


@pytest.mark.parametrize("shift", [0, 100, -100])
@pytest.mark.parametrize("thickness", [1, 2])
def test_trace_preserves_projected_segments(shift: int, thickness: int) -> None:
    """Clip the original path, including a sample moved out of frame by the camera."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=thickness)
    trace.annotate(scene.copy(), _detection_at(10, 10))
    transform = HomographyTransformation(np.array([[1, 0, 0], [0, 1, -shift], [0, 0, 1]], dtype=float))
    trace.annotate(scene.copy(), _detection_at(30, 10), coord_transform=transform)
    actual = trace.annotate(scene.copy(), _detection_at(50, 10))

    path = np.array([[10, 10], [30, 10 + shift], [50, 10]], dtype=np.int32)
    expected = cv2.polylines(scene.copy(), [path], False, (255, 255, 255), thickness)
    np.testing.assert_array_equal(actual, expected)


def test_trace_draws_crossing_segment_with_both_endpoints_outside() -> None:
    """Retain an earlier segment that crosses the frame between two offscreen points."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=1)
    for x_shift in (40, -70):
        transform = HomographyTransformation(np.array([[1, 0, x_shift], [0, 1, 0], [0, 0, 1]], dtype=float))
        trace.annotate(scene.copy(), _detection_at(30, 30), coord_transform=transform)
    actual = trace.annotate(scene.copy(), _detection_at(50, 50))

    path = np.array([[-10, 30], [100, 30], [50, 50]], dtype=np.int32)
    expected = cv2.polylines(scene.copy(), [path], False, (255, 255, 255), 1)
    np.testing.assert_array_equal(actual, expected)


class _GapProjection(IdentityTransformation):
    """Return an invalid projection for one interior point of the trace."""

    def __init__(self, invalid_x: float, dtype: type[np.float16] | type[np.float64]) -> None:
        self.invalid_x = invalid_x
        self.dtype = dtype

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Project the sample at x=32 outside OpenCV's coordinate domain."""
        projected = points.astype(self.dtype)
        projected[projected[:, 0] == 32, 0] = self.invalid_x
        return projected


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    ("invalid_x", "dtype"),
    [(np.nan, np.float64), (np.inf, np.float64), (float(2**31), np.float64), (-np.inf, np.float16)],
)
def test_trace_does_not_bridge_an_invalid_projection(
    invalid_x: float, dtype: type[np.float16] | type[np.float64]
) -> None:
    """Draw each valid run independently when a point cannot be drawn."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=1)
    for x in (8, 16, 32, 48):
        trace.annotate(scene.copy(), _detection_at(x, 10))
    actual = trace.annotate(scene.copy(), _detection_at(56, 10), coord_transform=_GapProjection(invalid_x, dtype))

    paths = [
        np.array([[8, 10], [16, 10]], dtype=np.int32),
        np.array([[48, 10], [56, 10]], dtype=np.int32),
    ]
    expected = cv2.polylines(scene.copy(), paths, False, (255, 255, 255), 1)
    np.testing.assert_array_equal(actual, expected)


def test_trace_draws_far_crossing_with_bounded_endpoints() -> None:
    """Draw the part of a long thick stroke that crosses the frame."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=3)
    for y_shift in (1_000_000, -1_000_000):
        transform = HomographyTransformation(np.array([[1, 0, 0], [0, 1, y_shift], [0, 0, 1]], dtype=float))
        trace.annotate(scene.copy(), _detection_at(20, 30), coord_transform=transform)
    actual = trace.annotate(scene.copy(), _detection_at(20, 30))

    expected = cv2.line(scene.copy(), (20, 0), (20, 63), (255, 255, 255), 3)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(0, 64, 3), (64, 0, 3)])
def test_trace_keeps_history_when_scene_is_empty(shape: tuple[int, int, int]) -> None:
    """Return empty canvases unchanged and retain the samples for a later render."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    empty = np.zeros(shape, dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=1)
    trace.annotate(scene.copy(), _detection_at(10, 10))
    assert trace.annotate(empty, _detection_at(30, 30)) is empty
    actual = trace.annotate(scene.copy(), _detection_at(50, 10))

    path = np.array([[10, 10], [30, 30], [50, 10]], dtype=np.int32)
    expected = cv2.polylines(scene.copy(), [path], False, (255, 255, 255), 1)
    np.testing.assert_array_equal(actual, expected)


class _FixedProjection(IdentityTransformation):
    """Project trajectory samples to explicitly supplied coordinates."""

    def __init__(self, endpoints: np.ndarray) -> None:
        self.endpoints = endpoints

    def abs_to_rel(self, points: np.ndarray) -> np.ndarray:
        """Return the frame coordinates, retaining their integer dtype."""
        assert len(points) == len(self.endpoints)
        return self.endpoints


@pytest.mark.parametrize(
    ("projected", "visible"),
    [
        ([(20, 20), (2**31 - 1, 20)], [(20, 20), (66, 20)]),
        ([(32, -(2**31)), (32, 32)], [(32, -3), (32, 32)]),
        ([(-(2**31), -1), (2**31 - 1, -1)], [(-3, -1), (66, -1)]),
    ],
)
def test_trace_clips_int32_endpoints(
    projected: list[tuple[int, int]],
    visible: list[tuple[int, int]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the visible parts and stroke halo without overflow at int32 limits."""
    polylines = cv2.polylines

    def draw_bounded(scene: np.ndarray, paths: list[np.ndarray], **kwargs: Any) -> np.ndarray:
        """Check the draw boundary before using the actual OpenCV rasterizer."""
        for path in paths:
            assert ((path >= -3) & (path <= 66)).all()
        return polylines(scene, paths, **kwargs)

    monkeypatch.setattr(cv2, "polylines", draw_bounded)
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=3)
    trace.annotate(scene.copy(), _detection_at(20, 20))
    actual = trace.annotate(
        scene.copy(),
        _detection_at(32, 32),
        coord_transform=_FixedProjection(np.array(projected, dtype=np.int32)),
    )

    expected = polylines(scene.copy(), [np.array(visible, dtype=np.int32)], False, (255, 255, 255), 3)
    np.testing.assert_array_equal(actual, expected)


def test_far_sample_does_not_change_a_nearby_segment() -> None:
    """Keep native pixel rounding for an ordinary segment next to a far segment."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=3)
    trace.annotate(scene.copy(), _detection_at(10, 10))
    trace.annotate(scene.copy(), _detection_at(20, 20))
    projected = np.array([[10, 10], [45, 82], [1_000_000, 1_000_000]], dtype=np.int32)
    actual = trace.annotate(scene.copy(), _detection_at(30, 30), coord_transform=_FixedProjection(projected))

    expected = cv2.polylines(scene.copy(), [projected[:2]], False, (255, 255, 255), 3)
    np.testing.assert_array_equal(actual, expected)


def _other_track() -> sv.Detections:
    """Create a tracked box with another ID than ``_detection_at``, so that track 7 goes unseen."""
    return sv.Detections(xyxy=np.array([[2, 58, 6, 62]], dtype=np.float32), tracker_id=np.array([8]))


def _no_tracks() -> sv.Detections:
    """Create a tracker result without any rows."""
    return sv.Detections(xyxy=np.empty((0, 4), dtype=np.float32), tracker_id=np.array([], dtype=int))


@pytest.mark.parametrize(
    ("kwargs", "unseen_frames", "keeps_trail"),
    [
        pytest.param({"maximum_unseen_frames": 3}, 3, True, id="at-limit"),
        pytest.param({"maximum_unseen_frames": 3}, 4, False, id="past-limit"),
        pytest.param({"maximum_unseen_frames": 0}, 1, False, id="zero"),
        pytest.param({"maximum_unseen_frames": None}, 400, True, id="never-forget"),
        # Subtracted from the frame count, these types wrap below zero or overflow above 127.
        pytest.param({"maximum_unseen_frames": np.uint32(3)}, 3, True, id="unsigned"),
        pytest.param({"maximum_unseen_frames": np.int8(3)}, 130, False, id="narrow"),
        # The longest tuned lost-track buffer is 90 frames at 30 FPS, so 180 frames at 60 FPS.
        pytest.param({}, 180, True, id="default-outlives-lost-track-buffer"),
    ],
)
@pytest.mark.parametrize("hidden_view", [_other_track, _no_tracks])
def test_trace_of_unseen_track(
    kwargs: dict[str, Any], unseen_frames: int, keeps_trail: bool, hidden_view: Callable[[], sv.Detections]
) -> None:
    """A returning track joins its old trail up to the limit and starts a new one after it."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=1, **kwargs)
    trace.annotate(scene.copy(), _detection_at(10, 10))
    for _ in range(unseen_frames):
        trace.annotate(scene.copy(), hidden_view())
    actual = trace.annotate(scene.copy(), _detection_at(50, 10))

    path = np.array([[10, 10], [50, 10]], dtype=np.int32)
    expected = cv2.polylines(scene.copy(), [path], False, (255, 255, 255), 1) if keeps_trail else scene
    np.testing.assert_array_equal(actual, expected)


def test_trace_forgets_finished_tracks() -> None:
    """A long stream of short tracks keeps only the trails of recent ones."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator()
    for tracker_id in range(1000):
        detections = _detection_at(10, 10)
        detections.tracker_id = np.array([tracker_id])
        trace.annotate(scene, detections)

    assert min(trace._trajectories) == 699
    assert len(trace._trajectories) == 301
    assert trace._last_seen.keys() == trace._trajectories.keys()


@pytest.mark.parametrize(
    "clear",
    [
        pytest.param(lambda trace: trace.reset(), id="reset"),
        pytest.param(lambda trace: trace.clear_tracker(7), id="clear-tracker"),
    ],
)
def test_trace_restarts_after_clearing(clear: Callable[[MotionAwareTraceAnnotator], None]) -> None:
    """A cleared track starts a new trail at once, long before the limit for unseen tracks would drop the old one."""
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace = MotionAwareTraceAnnotator(color=sv.Color.WHITE, thickness=1)
    trace.annotate(scene.copy(), _detection_at(10, 10))
    clear(trace)
    assert trace._last_seen == {}
    trace.annotate(scene.copy(), _detection_at(30, 10))
    actual = trace.annotate(scene.copy(), _detection_at(50, 10))

    path = np.array([[30, 10], [50, 10]], dtype=np.int32)
    expected = cv2.polylines(scene.copy(), [path], False, (255, 255, 255), 1)
    np.testing.assert_array_equal(actual, expected)


def test_trace_rejects_negative_unseen_limit() -> None:
    """A negative limit would drop the trail of a visible track, so it is an error."""
    with pytest.raises(ValueError, match="maximum_unseen_frames"):
        MotionAwareTraceAnnotator(maximum_unseen_frames=-1)


_PALETTE = sv.ColorPalette.from_hex(["#ff0000", "#00ff00", "#0000ff"])


def _drawn_colors(color: sv.Color | sv.ColorPalette, **lookups: Any) -> list[tuple[int, ...]]:
    """Draw three horizontal trails and return the BGR color of each one."""
    tracks = sv.Detections(
        xyxy=np.array([[8, y - 2, 12, y + 2] for y in (10, 30, 50)], dtype=np.float32),
        class_id=np.array([1, 5, 0]),
        tracker_id=np.array([8, 3, 100]),
    )
    trace = MotionAwareTraceAnnotator(color=color, color_lookup=lookups.pop("color_lookup", None))
    trace.annotate(np.zeros((64, 64, 3), dtype=np.uint8), tracks, **lookups)
    tracks.xyxy = tracks.xyxy + np.array([40, 0, 40, 0], dtype=np.float32)
    scene = trace.annotate(np.zeros((64, 64, 3), dtype=np.uint8), tracks, **lookups)
    return [tuple(int(channel) for channel in scene[y, 30]) for y in (10, 30, 50)]


@pytest.mark.parametrize(
    ("lookups", "indices"),
    [
        pytest.param({}, [2, 0, 1], id="default-track"),
        pytest.param({"color_lookup": sv.ColorLookup.TRACK}, [2, 0, 1], id="track"),
        pytest.param({"color_lookup": sv.ColorLookup.INDEX}, [0, 1, 2], id="index"),
        pytest.param({"color_lookup": sv.ColorLookup.CLASS}, [1, 2, 0], id="class"),
        pytest.param({"custom_color_lookup": np.array([2, 2, 4])}, [2, 2, 1], id="custom-array"),
        pytest.param({"custom_color_lookup": sv.ColorLookup.INDEX}, [0, 1, 2], id="custom-strategy"),
    ],
)
def test_trace_colors(lookups: dict[str, Any], indices: list[int]) -> None:
    """Every lookup picks its palette color, and a single color ignores the lookup."""
    assert _drawn_colors(_PALETTE, **lookups) == [_PALETTE.colors[index].as_bgr() for index in indices]
    assert _drawn_colors(sv.Color.YELLOW, **lookups) == [sv.Color.YELLOW.as_bgr()] * 3


@pytest.mark.skipif(not hasattr(sv_utils, "resolve_color"), reason="removed from supervision")
@pytest.mark.parametrize("lookup", [sv.ColorLookup.INDEX, sv.ColorLookup.CLASS, sv.ColorLookup.TRACK])
@pytest.mark.parametrize("color", [sv.ColorPalette.DEFAULT, sv.Color.YELLOW], ids=["palette", "single"])
def test_trace_colors_match_supervision(lookup: sv.ColorLookup, color: sv.Color | sv.ColorPalette) -> None:
    """The colors are those of the deprecated supervision helper that the annotator used before."""
    tracks = sv.Detections(
        xyxy=np.zeros((3, 4), dtype=np.float32), class_id=np.array([1, 5, 0]), tracker_id=np.array([8, 3, 100])
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expected = [sv_utils.resolve_color(color, tracks, index, lookup).as_bgr() for index in range(3)]

    assert _drawn_colors(color, color_lookup=lookup) == expected


@pytest.mark.parametrize(
    ("lookup", "message"),
    [
        pytest.param(sv.ColorLookup.CLASS, "class_id", id="class-without-ids"),
        pytest.param(np.array([0, 1]), "length", id="custom-array-too-long"),
        pytest.param("track", "Unsupported color lookup", id="unknown"),
    ],
)
def test_trace_rejects_unusable_color_lookup(lookup: Any, message: str) -> None:
    """A lookup that cannot give a color is an error, as it was with the supervision helper."""
    trace = MotionAwareTraceAnnotator()
    scene = np.zeros((64, 64, 3), dtype=np.uint8)
    trace.annotate(scene, _detection_at(10, 10))
    with pytest.raises(ValueError, match=message):
        trace.annotate(scene, _detection_at(30, 10), custom_color_lookup=lookup)


def test_import_does_not_need_the_deprecated_color_helper() -> None:
    """``import trackers`` works with a supervision release that no longer has ``resolve_color``."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import supervision.annotators.utils as utils; vars(utils).pop('resolve_color', None); import trackers",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
