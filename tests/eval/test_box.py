# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from trackers.eval.box import EPS, BoxFormat, box_ioa, box_iou
from trackers.utils.iou import _exact_coordinates


class TestBoxIoU:
    """Pairwise intersection-over-union computation."""

    @pytest.mark.parametrize(
        ("boxes1", "boxes2", "box_format", "expected_iou"),
        [
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[0, 0, 10, 10]]),
                "xyxy",
                np.array([[1.0]]),
            ),  # identical boxes, perfect overlap
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[20, 20, 30, 30]]),
                "xyxy",
                np.array([[0.0]]),
            ),  # disjoint boxes, no overlap
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[5, 0, 15, 10]]),
                "xyxy",
                np.array([[1 / 3]]),
            ),  # partial overlap, intersection=50, union=150
            (
                np.array([[0, 0, 20, 20]]),
                np.array([[5, 5, 15, 15]]),
                "xyxy",
                np.array([[0.25]]),
            ),  # contained box, intersection=100, union=400
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[10, 0, 20, 10]]),
                "xyxy",
                np.array([[0.0]]),
            ),  # boxes touching at edge
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[10, 10, 20, 20]]),
                "xyxy",
                np.array([[0.0]]),
            ),  # boxes touching at corner
            (
                np.array([[0, 0, 10, 10], [20, 20, 30, 30]]),
                np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]]),
                "xyxy",
                np.array([[1.0, 1 / 3, 0.0], [0.0, 0.0, 0.0]]),
            ),  # multiple boxes batch
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[5, 0, 10, 10]]),
                "xywh",
                np.array([[1 / 3]]),
            ),  # xywh format
            (
                np.empty((0, 4)),
                np.array([[0, 0, 10, 10]]),
                "xyxy",
                np.empty((0, 1)),
            ),  # empty boxes1
            (
                np.array([[0, 0, 10, 10]]),
                np.empty((0, 4)),
                "xyxy",
                np.empty((1, 0)),
            ),  # empty boxes2
            (
                np.empty((0, 4)),
                np.empty((0, 4)),
                "xyxy",
                np.empty((0, 0)),
            ),  # both empty
            (
                np.array([[5, 5, 5, 5]]),
                np.array([[0, 0, 10, 10]]),
                "xyxy",
                np.array([[0.0]]),
            ),  # zero-area box
            (
                np.array([[1e6, 1e6, 1e6 + 10, 1e6 + 10]]),
                np.array([[1e6, 1e6, 1e6 + 10, 1e6 + 10]]),
                "xyxy",
                np.array([[1.0]]),
            ),  # large coordinates
        ],
    )
    def test_values(
        self,
        boxes1: np.ndarray[Any, np.dtype[Any]],
        boxes2: np.ndarray[Any, np.dtype[Any]],
        box_format: BoxFormat,
        expected_iou: np.ndarray[Any, np.dtype[Any]],
    ) -> None:
        """box_iou returns the expected pairwise IoU matrix for assorted box layouts."""
        result = box_iou(boxes1, boxes2, box_format=box_format)
        assert result.shape == expected_iou.shape
        assert np.allclose(result, expected_iou, rtol=1e-6, atol=1e-12)

    def test_invalid_format(self) -> None:
        """box_iou raises ValueError when box_format is not 'xyxy' or 'xywh'."""
        boxes = np.array([[0, 0, 10, 10]])
        with pytest.raises(ValueError, match="box_format must be"):
            box_iou(boxes, boxes, box_format="invalid")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("boxes1", "boxes2", "expected_iou"),
        [
            (
                np.array([[0.5, 0.5, 10.5, 10.5]]),
                np.array([[0.5, 0.5, 10.5, 10.5]]),
                np.array([[1.0]]),
            ),  # floating point coords, identical boxes
            (
                np.array([[0.0, 0.0, 1.0, 1.0]]),
                np.array([[0.5, 0.0, 1.5, 1.0]]),
                np.array([[1 / 3]]),
            ),  # unit boxes with 50% horizontal overlap
            (
                np.array([[0.0, 0.0, 0.1, 0.1]]),
                np.array([[0.0, 0.0, 0.1, 0.1]]),
                np.array([[1.0]]),
            ),  # very small boxes (area=0.01)
            (
                np.array([[0.0, 0.0, 1e-6, 1e-6]]),
                np.array([[0.0, 0.0, 1e-6, 1e-6]]),
                np.array([[1.0]]),
            ),  # near-epsilon sized boxes
            (
                np.array([[0.0, 0.0, 100.0, 100.0]]),
                np.array([[99.9, 99.9, 100.0, 100.0]]),
                np.array([[0.01 / (10000 + 0.01 - 0.01)]]),
            ),  # tiny overlap (0.1 x 0.1 = 0.01)
            (
                np.array([[0.123456789, 0.987654321, 10.111111111, 10.222222222]]),
                np.array([[0.123456789, 0.987654321, 10.111111111, 10.222222222]]),
                np.array([[1.0]]),
            ),  # many decimal places, identical
            (
                np.array([[1e-10, 1e-10, 1.0 + 1e-10, 1.0 + 1e-10]]),
                np.array([[0.0, 0.0, 1.0, 1.0]]),
                np.array([[1.0]]),
            ),  # near-identical with tiny offset
        ],
    )
    def test_floating_point(
        self,
        boxes1: np.ndarray[Any, np.dtype[Any]],
        boxes2: np.ndarray[Any, np.dtype[Any]],
        expected_iou: np.ndarray[Any, np.dtype[Any]],
    ) -> None:
        """box_iou is numerically stable across sub-pixel and large-coordinate boxes."""
        result = box_iou(boxes1, boxes2, box_format="xyxy")
        assert result.shape == expected_iou.shape
        assert np.allclose(result, expected_iou, rtol=1e-5, atol=1e-10)

    @pytest.mark.parametrize(
        ("num_boxes1", "num_boxes2"),
        [
            (5, 5),
            (5, 10),
            (10, 5),
            (50, 50),
        ],
    )
    def test_valid_range(self, num_boxes1: int, num_boxes2: int) -> None:
        """box_iou results stay within [0, 1] (modulo EPS) for random boxes."""
        rng = np.random.default_rng(42)
        boxes1 = rng.random((num_boxes1, 4)) * 100
        boxes2 = rng.random((num_boxes2, 4)) * 100

        # Ensure valid xyxy format (x1 > x0, y1 > y0)
        boxes1[:, 2:] = boxes1[:, :2] + np.abs(boxes1[:, 2:])
        boxes2[:, 2:] = boxes2[:, :2] + np.abs(boxes2[:, 2:])

        ious = box_iou(boxes1, boxes2, box_format="xyxy")

        assert ious.shape == (num_boxes1, num_boxes2)
        assert (ious >= 0 - EPS).all()
        assert (ious <= 1 + EPS).all()


class TestBoxIoA:
    """Intersection-over-area computation."""

    @pytest.mark.parametrize(
        ("boxes1", "boxes2", "box_format", "expected_ioa"),
        [
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[0, 0, 10, 10]]),
                "xyxy",
                np.array([[1.0]]),
            ),  # identical boxes
            (
                np.array([[5, 5, 15, 15]]),
                np.array([[0, 0, 20, 20]]),
                "xyxy",
                np.array([[1.0]]),
            ),  # detection fully inside ignore region
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[5, 0, 15, 10]]),
                "xyxy",
                np.array([[0.5]]),
            ),  # partial overlap, intersection=50, area1=100
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[20, 20, 30, 30]]),
                "xyxy",
                np.array([[0.0]]),
            ),  # no overlap
            (
                np.array([[5, 5, 5, 5]]),
                np.array([[0, 0, 10, 10]]),
                "xyxy",
                np.array([[0.0]]),
            ),  # zero-area box
            (
                np.array([[0, 0, 10, 10]]),
                np.array([[5, 0, 10, 10]]),
                "xywh",
                np.array([[0.5]]),
            ),  # xywh format
            (
                np.array([[0, 0, 10, 10], [0, 0, 20, 20]]),
                np.array([[5, 5, 15, 15], [0, 0, 10, 10]]),
                "xyxy",
                np.array([[0.25, 1.0], [0.25, 0.25]]),
            ),  # square N=2, M=2 batch: row-wise division by each boxes1 area
            (
                np.array([[0, 0, 10, 10], [10, 10, 30, 30]]),
                np.array([[0, 0, 5, 5], [5, 5, 15, 15], [100, 100, 110, 110]]),
                "xyxy",
                np.array([[0.25, 0.25, 0.0], [0.0, 0.0625, 0.0]]),
            ),  # asymmetric N=2, M=3 batch (N != M)
        ],
    )
    def test_values(
        self,
        boxes1: np.ndarray[Any, np.dtype[Any]],
        boxes2: np.ndarray[Any, np.dtype[Any]],
        box_format: BoxFormat,
        expected_ioa: np.ndarray[Any, np.dtype[Any]],
    ) -> None:
        """box_ioa returns the expected intersection-over-area matrix."""
        result = box_ioa(boxes1, boxes2, box_format=box_format)
        assert result.shape == expected_ioa.shape
        assert np.allclose(result, expected_ioa, rtol=1e-6, atol=1e-12)

    def test_invalid_format(self) -> None:
        """box_ioa raises ValueError when box_format is not 'xyxy' or 'xywh'."""
        boxes = np.array([[0, 0, 10, 10]])
        with pytest.raises(ValueError, match="box_format must be"):
            box_ioa(boxes, boxes, box_format="invalid")  # type: ignore[arg-type]


def test_epsilon_matches_trackeval() -> None:
    """EPS constant equals numpy float epsilon, matching the TrackEval reference."""
    assert EPS == np.finfo("float").eps


def _naive_pairwise_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Reference IoU for a single box pair, computed without any broadcasting."""
    inter_x0 = max(box1[0], box2[0])
    inter_y0 = max(box1[1], box2[1])
    inter_x1 = min(box1[2], box2[2])
    inter_y1 = min(box1[3], box2[3])
    intersection = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - intersection
    if union <= EPS:
        return 0.0
    return intersection / union


def _naive_pairwise_ioa(box1: np.ndarray, box2: np.ndarray) -> float:
    """Reference IoA for a single box pair, computed without any broadcasting."""
    inter_x0 = max(box1[0], box2[0])
    inter_y0 = max(box1[1], box2[1])
    inter_x1 = min(box1[2], box2[2])
    inter_y1 = min(box1[3], box2[3])
    intersection = max(0.0, inter_x1 - inter_x0) * max(0.0, inter_y1 - inter_y0)
    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    if area1 <= EPS:
        return 0.0
    return intersection / area1


def _naive_matrix(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    pairwise_fn: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    """Build an (N, M) matrix by applying a single-pair reference fn to every pair."""
    return np.array([[pairwise_fn(b1, b2) for b2 in boxes2] for b1 in boxes1])


def _random_valid_boxes(rng: np.random.Generator, count: int) -> np.ndarray:
    """Generate `count` random, valid xyxy boxes (x1 > x0, y1 > y0).

    Mirrors the box-generation approach used in `TestBoxIoU.test_valid_range`.
    """
    boxes = rng.random((count, 4)) * 100
    boxes[:, 2:] = boxes[:, :2] + np.abs(boxes[:, 2:])
    return boxes


def test_box_iou_matches_naive_reference_implementation() -> None:
    """box_iou agrees with an independent, double-loop reference IoU implementation.

    Every existing box_iou assertion compares against a hand-computed constant, so a broadcast-axis regression that
    happens to still satisfy those specific constants would go undetected. This test instead checks agreement, over
    randomized boxes, with a reference implementation computed without any array broadcasting.
    """
    rng = np.random.default_rng(1234)
    boxes1 = _random_valid_boxes(rng, 6)
    boxes2 = _random_valid_boxes(rng, 9)

    result = box_iou(boxes1, boxes2, box_format="xyxy")

    expected = _naive_matrix(boxes1, boxes2, _naive_pairwise_iou)
    assert np.allclose(result, expected, rtol=1e-6, atol=1e-9)


def test_box_ioa_matches_naive_reference_implementation() -> None:
    """box_ioa agrees with an independent, double-loop reference IoA implementation.

    Mirrors `test_box_iou_matches_naive_reference_implementation` for box_ioa, whose
    row-wise division by area1 is a distinct code path with its own susceptibility to
    broadcast-axis regressions that hand-computed constants alone would not catch.
    """
    rng = np.random.default_rng(5678)
    boxes1 = _random_valid_boxes(rng, 6)
    boxes2 = _random_valid_boxes(rng, 9)

    result = box_ioa(boxes1, boxes2, box_format="xyxy")

    expected = _naive_matrix(boxes1, boxes2, _naive_pairwise_ioa)
    assert np.allclose(result, expected, rtol=1e-6, atol=1e-9)


def test_box_iou_raises_on_ragged_columns() -> None:
    """box_iou rejects box arrays whose column counts disagree.

    Broadcasting all four coordinate planes rejected a column mismatch implicitly. Reading only columns 0-3 hides it, so
    pairing plain xyxy boxes with boxes that carry an extra score column would return a matrix instead of raising.
    """
    boxes1 = np.array([[0, 0, 10, 10], [5, 5, 15, 15], [1, 1, 2, 2]])
    boxes2 = np.array([[0, 0, 10, 10, 0.9], [5, 5, 15, 15, 0.8]])

    with pytest.raises(ValueError, match="matching trailing dimensions"):
        box_iou(boxes1, boxes2)


@pytest.mark.parametrize(
    ("reverse", "overlap", "expected"),
    [
        pytest.param(False, box_iou, 22 / 44, id="float16-first-iou"),
        pytest.param(False, box_ioa, 22 / 33, id="float16-first-ioa"),
        pytest.param(True, box_iou, 22 / 44, id="float64-first-iou"),
        pytest.param(True, box_ioa, 22 / 33, id="float64-first-ioa"),
    ],
)
def test_xywh_widens_before_adding_extents(overlap: Callable, expected: float, reverse: bool) -> None:
    """Preserve overlap when a float16 input cannot represent its right edge."""
    # The four inputs are exact in float16, but the right edge 3033 is not.
    narrow = np.array([[3000, 100, 33, 80]], dtype=np.float16)
    other = np.array([[3011, 100, 33, 80]], dtype=np.float64)
    narrow.setflags(write=False)
    other.setflags(write=False)
    first, second = (other, narrow) if reverse else (narrow, other)

    result = overlap(first, second, box_format="xywh")

    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, [[expected]])


@pytest.mark.parametrize(
    ("overlap", "inner_first"),
    [pytest.param(box_iou, 0.5, id="iou"), pytest.param(box_ioa, 1.0, id="ioa")],
)
def test_xywh_integer_extents_do_not_wrap(overlap: Callable, inner_first: float) -> None:
    """Preserve overlap when a bottom edge exceeds the uint8 range."""
    # Both bottom edges exceed 255, while every xywh component fits in uint8.
    outer = np.array([[10, 200, 80, 80]], dtype=np.uint8)
    inner = np.array([[10, 240, 80, 40]], dtype=np.uint8)
    np.testing.assert_array_equal(overlap(outer, inner, box_format="xywh"), [[0.5]])
    np.testing.assert_array_equal(overlap(inner, outer, box_format="xywh"), [[inner_first]])


@pytest.mark.parametrize("overlap", [pytest.param(box_iou, id="iou"), pytest.param(box_ioa, id="ioa")])
@pytest.mark.parametrize(
    ("dtype", "origin", "size"),
    [
        # Casting the origin to float64 first would round it down and collapse this box.
        pytest.param(np.int64, 2**53 + 1, 1, id="int64-origin-rounds"),
        pytest.param(np.int64, 2**63 - 4096, 8192, id="int64-endpoint-wraps"),
        pytest.param(np.uint64, 2**64 - 4096, 8192, id="uint64-endpoint-wraps"),
    ],
)
def test_xywh_preserves_wide_integer_endpoint_addition(
    overlap: Callable, dtype: type[np.integer], origin: int, size: int
) -> None:
    """Compute 64-bit integer endpoints exactly, also when they exceed the dtype."""
    boxes = np.array([[origin, origin, size, size]], dtype=dtype)
    np.testing.assert_array_equal(overlap(boxes, boxes, box_format="xywh"), [[1.0]])


@pytest.mark.parametrize(
    ("outer", "inner", "box_format"),
    [
        pytest.param([2**63 - 2, 0, 2, 2], [2**63 - 2, 0, 1, 1], "xywh", id="xywh-past-int64"),
        pytest.param([2**53, 0, 2**53 + 2, 2], [2**53, 0, 2**53 + 1, 1], "xyxy", id="xyxy-above-float64"),
    ],
)
def test_unequal_wide_integer_boxes_keep_their_extents(
    outer: list[int], inner: list[int], box_format: BoxFormat
) -> None:
    """Differences of 64-bit integer corners are exact, also next to a distant box."""
    outers = np.array([outer], dtype=np.int64)
    inners = np.array([inner, [0, 0, 1, 1]], dtype=np.int64)
    np.testing.assert_array_equal(box_iou(inners, outers, box_format=box_format), [[0.25], [0.0]])
    np.testing.assert_array_equal(box_ioa(outers, inners, box_format=box_format), [[0.25, 0.0]])


def _rational_corners(boxes: np.ndarray, box_format: BoxFormat) -> np.ndarray:
    """Convert boxes to xyxy corners that hold the given values exactly."""
    corners = np.array([[Fraction(value) for value in box] for box in boxes.tolist()], dtype=object)
    if box_format == "xywh":
        corners[:, 2:] += corners[:, :2]
    return corners


@pytest.mark.parametrize("integers_first", [True, False])
@pytest.mark.parametrize(
    ("box_format", "third_column"),
    [pytest.param("xyxy", 2**53, id="xyxy-right-edge"), pytest.param("xywh", 0, id="xywh-width")],
)
@pytest.mark.parametrize(
    ("overlap", "reference"),
    [pytest.param(box_iou, _naive_pairwise_iou, id="iou"), pytest.param(box_ioa, _naive_pairwise_ioa, id="ioa")],
)
def test_wide_integer_and_float_boxes_match_rational_arithmetic(
    overlap: Callable, reference: Callable, box_format: BoxFormat, third_column: int, integers_first: bool
) -> None:
    """Integers that float64 rounds keep their value beside float64 boxes, whose fractions count as given."""
    integers = np.array(
        [[2**53 + x, 0, third_column + size, 3] for x in (-1, 1, 2) for size in (3, 4, 7)], dtype=np.int64
    )
    floats = np.array(
        [[2**53 + x, 0.1, third_column + size, 1.7] for x in (-2, 0, 2) for size in (3, 4, 6)]
        + [[2**53 + x, 0, third_column + size, 2] for x in (-2, 0, 2) for size in (3, 4, 6)]
        + [[0.1, 0.1, 2**53, 1.7]],
        dtype=np.float64,
    )
    boxes1, boxes2 = (integers, floats) if integers_first else (floats, integers)

    result = overlap(boxes1, boxes2, box_format=box_format)

    corners1, corners2 = _rational_corners(boxes1, box_format), _rational_corners(boxes2, box_format)
    assert result.dtype == np.float64
    np.testing.assert_array_equal(result, _naive_matrix(corners1, corners2, reference).astype(np.float64))


@pytest.mark.parametrize("dtype", [pytest.param(np.float64, id="float64"), pytest.param(object, id="object")])
@pytest.mark.parametrize(
    ("value", "expected_type"),
    [
        pytest.param(2.0**53 + 2, int, id="integral"),
        pytest.param(float(np.finfo(np.float64).max), int, id="largest"),
        pytest.param(-0.1, Fraction, id="fractional"),
    ],
)
def test_only_fractional_floats_become_fractions(value: float, expected_type: type, dtype: type[object]) -> None:
    """Integral floats become integers of the same value, because pairwise fraction arithmetic is far slower."""
    exact = _exact_coordinates(np.array([[value]], dtype=dtype))[0, 0]

    assert type(exact) is expected_type
    assert exact == value


@pytest.mark.parametrize("function", [box_iou, box_ioa])
def test_narrow_integers_in_object_xywh_boxes_do_not_wrap(function: Callable[..., np.ndarray]) -> None:
    """An object array of int16 values is widened before the width is added to the left edge."""
    boxes = np.array([[30000, 0, 10000, 10]], dtype=np.int16)
    objects = np.empty(boxes.shape, dtype=object)
    for index, value in np.ndenumerate(boxes):
        objects[index] = value

    assert function(objects, objects, box_format="xywh")[0, 0] == 1.0


@pytest.mark.parametrize("function", [box_iou, box_ioa])
def test_fractions_in_object_xywh_boxes_stay_exact(function: Callable[..., np.ndarray]) -> None:
    """A half-pixel width is added to a left edge that float64 cannot hold before the corner is rounded."""
    boxes = np.array([[Fraction(2**54 + 1, 4), 0, Fraction(1, 2), 1]], dtype=object)

    assert function(boxes, boxes, box_format="xywh")[0, 0] == 1.0


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_box_leaves_other_pairs_exact(value: float) -> None:
    """A box without an exact value does not move the other pairs of its batch to float64."""
    wide = np.array([[2**63 - 10, 0, 20, 2]], dtype=np.int64)
    # float64 cannot add the width of `wide`, and int64 overflows on it.
    finite = [2.0**63, 0, 16384, 2]
    batch = np.array([finite, [value, 0, 1, 1]], dtype=np.float64)

    with np.errstate(invalid="ignore"):
        scores = box_iou(wide, batch, box_format="xywh")

    assert scores[0, 0] == 20 / (40 + 32768 - 20)


@pytest.mark.parametrize("integer_dtype", [pytest.param(np.int64, id="int64"), pytest.param(object, id="object")])
@pytest.mark.parametrize(
    "function, swapped, expected",
    [
        pytest.param(box_iou, False, 0.5, id="iou"),
        pytest.param(box_iou, True, 0.5, id="iou-swapped"),
        pytest.param(box_ioa, False, 1.0, id="ioa"),
        pytest.param(box_ioa, True, 0.5, id="ioa-swapped"),
    ],
)
def test_object_array_floats_stay_exact(
    function: Callable[..., np.ndarray], swapped: bool, expected: float, integer_dtype: type[object]
) -> None:
    """Floats held in an object array are compared exactly with integer corners above `2**53`."""
    edge = 2**53
    integers = np.array([[edge + 1, 0, edge + 2, 1]], dtype=integer_dtype)
    floats = np.array([[edge, 0, edge + 2, 1]], dtype=np.float64).astype(object)
    boxes1, boxes2 = (floats, integers) if swapped else (integers, floats)

    assert function(boxes1, boxes2)[0, 0] == expected


@pytest.mark.parametrize(
    "edge, integer_dtype",
    [pytest.param(2**53, np.int64, id="int64"), pytest.param(10**400, object, id="beyond-float64")],
)
@pytest.mark.parametrize(
    "function, swapped, expected",
    [
        pytest.param(box_iou, False, 0.5, id="iou"),
        pytest.param(box_iou, True, 0.5, id="iou-swapped"),
        pytest.param(box_ioa, False, 1.0, id="ioa"),
        pytest.param(box_ioa, True, 0.5, id="ioa-swapped"),
    ],
)
def test_non_finite_object_box_leaves_other_pairs_exact(
    function: Callable[..., np.ndarray], swapped: bool, expected: float, edge: int, integer_dtype: type[object]
) -> None:
    """Keep the finite overlap exact even beside an object box with infinite height."""
    largest = np.finfo(np.float64).max
    integers = np.array([[edge + 1, 0, edge + 2, 1]], dtype=integer_dtype)
    batch = np.array([[edge, 0.0, edge + 2, 1.0], [-largest, 0, largest, np.inf]], dtype=object)
    boxes1, boxes2 = (batch, integers) if swapped else (integers, batch)

    with np.errstate(over="ignore", invalid="ignore"):
        scores = function(boxes1, boxes2)

    assert scores[0, 0] == expected
