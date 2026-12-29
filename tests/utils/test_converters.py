# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest

from trackers.utils.converters import (
    xcycsr_to_xyxy,
    xywh_to_xyxy,
    xyxy_to_xcycsr,
    xyxy_to_xywh,
)


class TestXYWHConversion:
    """Xyxy ↔ xywh conversions and round-trip."""

    @pytest.mark.parametrize(
        ("xyxy", "expected"),
        [
            pytest.param(np.array([0.0, 0.0, 10.0, 20.0]), np.array([5.0, 10.0, 10.0, 20.0]), id="origin-rect"),
            pytest.param(np.array([-2.0, -4.0, 2.0, 4.0]), np.array([0.0, 0.0, 4.0, 8.0]), id="neg-coords"),
        ],
    )
    def test_xyxy_to_xywh(self, xyxy: np.ndarray, expected: np.ndarray) -> None:
        """xyxy_to_xywh converts a single 1-D xyxy box to (cx, cy, w, h)."""
        result = xyxy_to_xywh(xyxy)
        assert result.shape == (4,)
        np.testing.assert_array_almost_equal(result, expected, decimal=6)

    def test_xyxy_to_xywh_batch(self) -> None:
        """xyxy_to_xywh converts a 2-D batch of xyxy boxes element-wise."""
        xyxy = np.array([[0.0, 0.0, 2.0, 2.0], [10.0, 20.0, 30.0, 50.0]])
        expected = np.array([[1.0, 1.0, 2.0, 2.0], [20.0, 35.0, 20.0, 30.0]])
        result = xyxy_to_xywh(xyxy)
        assert result.shape == (2, 4)
        np.testing.assert_array_almost_equal(result, expected, decimal=6)

    @pytest.mark.parametrize(
        ("box", "dtype", "expected"),
        [
            pytest.param([-30000, 0, 30000, 10], np.int16, [0, 5, 60000, 10], id="int16-width-overflows"),
            pytest.param([30000, 0, 32000, 10], np.float16, [31000, 5, 2000, 10], id="float16-center-rounds"),
            pytest.param([2**53 + 1, 0, 2**53 + 3, 2], np.int64, [2**53 + 2, 1, 2, 2], id="int64-corners-round"),
            pytest.param([2**63, 0, 2**64 - 2048, 2], np.uint64, [3 * 2**62 - 1024, 1, 2**63 - 2048, 2], id="uint64"),
        ],
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_xyxy_to_xywh_is_exact_for_narrow_and_wide_types(
        self, box: list[int], dtype: type[np.number], expected: list[int], batched: bool
    ) -> None:
        """Center and size are the float64 values nearest to the exact ones, whatever type holds the corners."""
        xyxy = np.array([box] if batched else box, dtype=dtype)

        result = xyxy_to_xywh(xyxy)

        np.testing.assert_array_equal(result.reshape(-1, 4)[0], np.array(expected, dtype=np.float64))

    @pytest.mark.parametrize(
        ("xywh", "expected"),
        [
            pytest.param(np.array([5.0, 10.0, 10.0, 20.0]), np.array([0.0, 0.0, 10.0, 20.0]), id="origin-rect"),
            pytest.param(np.array([0.0, 0.0, 4.0, 8.0]), np.array([-2.0, -4.0, 2.0, 4.0]), id="neg-coords"),
        ],
    )
    def test_xywh_to_xyxy(self, xywh: np.ndarray, expected: np.ndarray) -> None:
        """xywh_to_xyxy converts a single 1-D (cx, cy, w, h) box to xyxy."""
        result = xywh_to_xyxy(xywh)
        assert result.shape == (4,)
        np.testing.assert_array_almost_equal(result, expected, decimal=6)

    def test_xywh_to_xyxy_batch(self) -> None:
        """xywh_to_xyxy converts a 2-D batch of (cx, cy, w, h) boxes element-wise."""
        xywh = np.array([[1.0, 1.0, 2.0, 2.0], [20.0, 35.0, 20.0, 30.0]])
        expected = np.array([[0.0, 0.0, 2.0, 2.0], [10.0, 20.0, 30.0, 50.0]])
        result = xywh_to_xyxy(xywh)
        assert result.shape == (2, 4)
        np.testing.assert_array_almost_equal(result, expected, decimal=6)

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param(np.array([0.0, 0.0, 10.0, 20.0]), id="origin-rect"),
            pytest.param(np.array([10.0, 20.0, 30.0, 50.0]), id="offset-rect"),
            pytest.param(np.array([-2.0, -4.0, 2.0, 4.0]), id="neg-coords"),
        ],
    )
    def test_roundtrip(self, xyxy: np.ndarray) -> None:
        """Xyxy → xywh → xyxy round-trip recovers the original box without drift."""
        xywh = xyxy_to_xywh(xyxy)
        recovered = xywh_to_xyxy(xywh)
        np.testing.assert_array_almost_equal(recovered, xyxy, decimal=6)


class TestXCYCSRConversion:
    """Xyxy ↔ xcycsr (center-x, center-y, scale, aspect) conversions and round-trip."""

    @pytest.mark.parametrize(
        ("xyxy", "expected"),
        [
            pytest.param(
                np.array([0.0, 0.0, 1.0, 1.0]),
                np.array([0.5, 0.5, 1.0, 1.0]),
                id="unit-square",
            ),
            pytest.param(
                np.array([10.0, 20.0, 12.0, 24.0]),
                np.array([11.0, 22.0, 8.0, 0.5]),
                id="rect-2x4",
            ),
            pytest.param(
                np.array([0.0, 0.0, 100.0, 50.0]),
                np.array([50.0, 25.0, 5000.0, 2.0]),
                id="wide-rect",
            ),
            pytest.param(
                np.array([5.0, 5.0, 15.0, 55.0]),
                np.array([10.0, 30.0, 500.0, 0.2]),
                id="tall-rect",
            ),
            pytest.param(
                np.array([-5.0, -5.0, 5.0, 5.0]),
                np.array([0.0, 0.0, 100.0, 1.0]),
                id="neg-coords",
            ),
            pytest.param(
                np.array([0.0, 0.0, 0.001, 0.001]),
                np.array([0.0005, 0.0005, 0.000001, 0.999001]),
                id="sub-pixel",
            ),
            pytest.param(
                np.array([0.0, 0.0, 10000.0, 10000.0]),
                np.array([5000.0, 5000.0, 100000000.0, 1.0]),
                id="large-box",
            ),
        ],
    )
    def test_xyxy_to_xcycsr(self, xyxy: np.ndarray, expected: np.ndarray) -> None:
        """xyxy_to_xcycsr converts a 1-D xyxy box to (cx, cy, scale, aspect)."""
        result = xyxy_to_xcycsr(xyxy)
        assert result.shape == (4,)
        np.testing.assert_array_almost_equal(result, expected, decimal=5)

    @pytest.mark.parametrize("dtype", [np.float16, np.dtype(np.float16).newbyteorder(), np.int16, np.uint16])
    @pytest.mark.parametrize("batched", [False, True])
    def test_large_box_area(self, dtype: type[np.number] | np.dtype, batched: bool) -> None:
        """A 600 by 400 box fits in the input dtype but its area does not."""
        box = np.array([20, 30, 620, 430], dtype=dtype)
        boxes = box[None, :] if batched else box

        with np.errstate(over="raise"):
            state = xyxy_to_xcycsr(boxes)

        assert state.shape == boxes.shape
        np.testing.assert_allclose(state.reshape(-1, 4), [[320, 230, 240000, 1.5]])

    @pytest.mark.parametrize(
        ("dtype", "left"),
        [
            pytest.param(np.int64, 2**53, id="signed-positive"),
            pytest.param(np.int64, -(2**63), id="signed-minimum"),
            pytest.param(np.uint64, 2**64 - 2, id="unsigned-maximum"),
        ],
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_narrow_box_at_large_integer_coordinates(self, dtype: type[np.number], left: int, batched: bool) -> None:
        """Adjacent integer endpoints still produce a width of one."""
        box = np.array([left, 0, left + 1, 2], dtype=dtype)
        boxes = box[None, :] if batched else box

        state = xyxy_to_xcycsr(boxes)

        assert state.shape == boxes.shape
        np.testing.assert_allclose(state.reshape(-1, 4)[0, 2:], [2.0, 1 / (2 + 1e-6)])

    @pytest.mark.parametrize(
        ("dtype", "lower", "upper", "center"),
        [
            pytest.param(np.int64, 2**53 + 1, 2**53 + 3, 2**53 + 2, id="int64-corners-round"),
            pytest.param(np.int64, -(2**53), 2**53 - 1, -0.5, id="int64-extent-rounds"),
            pytest.param(np.uint64, 2**63 + 1023, 2**63 + 2049, 2**63 + 1536, id="uint64-corners-round"),
        ],
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_center_of_large_integer_box(
        self, dtype: type[np.number], lower: int, upper: int, center: float, batched: bool
    ) -> None:
        """The center is the float nearest to the exact midpoint although a corner or the extent is not exact."""
        box = np.array([lower, lower, upper, upper], dtype=dtype)
        boxes = box[None, :] if batched else box

        state = xyxy_to_xcycsr(boxes)

        np.testing.assert_array_equal(state.reshape(-1, 4)[0, :2], [float(center), float(center)])

    @pytest.mark.parametrize(
        ("dtype", "left", "width", "height"),
        [
            pytest.param(np.int64, 0, 2**53 + 1, 3, id="int64-width-rounds"),
            pytest.param(np.int64, -(2**62), 2**63 + 1025, 3, id="int64-width-overflows"),
            pytest.param(np.uint64, 0, 2**64 - 1025, 2**64 - 1025, id="uint64-both-round"),
        ],
    )
    @pytest.mark.parametrize("batched", [False, True])
    def test_area_of_wide_integer_box_is_rounded_once(
        self, dtype: type[np.number], left: int, width: int, height: int, batched: bool
    ) -> None:
        """The area is the float nearest to the exact product although an extent is not exact."""
        box = np.array([left, 0, left + width, height], dtype=dtype)
        boxes = box[None, :] if batched else box

        state = xyxy_to_xcycsr(boxes)

        assert state.reshape(-1, 4)[0, 2] == float(width * height)

    def test_xyxy_to_xcycsr_zero_height(self) -> None:
        """A zero-height box yields a finite xcycsr (no NaN/Inf) with scale=0."""
        xyxy = np.array([0.0, 0.0, 10.0, 0.0])
        result = xyxy_to_xcycsr(xyxy)
        assert np.isfinite(result).all()
        assert result[2] == 0.0

    def test_xyxy_to_xcycsr_2d_input(self) -> None:
        """A 1-row 2-D xyxy input keeps its 2-D shape after conversion."""
        xyxy = np.array([[0.0, 0.0, 1.0, 1.0]])
        result = xyxy_to_xcycsr(xyxy)
        assert result.shape == (1, 4)
        np.testing.assert_array_almost_equal(result[0], np.array([0.5, 0.5, 1.0, 1.0]), decimal=5)

    def test_xyxy_to_xcycsr_empty(self) -> None:
        """An empty (0, 4) xyxy batch returns an empty (0, 4) xcycsr batch."""
        xyxy = np.zeros((0, 4))
        result = xyxy_to_xcycsr(xyxy)
        assert result.shape == (0, 4)

    @pytest.mark.parametrize(
        ("xcycsr", "expected"),
        [
            pytest.param(
                np.array([0.5, 0.5, 1.0, 1.0]),
                np.array([0.0, 0.0, 1.0, 1.0]),
                id="unit-square",
            ),
            pytest.param(
                np.array([11.0, 22.0, 8.0, 0.5]),
                np.array([10.0, 20.0, 12.0, 24.0]),
                id="rect-2x4",
            ),
            pytest.param(
                np.array([50.0, 25.0, 5000.0, 2.0]),
                np.array([0.0, 0.0, 100.0, 50.0]),
                id="wide-box",
            ),
            pytest.param(
                np.array([10.0, 30.0, 500.0, 0.2]),
                np.array([5.0, 5.0, 15.0, 55.0]),
                id="tall-box",
            ),
            pytest.param(
                np.array([0.0, 0.0, 100.0, 1.0]),
                np.array([-5.0, -5.0, 5.0, 5.0]),
                id="center-at-origin",
            ),
            pytest.param(
                np.array([0.0005, 0.0005, 0.000001, 1.0]),
                np.array([0.0, 0.0, 0.001, 0.001]),
                id="very-small",
            ),
            pytest.param(
                np.array([5000.0, 5000.0, 100000000.0, 1.0]),
                np.array([0.0, 0.0, 10000.0, 10000.0]),
                id="very-large",
            ),
        ],
    )
    def test_xcycsr_to_xyxy(self, xcycsr: np.ndarray, expected: np.ndarray) -> None:
        """xcycsr_to_xyxy converts a 1-D (cx, cy, scale, aspect) box back to xyxy."""
        result = xcycsr_to_xyxy(xcycsr)
        assert result.shape == (4,)
        np.testing.assert_array_almost_equal(result, expected, decimal=4)

    @pytest.mark.parametrize(
        "xcycsr",
        [
            pytest.param(np.array([10.0, 20.0, 0.0, 1.0]), id="zero-scale"),
            pytest.param(np.array([10.0, 20.0, 100.0, 0.0]), id="zero-aspect"),
        ],
    )
    def test_xcycsr_to_xyxy_degenerate_collapses_to_point(self, xcycsr: np.ndarray) -> None:
        """Zero scale or zero aspect-ratio decodes to a finite point box at (cx, cy)."""
        result = xcycsr_to_xyxy(xcycsr)
        assert np.isfinite(result).all()
        np.testing.assert_array_almost_equal(result, [10.0, 20.0, 10.0, 20.0])

    def test_xcycsr_to_xyxy_batch_mixed_degenerate(self) -> None:
        """Batch path handles a mix of normal and degenerate boxes without error."""
        xcycsr = np.array(
            [
                [10.0, 20.0, 100.0, 1.0],  # normal box
                [10.0, 20.0, 0.0, 1.0],  # zero scale
                [10.0, 20.0, 100.0, 0.0],  # zero aspect
            ]
        )
        result = xcycsr_to_xyxy(xcycsr)
        assert np.isfinite(result).all()
        assert result.shape == (3, 4)
        np.testing.assert_array_almost_equal(result[0], [5.0, 15.0, 15.0, 25.0])
        np.testing.assert_array_almost_equal(result[1], [10.0, 20.0, 10.0, 20.0])
        np.testing.assert_array_almost_equal(result[2], [10.0, 20.0, 10.0, 20.0])

    def test_xcycsr_to_xyxy_negative_scale(self) -> None:
        """A negative-scale xcycsr decodes with NaN entries (sqrt of negative)."""
        xcycsr = np.array([10.0, 20.0, -100.0, 1.0])
        result = xcycsr_to_xyxy(xcycsr)
        assert np.isnan(result).any()

    def test_xcycsr_to_xyxy_batch_negative_scale(self) -> None:
        """Batch path propagates NaN for negative-scale inputs (sqrt of negative)."""
        xcycsr = np.array([[10.0, 20.0, -100.0, 1.0]])
        result = xcycsr_to_xyxy(xcycsr)
        assert np.isnan(result).any()

    def test_xcycsr_to_xyxy_2d_input(self) -> None:
        """A 1-row 2-D xcycsr input keeps its 2-D shape after conversion."""
        xcycsr = np.array([[0.5, 0.5, 1.0, 1.0]])
        result = xcycsr_to_xyxy(xcycsr)
        assert result.shape == (1, 4)
        np.testing.assert_array_almost_equal(result[0], np.array([0.0, 0.0, 1.0, 1.0]), decimal=5)

    @pytest.mark.parametrize("batched", [False, True], ids=("single", "batch"))
    @pytest.mark.parametrize(
        ("dtype", "expected_dtype"),
        [
            pytest.param(np.int8, np.float64, id="int8-promotes"),
            pytest.param(np.int16, np.float64, id="int16-promotes"),
            pytest.param(np.int32, np.float64, id="int32-promotes"),
            pytest.param(np.int64, np.float64, id="int64-promotes"),
            pytest.param(np.uint8, np.float64, id="uint8-promotes"),
            pytest.param(np.uint16, np.float64, id="uint16-promotes"),
            pytest.param(np.float16, np.float16, id="float16-preserved"),
            pytest.param(np.float32, np.float32, id="float32-preserved"),
            pytest.param(np.float64, np.float64, id="float64-preserved"),
        ],
    )
    def test_xcycsr_to_xyxy_decodes_in_floating_point(
        self, dtype: type[np.number], expected_dtype: type[np.floating], batched: bool
    ) -> None:
        """Integer input becomes float64; floating input retains its dtype."""
        box = np.array([10, 20, 25, 1], dtype=dtype)
        xcycsr = box[np.newaxis, :] if batched else box

        result = xcycsr_to_xyxy(xcycsr)

        assert result.shape == xcycsr.shape
        assert result.dtype == expected_dtype
        np.testing.assert_array_equal(result.reshape(-1, 4), [[7.5, 17.5, 12.5, 22.5]])

    @pytest.mark.parametrize("batched", [False, True], ids=("single", "batch"))
    def test_xcycsr_to_xyxy_integer_product_is_promoted_before_arithmetic(self, batched: bool) -> None:
        """An int16 scale product must not overflow before decoding."""
        box = np.array([100, 100, 30000, 2], dtype=np.int16)
        xcycsr = box[np.newaxis, :] if batched else box

        result = xcycsr_to_xyxy(xcycsr)
        expected = xcycsr_to_xyxy(xcycsr.astype(np.float64))

        assert result.dtype == np.float64
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, expected)

    def test_xcycsr_to_xyxy_empty(self) -> None:
        """An empty (0, 4) xcycsr batch returns an empty (0, 4) xyxy batch."""
        xcycsr = np.zeros((0, 4))
        result = xcycsr_to_xyxy(xcycsr)
        assert result.shape == (0, 4)

    @pytest.mark.parametrize(
        "xyxy",
        [
            pytest.param(np.array([0.0, 0.0, 1.0, 1.0]), id="unit-square"),
            pytest.param(np.array([10.0, 20.0, 30.0, 50.0]), id="offset-rect"),
            pytest.param(np.array([100.0, 200.0, 150.0, 210.0]), id="medium-rect"),
            pytest.param(np.array([-10.0, -20.0, 10.0, 20.0]), id="neg-coords"),
            pytest.param(np.array([0.0, 0.0, 0.01, 0.01]), id="sub-pixel"),
            pytest.param(np.array([0.0, 0.0, 1000.0, 500.0]), id="wide-large"),
        ],
    )
    def test_roundtrip(self, xyxy: np.ndarray) -> None:
        """Xyxy → xcycsr → xyxy round-trip recovers the original 1-D box."""
        xcycsr = xyxy_to_xcycsr(xyxy)
        recovered = xcycsr_to_xyxy(xcycsr)
        np.testing.assert_array_almost_equal(recovered, xyxy, decimal=5)

    def test_roundtrip_2d(self) -> None:
        """Xyxy → xcycsr → xyxy round-trip preserves the original 2-D shape."""
        xyxy = np.array([[0.0, 0.0, 10.0, 10.0]])
        xcycsr = xyxy_to_xcycsr(xyxy)
        recovered = xcycsr_to_xyxy(xcycsr)
        assert recovered.shape == (1, 4)
        np.testing.assert_array_almost_equal(recovered, xyxy, decimal=5)

    def test_roundtrip_degenerate_is_lossy(self) -> None:
        """Xyxy → xcycsr → xyxy is lossy for zero-area boxes; asserts the known result."""
        xyxy = np.array([0.0, 0.0, 10.0, 0.0])
        xcycsr = xyxy_to_xcycsr(xyxy)
        recovered = xcycsr_to_xyxy(xcycsr)
        # scale = w*h = 0 erases size information; width collapses and cannot be recovered.
        np.testing.assert_array_almost_equal(recovered, [5.0, 0.0, 5.0, 0.0], decimal=5)
