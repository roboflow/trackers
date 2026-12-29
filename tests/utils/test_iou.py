# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
torchvision = pytest.importorskip("torchvision")

from trackers.utils.iou import (  # noqa: E402
    BaseIoU,
    BIoU,
    CIoU,
    DIoU,
    GIoU,
    IoU,
    _center_displacement,
    _compute_iou_and_enclosing,
    _prepare_signed_boxes,
    variant_from_name,
)


def _torchvision_giou(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """Reference GIoU from torchvision."""
    t1 = torch.tensor(boxes_1, dtype=torch.float64)
    t2 = torch.tensor(boxes_2, dtype=torch.float64)
    return torchvision.ops.generalized_box_iou(t1, t2).numpy()


def _torchvision_diou(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """Reference DIoU from torchvision."""
    t1 = torch.tensor(boxes_1, dtype=torch.float64)
    t2 = torch.tensor(boxes_2, dtype=torch.float64)
    return torchvision.ops.distance_box_iou(t1, t2).numpy()


def _torchvision_ciou(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """Reference CIoU from torchvision."""
    t1 = torch.tensor(boxes_1, dtype=torch.float64)
    t2 = torch.tensor(boxes_2, dtype=torch.float64)
    return torchvision.ops.complete_box_iou(t1, t2).numpy()


def _reference_biou(boxes_1: np.ndarray, boxes_2: np.ndarray, buffer_ratio: float = 0.1) -> np.ndarray:
    """Independent BIoU reference: buffer boxes, then apply vanilla IoU."""
    boxes_1_b = boxes_1.astype(np.float64, copy=True)
    boxes_2_b = boxes_2.astype(np.float64, copy=True)

    w1 = boxes_1_b[:, 2] - boxes_1_b[:, 0]
    h1 = boxes_1_b[:, 3] - boxes_1_b[:, 1]
    w2 = boxes_2_b[:, 2] - boxes_2_b[:, 0]
    h2 = boxes_2_b[:, 3] - boxes_2_b[:, 1]

    r = buffer_ratio
    boxes_1_b[:, 0] -= r * w1
    boxes_1_b[:, 1] -= r * h1
    boxes_1_b[:, 2] += r * w1
    boxes_1_b[:, 3] += r * h1

    boxes_2_b[:, 0] -= r * w2
    boxes_2_b[:, 1] -= r * h2
    boxes_2_b[:, 2] += r * w2
    boxes_2_b[:, 3] += r * h2

    return _iou.compute(boxes_1_b, boxes_2_b).astype(np.float64)


_iou = IoU()
_biou = BIoU()
_giou = GIoU()
_diou = DIoU()
_ciou = CIoU()


_TORCHVISION_COMPARISON_VARIANTS = [
    pytest.param(_biou, _reference_biou, id="biou"),
    pytest.param(_giou, _torchvision_giou, id="giou"),
    pytest.param(_diou, _torchvision_diou, id="diou"),
    pytest.param(_ciou, _torchvision_ciou, id="ciou"),
]

_TORCHVISION_COMPARISON_CASES = [
    pytest.param(
        np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 40.0, 50.0]]),
        np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 40.0, 50.0]]),
        (2, 2),
        True,
        None,
        id="identical_boxes",
    ),
    pytest.param(
        np.array([[0.0, 0.0, 10.0, 10.0]]),
        np.array([[5.0, 5.0, 15.0, 15.0]]),
        (1, 1),
        False,
        None,
        id="partial_overlap",
    ),
    pytest.param(
        np.array([[0.0, 0.0, 10.0, 10.0]]),
        np.array([[12.0, 0.0, 22.0, 10.0]]),
        (1, 1),
        False,
        0.0,
        id="no_overlap_nearby",
    ),
    pytest.param(
        np.array([[0.0, 0.0, 1.0, 1.0]]),
        np.array([[100.0, 100.0, 101.0, 101.0]]),
        (1, 1),
        False,
        -0.5,
        id="no_overlap_far_apart",
    ),
    pytest.param(
        np.array([[0.0, 0.0, 100.0, 100.0]]),
        np.array([[25.0, 25.0, 75.0, 75.0]]),
        (1, 1),
        False,
        None,
        id="one_box_enclosing_other",
    ),
    pytest.param(
        np.array([[0.0, 0.0, 10.0, 10.0]]),
        np.array([[10.0, 0.0, 20.0, 10.0]]),
        (1, 1),
        False,
        None,
        id="touching_boxes",
    ),
    pytest.param(
        np.array(
            [
                [0.0, 0.0, 10.0, 10.0],
                [20.0, 20.0, 30.0, 30.0],
                [50.0, 50.0, 80.0, 80.0],
            ]
        ),
        np.array(
            [
                [5.0, 5.0, 15.0, 15.0],
                [100.0, 100.0, 110.0, 110.0],
            ]
        ),
        (3, 2),
        False,
        None,
        id="batch_n_by_m",
    ),
    pytest.param(
        np.array([[-10.0, -10.0, 5.0, 5.0]]),
        np.array([[-3.0, -3.0, 12.0, 12.0]]),
        (1, 1),
        False,
        None,
        id="negative_coordinates",
    ),
    pytest.param(
        np.array(
            [
                [0.0, 0.0, 100.0, 10.0],
                [0.0, 0.0, 10.0, 100.0],
                [0.0, 0.0, 50.0, 50.0],
            ]
        ),
        np.array(
            [
                [10.0, 0.0, 60.0, 8.0],
                [2.0, 10.0, 12.0, 80.0],
            ]
        ),
        (3, 2),
        False,
        None,
        id="various_aspect_ratios",
    ),
]


@pytest.mark.parametrize(
    "metric",
    [pytest.param(GIoU(), id="giou"), pytest.param(DIoU(), id="diou"), pytest.param(CIoU(), id="ciou")],
)
class TestSignedIoULargeIntegerOffsets:
    """Check that translation preserves signed IoU beyond float64 integer precision."""

    @pytest.mark.parametrize(
        "offset, dtype",
        [
            pytest.param(2**53, np.int64, id="positive-int64"),
            pytest.param(-(2**63), np.int64, id="minimum-int64"),
            pytest.param(2**64 - 2, np.uint64, id="near-maximum-uint64"),
        ],
    )
    def test_self_similarity_with_distant_box(self, metric: BaseIoU, offset: int, dtype: type[np.integer]) -> None:
        """A narrow box keeps positive area even when another box is near zero."""
        boxes = np.array([[offset, 0, offset + 1, 1], [0, 0, 1, 1]], dtype=dtype)

        result = metric.compute(boxes, boxes)

        np.testing.assert_array_equal(result.diagonal(), np.ones(2))
        assert np.isfinite(result).all()
        assert result[0, 1] < 0

    @pytest.mark.parametrize("integer_first", [True, False])
    def test_mixed_dtype_overlap_matches_origin(self, metric: BaseIoU, integer_first: bool) -> None:
        """Mixed coordinates retain the exact overlap and center separation."""
        offset = 2**53
        integers = np.array([[offset + 1, 0, offset + 4, 1]], dtype=np.int64)
        floats = np.array([[offset, 0, offset + 2, 1]], dtype=np.float64)
        origin_integers = np.array([[1, 0, 4, 1]], dtype=np.int64)
        origin_floats = np.array([[0, 0, 2, 1]], dtype=np.float64)
        operands = (integers, floats) if integer_first else (floats, integers)
        controls = (origin_integers, origin_floats) if integer_first else (origin_floats, origin_integers)

        np.testing.assert_allclose(metric.compute(*operands), metric.compute(*controls), atol=1e-12)

    @pytest.mark.parametrize(
        "offset, dtype",
        [
            pytest.param(2**52, np.float64, id="float64"),
            pytest.param(2**23, np.float32, id="float32"),
        ],
    )
    def test_mixed_dtype_score_ignores_other_boxes(
        self, metric: BaseIoU, offset: int, dtype: type[np.floating]
    ) -> None:
        """A pair scores as at the origin, both alone and beside a box that needs exact integers.

        The corners are exact in ``dtype``, but the sum of the floating corners is not, so the half-pixel center of the
        floating box is lost if it is computed before the subtraction.
        """
        integers = np.array([[offset - 2, 0, offset, 1]], dtype=np.int64)
        floats = np.array([[offset - 1, 0, offset + 2, 1]], dtype=dtype)
        large = np.array([[2**53 + 1, 0, 2**53 + 4, 1]], dtype=np.int64)
        expected = metric.compute(np.array([[0, 0, 2, 1]]), np.array([[1, 0, 4, 1]]))

        alone = metric.compute(integers, floats)
        batched = metric.compute(np.concatenate([integers, large]), floats)

        np.testing.assert_allclose(alone, expected, rtol=0, atol=1e-12)
        np.testing.assert_allclose(batched[:1], expected, rtol=0, atol=1e-12)

    def test_extended_precision_centers_match_origin(self, metric: BaseIoU) -> None:
        """Half-pixel centers survive although the sum of two exact corners is rounded in ``longdouble``."""
        offset = 2 ** np.finfo(np.longdouble).nmant
        boxes_1 = np.array([[1, 0, 4, 1]], dtype=np.longdouble)
        boxes_2 = np.array([[0, 0, 2, 1]], dtype=np.longdouble)
        shift = np.array([offset, 0, offset, 0], dtype=np.longdouble)

        result = metric.compute(boxes_1 + shift, boxes_2 + shift)

        np.testing.assert_allclose(result, metric.compute(boxes_1, boxes_2), atol=1e-12)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).nmant < 63,
        reason="longdouble must represent uint64 corners",
    )
    @pytest.mark.parametrize("integer_first", [True, False])
    def test_mixed_uint64_and_extended_precision_centers_match_origin(
        self, metric: BaseIoU, integer_first: bool
    ) -> None:
        """Mixed ``uint64`` and ``longdouble`` boxes from ``2**63`` keep their center separation."""
        offset = 2**63
        integers = np.array([[offset + 1, 0, offset + 4, 1]], dtype=np.uint64)
        wide = np.array([[offset, 0, offset + 2, 1]], dtype=np.uint64).astype(np.longdouble)
        operands = (integers, wide) if integer_first else (wide, integers)
        origin = (np.array([[1, 0, 4, 1]]), np.array([[0, 0, 2, 1]]))
        controls = origin if integer_first else origin[::-1]

        np.testing.assert_allclose(metric.compute(*operands), metric.compute(*controls), atol=1e-12)

    @pytest.mark.skipif(
        np.finfo(np.longdouble).maxexp <= 4096 or np.finfo(np.longdouble).nmant < 63,
        reason="longdouble must represent int64 corners and squares of coordinates beyond float64 range",
    )
    def test_mixed_extended_precision_retains_range(self, metric: BaseIoU) -> None:
        """Wide floating geometry remains finite when paired with large int64 coordinates."""
        integers = np.array([[2**53, 0, 2**53 + 2, 1]], dtype=np.int64)
        wide = np.array([[np.longdouble("1e400"), 0, np.longdouble("2e400"), 1]], dtype=np.longdouble)

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = metric.compute(integers, wide)

        assert np.isfinite(result).all()
        assert result[0, 0] < 0


@pytest.mark.parametrize(
    "metric",
    [pytest.param(GIoU(), id="giou"), pytest.param(DIoU(), id="diou"), pytest.param(CIoU(), id="ciou")],
)
class TestSignedIoUMixedPrecision:
    """Check boxes whose area fits float64 exactly but rounds in float32."""

    @pytest.mark.parametrize("float32_first", [True, False])
    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float64])
    def test_identical_boxes_score_exactly_one(
        self, metric: BaseIoU, dtype: type[np.number], float32_first: bool
    ) -> None:
        """The same box in two dtypes is a perfect match and scores no higher than 1.

        An area rounded down in float32 beside an exact float64 intersection makes the union smaller than the
        intersection. The comparison is exact because the excess of GIoU is only a few float64 steps.
        """
        wide = np.array([[0, 0, 4097, 4097]], dtype=dtype)
        narrow = wide.astype(np.float32)
        operands = (narrow, wide) if float32_first else (wide, narrow)

        np.testing.assert_array_equal(metric.compute(*operands), [[1.0]])

    @pytest.mark.parametrize(
        "corners",
        [
            pytest.param([0, 0, 4097, 4097], id="identical"),
            pytest.param([1000, 500, 5097, 4597], id="overlapping"),
        ],
    )
    def test_score_is_same_beside_far_integer_box(self, metric: BaseIoU, corners: list[int]) -> None:
        """A far box that switches the batch to exact integers leaves the score of another pair unchanged."""
        integers = np.array([[0, 0, 4097, 4097]], dtype=np.int64)
        far = np.array([[2**60, 2**60, 2**60 + 10, 2**60 + 10]], dtype=np.int64)
        floats = np.array([corners], dtype=np.float32)

        alone = metric.compute(integers, floats)
        batched = metric.compute(np.concatenate([integers, far]), floats)

        np.testing.assert_array_equal(batched[:1], alone)

    @pytest.mark.parametrize(
        "scale",
        [
            pytest.param(2.0**62, id="largest-safe-corner"),
            pytest.param(2.0**64, id="area-overflows"),
            pytest.param(2.0**127, id="width-overflows"),
        ],
    )
    def test_float32_score_does_not_depend_on_scale(self, metric: BaseIoU, scale: float) -> None:
        """Boxes score as at unit scale although their areas or widths exceed the float32 range."""
        left = np.array([[-1, -1, 1, 1]], dtype=np.float32)
        right = np.array([[-1, -1, 1, 1], [0, -0.5, 1, 1]], dtype=np.float32)
        expected = metric.compute(left, right)

        with np.errstate(over="raise", invalid="raise"):
            result = metric.compute(left * np.float32(scale), right * np.float32(scale))

        assert result[0, 0] == 1.0
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-6)

    @pytest.mark.parametrize("start", [pytest.param(0, id="huge-in-both"), pytest.param(1, id="huge-in-second")])
    def test_float32_score_ignores_huge_box(self, metric: BaseIoU, start: int) -> None:
        """A box beyond the float32 range leaves the score of every other pair as it is without that box.

        The area of the smallest box is zero in float32 but not in float64, so its score shows which type was used.
        """
        side = 2.0**-80
        boxes = np.array([[0, 0, side, side], [0, 0, 10, 10], [3, 1, 14, 9]], dtype=np.float32)
        with_huge = np.concatenate([np.array([[0, 0, 2.0**64, 2.0**64]], dtype=np.float32), boxes])

        batched = metric.compute(with_huge[start:], with_huge)

        np.testing.assert_array_equal(batched[-len(boxes) :, 1:], metric.compute(boxes, boxes))

    @pytest.mark.parametrize("huge_corner", [pytest.param(None, id="alone"), pytest.param(2.0**63, id="beside-huge")])
    def test_tiny_float32_box_matches_itself(self, metric: BaseIoU, huge_corner: float | None) -> None:
        """A box whose area is zero in float32 still scores 1 against itself, alone or in a mixed batch."""
        side = 2.0**-80
        boxes = np.array([[0, 0, side, side]], dtype=np.float32)
        others = boxes if huge_corner is None else np.array([[0, 0, side, side], [0, 0, huge_corner, 1]], np.float32)

        assert metric.compute(boxes, others)[0, 0] == 1.0

    def test_float16_beside_huge_float32_box_does_not_overflow(self, metric: BaseIoU) -> None:
        """Classifying float16 boxes must not cast the float32 limit to float16."""
        small = np.array([[0, 0, 1, 1]], dtype=np.float16)
        huge = np.array([[0, 0, 2.0**63, 1]], dtype=np.float32)

        with np.errstate(over="raise"):
            assert np.isfinite(metric.compute(small, huge)).all()


@pytest.mark.parametrize(
    "start_dtype, end_dtype, limit",
    [
        pytest.param(np.float32, np.float32, 2**24, id="float32"),
        pytest.param(np.float64, np.float64, 2**53, id="float64"),
        pytest.param(np.int64, np.int64, 2**53, id="int64"),
        pytest.param(np.float64, np.int64, 2**53, id="float64-to-int64"),
    ],
)
def test_center_displacement_keeps_one_pixel_beside_large_size_change(
    start_dtype: type[np.number], end_dtype: type[np.number], limit: int
) -> None:
    """A box that grows past the exact integer range of a floating type still reports its one-pixel center motion.

    Every corner is exact, but the corner differences ``-limit - 1`` and ``limit + 3`` are not. Rounding each of them
    before they cancel doubles the motion. The center moves from 2 to 3 along x and from -2 to -3 along y.
    """
    start = np.array([1, -3, 3, -1], dtype=start_dtype)
    end = np.array([-limit, -limit - 6, limit + 6, limit], dtype=end_dtype)

    displacement = _center_displacement(*_prepare_signed_boxes(start, end))

    np.testing.assert_array_equal(displacement, [1.0, -1.0])


class TestIoUVariantsAgainstTorchvision:
    """Compare IoU variants against reference implementations."""

    @pytest.mark.parametrize(
        "metric, reference",
        [(_giou, _torchvision_giou), (_diou, _torchvision_diou), (_ciou, _torchvision_ciou)],
    )
    @pytest.mark.parametrize("dtype", [np.float16, np.int16, np.uint16])
    def test_large_boxes(self, metric, reference, dtype: type[np.number]) -> None:
        """Areas and squared center distances can overflow even if the corners fit."""
        left = np.array([[20, 30, 620, 430]], dtype=dtype)
        right = np.array([[20, 30, 620, 430], [400, 80, 940, 510], [800, 20, 950, 110]], dtype=dtype)
        expected = reference(left.astype(np.float64), right.astype(np.float64))

        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = metric.compute(left, right)

        np.testing.assert_allclose(result, expected, atol=1e-6)

    @pytest.mark.parametrize("ours, ref_or_baseline", _TORCHVISION_COMPARISON_VARIANTS)
    @pytest.mark.parametrize(
        "boxes_1, boxes_2, expected_shape, diag_one, upper_bound",
        _TORCHVISION_COMPARISON_CASES,
    )
    def test_cases(
        self,
        ours,
        ref_or_baseline,
        boxes_1: np.ndarray,
        boxes_2: np.ndarray,
        expected_shape: tuple[int, int],
        diag_one: bool,
        upper_bound: float | None,
    ) -> None:
        """Validate variant-vs-reference parity across shared geometric scenarios.

        `upper_bound` is used only for cases where the original tests expected negative scores for non-overlapping boxes
        (GIoU/DIoU/CIoU). BIoU is intentionally excluded from this check because buffered IoU is IoU-like (non-negative)
        and can be zero or positive for such cases.
        """
        result = ours.compute(boxes_1, boxes_2)
        expected = ref_or_baseline(boxes_1, boxes_2)
        assert result.shape == expected_shape
        np.testing.assert_allclose(result, expected, atol=1e-6)
        if diag_one:
            np.testing.assert_allclose(np.diag(result), 1.0, atol=1e-6)
        # Negative upper-bound expectations are metric-specific to
        # GIoU/DIoU/CIoU; they are not a valid invariant for BIoU.
        if upper_bound is not None and ref_or_baseline is not _reference_biou:
            assert result[0, 0] < upper_bound

    @pytest.mark.parametrize("ours, ref_or_baseline", _TORCHVISION_COMPARISON_VARIANTS)
    def test_large_random_batch(self, ours, ref_or_baseline) -> None:
        rng = np.random.default_rng(42)
        xy = rng.uniform(0, 500, size=(50, 2))
        wh = rng.uniform(5, 100, size=(50, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 500, size=(30, 2))
        wh2 = rng.uniform(5, 100, size=(30, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        result = ours.compute(boxes_1, boxes_2)
        expected = ref_or_baseline(boxes_1, boxes_2)
        assert result.shape == (50, 30)
        np.testing.assert_allclose(result, expected, atol=1e-6)


class TestBIoUProperties:
    """Verify behavior of Buffered IoU."""

    def test_buffer_zero_matches_iou(self) -> None:
        boxes_1 = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 35.0, 40.0]], dtype=np.float64)
        boxes_2 = np.array([[5.0, 5.0, 15.0, 15.0], [50.0, 50.0, 60.0, 60.0]], dtype=np.float64)
        biou0 = BIoU(buffer_ratio=0.0).compute(boxes_1, boxes_2)
        iou = _iou.compute(boxes_1, boxes_2).astype(np.float64)
        np.testing.assert_allclose(biou0, iou, atol=1e-10)

    def test_nearby_non_overlap_gets_positive_signal(self) -> None:
        boxes_1 = np.array([[0.0, 0.0, 10.0, 10.0]])
        boxes_2 = np.array([[11.0, 0.0, 21.0, 10.0]])
        iou = _iou.compute(boxes_1, boxes_2)[0, 0]
        biou = BIoU(buffer_ratio=0.1).compute(boxes_1, boxes_2)[0, 0]
        assert iou == 0.0
        assert biou > 0.0

    def test_invalid_negative_buffer_ratio(self) -> None:
        with pytest.raises(ValueError, match="buffer_ratio must be non-negative"):
            BIoU(buffer_ratio=-0.01)

    def test_biou_monotonic_in_buffer_ratio(self) -> None:
        """Larger buffer ratio yields equal-or-higher BIoU for near-miss boxes."""
        boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
        boxes_b = np.array([[11.0, 0.0, 21.0, 10.0]])  # 1px gap — no overlap at ratio=0
        ratios = [0.0, 0.05, 0.1, 0.2, 0.5]
        scores = [float(BIoU(r).compute(boxes_a, boxes_b)[0, 0]) for r in ratios]
        # Each step should be >= the previous (monotone non-decreasing)
        for i in range(len(scores) - 1):
            assert scores[i] <= scores[i + 1] + 1e-9, f"Not monotone at ratios {ratios[i]}/{ratios[i + 1]}"

    def test_biou_zero_ratio_matches_iou(self) -> None:
        """BIoU(buffer_ratio=0) should equal standard IoU for all box pairs."""
        rng = np.random.default_rng(42)
        boxes_a = rng.uniform(0, 100, (10, 4))
        boxes_a[:, 2:] += boxes_a[:, :2]  # ensure x2>x1, y2>y1
        boxes_b = rng.uniform(0, 100, (8, 4))
        boxes_b[:, 2:] += boxes_b[:, :2]
        np.testing.assert_allclose(
            BIoU(0.0).compute(boxes_a, boxes_b),
            IoU().compute(boxes_a, boxes_b),
            atol=1e-6,
        )


class TestGIoUProperties:
    """Verify mathematical properties of GIoU."""

    def test_range_is_minus_one_to_one(self) -> None:
        rng = np.random.default_rng(99)
        xy = rng.uniform(0, 500, size=(100, 2))
        wh = rng.uniform(1, 200, size=(100, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 500, size=(80, 2))
        wh2 = rng.uniform(1, 200, size=(80, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        result = _giou.compute(boxes_1, boxes_2)
        assert np.all(result >= -1.0 - 1e-9)
        assert np.all(result <= 1.0 + 1e-9)

    def test_symmetry(self) -> None:
        boxes_1 = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 35.0, 40.0]])
        boxes_2 = np.array([[5.0, 5.0, 15.0, 15.0], [50.0, 50.0, 60.0, 60.0]])
        result_ab = _giou.compute(boxes_1, boxes_2)
        result_ba = _giou.compute(boxes_2, boxes_1)
        np.testing.assert_allclose(result_ab, result_ba.T, atol=1e-10)

    def test_giou_leq_iou(self) -> None:
        """GIoU <= IoU always holds."""
        rng = np.random.default_rng(7)
        xy = rng.uniform(0, 100, size=(40, 2))
        wh = rng.uniform(5, 50, size=(40, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 100, size=(30, 2))
        wh2 = rng.uniform(5, 50, size=(30, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        iou_result = _iou.compute(boxes_1, boxes_2).astype(np.float64)
        giou_result = _giou.compute(boxes_1, boxes_2)
        assert np.all(giou_result <= iou_result + 1e-6)


class TestDIoUProperties:
    """Verify mathematical properties of DIoU."""

    def test_range_is_minus_one_to_one(self) -> None:
        rng = np.random.default_rng(101)
        xy = rng.uniform(0, 500, size=(100, 2))
        wh = rng.uniform(1, 200, size=(100, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 500, size=(80, 2))
        wh2 = rng.uniform(1, 200, size=(80, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        result = _diou.compute(boxes_1, boxes_2)
        assert np.all(result >= -1.0 - 1e-9)
        assert np.all(result <= 1.0 + 1e-9)

    def test_symmetry(self) -> None:
        boxes_1 = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 35.0, 40.0]])
        boxes_2 = np.array([[5.0, 5.0, 15.0, 15.0], [50.0, 50.0, 60.0, 60.0]])
        result_ab = _diou.compute(boxes_1, boxes_2)
        result_ba = _diou.compute(boxes_2, boxes_1)
        np.testing.assert_allclose(result_ab, result_ba.T, atol=1e-10)

    def test_diou_leq_iou(self) -> None:
        """DIoU <= IoU: center-distance penalty is nonnegative."""
        rng = np.random.default_rng(11)
        xy = rng.uniform(0, 100, size=(40, 2))
        wh = rng.uniform(5, 50, size=(40, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 100, size=(30, 2))
        wh2 = rng.uniform(5, 50, size=(30, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        iou_result = _iou.compute(boxes_1, boxes_2).astype(np.float64)
        diou_result = _diou.compute(boxes_1, boxes_2)
        assert np.all(diou_result <= iou_result + 1e-6)


class TestCIoUProperties:
    """Verify mathematical properties of CIoU."""

    def test_at_most_one(self) -> None:
        """Pairwise CIoU is at most 1; unlike IoU/DIoU/GIoU it can be < -1."""
        rng = np.random.default_rng(103)
        xy = rng.uniform(0, 500, size=(100, 2))
        wh = rng.uniform(1, 200, size=(100, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 500, size=(80, 2))
        wh2 = rng.uniform(1, 200, size=(80, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        result = _ciou.compute(boxes_1, boxes_2)
        assert np.all(result <= 1.0 + 1e-9)

    def test_symmetry(self) -> None:
        boxes_1 = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 35.0, 40.0]])
        boxes_2 = np.array([[5.0, 5.0, 15.0, 15.0], [50.0, 50.0, 60.0, 60.0]])
        result_ab = _ciou.compute(boxes_1, boxes_2)
        result_ba = _ciou.compute(boxes_2, boxes_1)
        np.testing.assert_allclose(result_ab, result_ba.T, atol=1e-10)

    def test_ciou_leq_diou(self) -> None:
        """CIoU <= DIoU: aspect-ratio term is nonnegative after scaling by alpha."""
        rng = np.random.default_rng(13)
        xy = rng.uniform(0, 100, size=(40, 2))
        wh = rng.uniform(5, 50, size=(40, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 100, size=(30, 2))
        wh2 = rng.uniform(5, 50, size=(30, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        diou_result = _diou.compute(boxes_1, boxes_2)
        ciou_result = _ciou.compute(boxes_1, boxes_2)
        assert np.all(ciou_result <= diou_result + 1e-6)


class TestNormalizeForFusion:
    """Verify the [0, 1] fusion contract of BaseIoU.normalize_for_fusion."""

    @pytest.mark.parametrize(
        "metric",
        [_iou, _biou, _giou, _diou, _ciou],
        ids=["IoU", "BIoU", "GIoU", "DIoU", "CIoU"],
    )
    def test_output_in_unit_range_over_random_batch(self, metric: BaseIoU) -> None:
        """normalize_for_fusion must map similarities into [0, 1] for score fusion.

        CIoU's aspect-ratio penalty drives raw scores below -1, so the naive ``(x + 1) / 2`` shift (without clamping)
        yields negatives that corrupt ``_fuse_score``. The other variants already lie in [0, 1] post-shift.
        """
        rng = np.random.default_rng(103)
        xy = rng.uniform(0, 500, size=(100, 2))
        wh = rng.uniform(1, 200, size=(100, 2))
        boxes_1 = np.hstack([xy, xy + wh])

        xy2 = rng.uniform(0, 500, size=(80, 2))
        wh2 = rng.uniform(1, 200, size=(80, 2))
        boxes_2 = np.hstack([xy2, xy2 + wh2])

        normalized = metric.normalize_for_fusion(metric.compute(boxes_1, boxes_2))
        assert np.all(normalized >= 0.0)
        assert np.all(normalized <= 1.0)

    @pytest.mark.parametrize(
        "metric",
        [_iou, _biou],
        ids=["IoU", "BIoU"],
    )
    def test_normalize_for_fusion_is_identity_for_unsigned_variants(self, metric: BaseIoU) -> None:
        """normalize_for_fusion must be a no-op for IoU and BIoU."""
        rng = np.random.default_rng(201)
        xy = rng.uniform(0, 100, (10, 2))
        wh = rng.uniform(1, 50, (10, 2))
        b1 = np.hstack([xy, xy + wh])
        xy2 = rng.uniform(0, 100, (8, 2))
        wh2 = rng.uniform(1, 50, (8, 2))
        b2 = np.hstack([xy2, xy2 + wh2])
        raw = metric.compute(b1, b2)
        np.testing.assert_array_equal(metric.normalize_for_fusion(raw), raw)

    @pytest.mark.parametrize(
        "metric",
        [_giou, _diou, _ciou],
        ids=["GIoU", "DIoU", "CIoU"],
    )
    def test_normalize_for_fusion_boundary_values(self, metric: BaseIoU) -> None:
        """Shift maps -1→0, 0→0.5, 1→1 exactly for signed IoU variants."""
        mat = np.array([[-1.0, 0.0, 1.0]])
        expected = np.array([[0.0, 0.5, 1.0]])
        np.testing.assert_allclose(metric.normalize_for_fusion(mat), expected, atol=1e-12)

    def test_ciou_below_minus_one_clamps_to_zero(self) -> None:
        """A wide-vs-tall, far-apart pair has CIoU < -1; fusion must stay >= 0."""
        boxes_1 = np.array([[0.0, 0.0, 100.0, 1.0]])  # w/h = 100
        boxes_2 = np.array([[400.0, 400.0, 401.0, 500.0]])  # w/h = 0.01, no overlap
        raw = _ciou.compute(boxes_1, boxes_2)
        assert raw[0, 0] < -1.0  # precondition: the regime that breaks the shift
        normalized = _ciou.normalize_for_fusion(raw)
        assert normalized[0, 0] >= 0.0
        assert normalized[0, 0] <= 1.0
        assert normalized[0, 0] == pytest.approx(0.0)


class TestEmptyArrayHandling:
    """Verify BaseIoU.compute handles empty inputs for all subclasses."""

    @pytest.mark.parametrize(
        "iou_instance",
        [_iou, _biou, _giou, _diou, _ciou],
        ids=["IoU", "BIoU", "GIoU", "DIoU", "CIoU"],
    )
    def test_empty_boxes_1(self, iou_instance) -> None:
        boxes_1 = np.empty((0, 4))
        boxes_2 = np.array([[0.0, 0.0, 10.0, 10.0]])
        result = iou_instance.compute(boxes_1, boxes_2)
        assert result.shape == (0, 1)

    @pytest.mark.parametrize(
        "iou_instance",
        [_iou, _biou, _giou, _diou, _ciou],
        ids=["IoU", "BIoU", "GIoU", "DIoU", "CIoU"],
    )
    def test_empty_boxes_2(self, iou_instance) -> None:
        boxes_1 = np.array([[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 15.0, 15.0]])
        boxes_2 = np.empty((0, 4))
        result = iou_instance.compute(boxes_1, boxes_2)
        assert result.shape == (2, 0)

    @pytest.mark.parametrize(
        "iou_instance",
        [_iou, _biou, _giou, _diou, _ciou],
        ids=["IoU", "BIoU", "GIoU", "DIoU", "CIoU"],
    )
    def test_both_empty(self, iou_instance) -> None:
        boxes_1 = np.empty((0, 4))
        boxes_2 = np.empty((0, 4))
        result = iou_instance.compute(boxes_1, boxes_2)
        assert result.shape == (0, 0)


class TestDegenerateInputs:
    """Pin behavior of BaseIoU.compute on edge-case inputs."""

    @pytest.mark.parametrize("metric", [IoU(), GIoU(), DIoU(), CIoU(), BIoU()])
    def test_nan_coordinates_raise(self, metric: BaseIoU) -> None:
        boxes_a = np.array([[0.0, 0.0, np.nan, 10.0]])
        boxes_b = np.array([[5.0, 5.0, 15.0, 15.0]])
        with pytest.raises(ValueError, match="non-finite"):
            metric.compute(boxes_a, boxes_b)

    @pytest.mark.parametrize("metric", [IoU(), GIoU(), DIoU(), CIoU(), BIoU()])
    def test_inf_coordinates_raise(self, metric: BaseIoU) -> None:
        boxes_a = np.array([[0.0, 0.0, np.inf, 10.0]])
        boxes_b = np.array([[5.0, 5.0, 15.0, 15.0]])
        with pytest.raises(ValueError, match="non-finite"):
            metric.compute(boxes_a, boxes_b)

    @pytest.mark.parametrize("metric", [IoU(), GIoU(), DIoU(), CIoU(), BIoU()])
    def test_zero_area_box_returns_finite(self, metric: BaseIoU) -> None:
        boxes_a = np.array([[5.0, 5.0, 5.0, 5.0]])  # zero-area
        boxes_b = np.array([[0.0, 0.0, 10.0, 10.0]])
        result = metric.compute(boxes_a, boxes_b)
        assert np.isfinite(result).all(), "Zero-area box should yield finite similarity"

    @pytest.mark.parametrize(
        "boxes_a",
        [
            pytest.param(np.array([[10.0, 0.0, 0.0, 10.0]]), id="inverted-x"),
            pytest.param(np.array([[0.0, 10.0, 10.0, 0.0]]), id="inverted-y"),
            pytest.param(np.array([[10.0, 10.0, 0.0, 0.0]]), id="inverted-both"),
        ],
    )
    def test_inverted_coords_score_exactly_like_a_zero_area_box(self, boxes_a: np.ndarray) -> None:
        """Every malformed ordering collapses to the degenerate zero-area GIoU score of ``0.0``.

        ``_compute_iou_and_enclosing`` clamps box extents at zero, so a malformed box contributes no area whichever
        corners are swapped. The exact value is asserted rather than a one-sided bound: without the clamp a doubly
        inverted box has a negative width and a negative height whose product is a positive area, inflating the union
        past the enclosing area and turning GIoU's penalty into a bonus (``+1.0``, a perfect match), while a singly
        inverted box produced ``-1.0`` from a zero union. Both now agree with a well-formed zero-area box.
        """
        boxes_b = np.array([[0.0, 0.0, 10.0, 10.0]])
        zero_area = np.array([[5.0, 5.0, 5.0, 5.0]])
        expected = GIoU().compute(zero_area, boxes_b)[0, 0]

        result = GIoU().compute(boxes_a, boxes_b)

        assert result.shape == (1, 1)
        assert result[0, 0] == pytest.approx(expected)
        assert result[0, 0] == pytest.approx(0.0)

    @pytest.mark.parametrize("metric", [IoU(), GIoU(), DIoU(), CIoU(), BIoU()])
    @pytest.mark.parametrize(
        "boxes_a",
        [
            pytest.param(np.array([[10.0, 0.0, 0.0, 10.0]]), id="inverted-x"),
            pytest.param(np.array([[0.0, 10.0, 10.0, 0.0]]), id="inverted-y"),
            pytest.param(np.array([[10.0, 10.0, 0.0, 0.0]]), id="inverted-both"),
        ],
    )
    def test_inverted_coords_never_score_as_a_positive_match(self, metric: BaseIoU, boxes_a: np.ndarray) -> None:
        """No variant may report a positive similarity for a malformed box, on any inversion pattern.

        ``BIoU`` is included because its buffer expands an inverted box further apart rather than closer together.
        """
        boxes_b = np.array([[0.0, 0.0, 10.0, 10.0]])

        result = metric.compute(boxes_a, boxes_b)

        assert np.isfinite(result).all(), "Inverted-coord box should not produce NaN/inf"
        assert result[0, 0] <= 0.0, "Inverted-coord box must not score as a positive match"

    def test_inverted_box_area_does_not_inflate_union(self) -> None:
        """A malformed box contributes zero area, so the union can never exceed the enclosing area."""
        boxes_a = np.array([[130.0, 160.0, 110.0, 120.0]])  # width -20, height -40
        boxes_b = np.array([[100.0, 100.0, 140.0, 180.0]])

        _, _, union, enclosing_area, _ = _compute_iou_and_enclosing(boxes_a, boxes_b)

        assert union[0, 0] <= enclosing_area[0, 0]


class TestVariantFromName:
    """Tests for variant_from_name() registry lookup."""

    @pytest.mark.parametrize(
        ("name", "expected_type"),
        [
            ("iou", IoU),
            ("giou", GIoU),
            ("diou", DIoU),
            ("ciou", CIoU),
            ("biou", BIoU),
        ],
    )
    def test_valid_names_return_correct_instance(self, name: str, expected_type: type) -> None:
        """Each lowercase variant name resolves to the right BaseIoU subclass."""
        result = variant_from_name(name)
        assert isinstance(result, expected_type)

    @pytest.mark.parametrize("name", ["IOU", "GIoU", "BIOU", "DiOU", "CIou"])
    def test_case_insensitive_lookup(self, name: str) -> None:
        """Lookup is case-insensitive — any casing resolves without error."""
        result = variant_from_name(name)
        assert isinstance(result, BaseIoU)

    @pytest.mark.parametrize("name", ["", "foo", "wiou", "iou2"])
    def test_invalid_name_raises_value_error(self, name: str) -> None:
        """Unknown names raise ValueError; repr(name) appears in the error message."""
        with pytest.raises(ValueError, match=repr(name)):
            variant_from_name(name)


@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("metric", [GIoU, DIoU, CIoU])
@pytest.mark.parametrize("left_sign", [pytest.param(-1, id="full-range"), pytest.param(1, id="farthest-center")])
def test_float_max_beside_wide_integers_does_not_raise(left_sign: int, metric: type[BaseIoU], swapped: bool) -> None:
    """A box at the end of the float64 range scores nan or a bounded value beside wide integers, as float64 would."""
    largest = np.finfo(np.float64).max
    integers = np.array([[2**53 + 1, 0, 2**53 + 2, 1]], dtype=np.int64)
    floats = np.array([[left_sign * largest, 0, largest, 1]])
    boxes1, boxes2 = (floats, integers) if swapped else (integers, floats)

    with np.errstate(over="ignore", invalid="ignore"):
        score = metric().compute(boxes1, boxes2)[0, 0]

    assert np.isnan(score) or -1 <= score <= 1


@pytest.mark.parametrize("swapped", [False, True])
def test_giou_preserves_finite_rounding_beside_overflow(swapped: bool) -> None:
    """Keep the enclosing width rounded to finite float64 max beside a true overflow."""
    largest = np.finfo(np.float64).max
    edge = 2**53 + 1
    integers = np.array([[-edge, 0, edge, 1]], dtype=np.int64)
    floats = np.array([[0, 0, largest, 0.25], [-largest, 0, largest, 0.25]])
    boxes1, boxes2 = (floats, integers) if swapped else (integers, floats)

    with np.errstate(over="ignore", invalid="ignore"):
        scores = GIoU().compute(boxes1, boxes2)

    assert scores[0, 0] == -0.75
