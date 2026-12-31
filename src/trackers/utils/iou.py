# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from abc import ABC, abstractmethod
from fractions import Fraction

import numpy as np
import supervision as sv

# Up to this corner magnitude ``m``, float32 areas, unions and squared distances stay finite: the largest sum of
# products is ``2 * (2 * m) ** 2 = 2**127``.
_FLOAT32_CORNER_LIMIT = 2.0**62
# Below this width or height the area of a float32 box is subnormal or zero.
_FLOAT32_EXTENT_FLOOR = 2.0**-62


class BaseIoU(ABC):
    """Abstract base for IoU similarity metrics used in tracker association.

    Subclasses implement a specific Intersection over Union variant
    (e.g. standard IoU, GIoU, DIoU, CIoU, BIoU) that computes a pairwise
    similarity matrix between two sets of bounding boxes.

    The resulting matrix is used as a cost/similarity signal in the
    Hungarian algorithm during the data association step.

    Examples:
        Subclass BaseIoU to create a custom metric::

            class MyIoU(BaseIoU):
                def _compute(
                    self, boxes_1: np.ndarray, boxes_2: np.ndarray
                ) -> np.ndarray:
                    return np.ones((len(boxes_1), len(boxes_2)))

            metric = MyIoU()
            matrix = metric.compute(np.array([[0, 0, 10, 10]]), np.array([[5, 5, 15, 15]]))

    Note:
        Subclasses must override :meth:`_compute`, **not** :meth:`compute`.
        Overriding ``compute`` directly bypasses the empty-input guard which
        returns a zero matrix when either input has zero rows.
    """

    def compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        """Compute pairwise similarity between two sets of bounding boxes.

        Handles the empty-input edge case (returns a correctly-shaped zero
        matrix) and delegates to subclass `_compute` method for the actual math.

        Args:
            boxes_1: ``(N, 4)`` array of boxes in ``[x1, y1, x2, y2]`` format.
            boxes_2: ``(M, 4)`` array of boxes in ``[x1, y1, x2, y2]`` format.

        Returns:
            ``(N, M)`` similarity matrix where entry ``(i, j)`` is the
            similarity between ``boxes_1[i]`` and ``boxes_2[j]``.

        Note:
            Input boxes are expected to be well-formed (``x1 <= x2`` and
            ``y1 <= y2``). Shape and ordering are not validated, and malformed
            input is still only partially defended. Box extents are clamped at
            zero when computing area, which affects :class:`GIoU` alone: it no
            longer returns a score above ``0`` for a malformed box, where it
            previously ran far outside its documented ``[-1, 1]`` range.
            :class:`IoU` and :class:`BIoU` are unaffected because they do not
            use this helper; :class:`DIoU` and :class:`CIoU` are unaffected
            because a malformed axis already forces the intersection to zero,
            and both remain unbounded below on such input -- the enclosing box
            is built from ``min``/``max`` of the corners, so an inverted box
            makes it stop enclosing the pair and the distance normaliser
            collapses. A malformed box may also still rank above a well-formed
            but distant pair. Callers should reject malformed boxes rather than
            rely on any of this.

            A score is not meaningful once an area, a union or a squared distance
            overflows float64, as for squares about 1e154 px wide. The built-in
            metrics avoid the lower float32 limit for float32 boxes.
        """
        if not np.isfinite(boxes_1).all():
            raise ValueError("boxes_1 contains non-finite values (NaN or inf)")
        if not np.isfinite(boxes_2).all():
            raise ValueError("boxes_2 contains non-finite values (NaN or inf)")
        if len(boxes_1) == 0 or len(boxes_2) == 0:
            return np.zeros((len(boxes_1), len(boxes_2)), dtype=np.float64)
        return self._compute(boxes_1, boxes_2)

    @abstractmethod
    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        """Subclass hook — compute similarity for non-empty inputs.

        Args:
            boxes_1: ``(N, 4)`` array of boxes in ``[x1, y1, x2, y2]`` format.
                Guaranteed ``N > 0``.
            boxes_2: ``(M, 4)`` array of boxes in ``[x1, y1, x2, y2]`` format.
                Guaranteed ``M > 0``.

        Returns:
            ``(N, M)`` similarity matrix.
        """

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Normalize similarity values for score fusion in BoT-SORT association.

        By default returns the matrix unchanged. Signed variants (GIoU, DIoU,
        CIoU) override this to shift their scores into ``[0, 1]`` via
        ``(matrix + 1) / 2`` (clamped) so that scores are monotonically mapped
        within ``[-1, 1]`` and saturated to ``0`` below ``-1``. For well-formed
        boxes the clamp is a no-op for GIoU and DIoU (floor exactly ``-1``) and
        active for CIoU, whose aspect-ratio penalty can push raw scores below
        ``-1``. On malformed boxes the clamp is load-bearing for DIoU and CIoU
        too; see :meth:`BaseIoU.compute`.

        Args:
            similarity_matrix: ``(N, M)`` similarity matrix from :meth:`compute`.

        Returns:
            ``(N, M)`` matrix suitable for element-wise multiplication with
            detection confidence scores.
        """
        return similarity_matrix


class IoU(BaseIoU):
    """Standard Intersection over Union.

    Computes the ratio of the intersection area to the union area for
    every pair of boxes. Values range from 0 (no overlap) to 1 (perfect
    overlap). This is the classic metric used in SORT.

    Examples:
        >>> import numpy as np
        >>> metric = IoU()
        >>> boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
        >>> boxes_b = np.array([[5.0, 5.0, 15.0, 15.0]])
        >>> metric.compute(boxes_a, boxes_b)
        array([[0.14285715]], dtype=float32)
    """

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:

        return sv.box_iou_batch(boxes_1, boxes_2)


class BIoU(BaseIoU):
    """Buffered Intersection over Union.

    Computes IoU after expanding each box by a configurable relative margin
    around its center:

    - ``x1' = x1 - r * w``
    - ``y1' = y1 - r * h``
    - ``x2' = x2 + r * w``
    - ``y2' = y2 + r * h``

    where ``w = x2 - x1``, ``h = y2 - y1``, and ``r`` is ``buffer_ratio``.

    In practice, this makes association more tolerant to small localization
    gaps while preserving familiar IoU behavior. Setting
    ``buffer_ratio=0`` recovers standard IoU exactly.

    Reference: https://arxiv.org/pdf/2211.14317

    Examples:
        Buffer expands boxes before computing IoU — useful when detections
        are slightly outside the track's predicted region::

            >>> import numpy as np
            >>> metric = BIoU(buffer_ratio=0.1)
            >>> boxes_a = np.array([[0.0, 0.0, 10.0, 10.0]])
            >>> boxes_b = np.array([[11.0, 0.0, 21.0, 10.0]])
            >>> float(metric.compute(boxes_a, boxes_b)[0, 0]) > 0
            True
    """

    def __init__(self, buffer_ratio: float = 0.1) -> None:
        """Initialise BIoU with a configurable buffer ratio.

        Args:
            buffer_ratio: Non-negative relative margin to expand each box
                before computing IoU. ``0`` recovers standard IoU exactly;
                larger values tolerate wider localization gaps.

        Raises:
            ValueError: If ``buffer_ratio`` is negative.
        """
        if buffer_ratio < 0:
            raise ValueError(f"buffer_ratio must be non-negative, got {buffer_ratio}")
        self.buffer_ratio = buffer_ratio

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        if self.buffer_ratio == 0:
            return sv.box_iou_batch(boxes_1, boxes_2)

        boxes_1_b = boxes_1.astype(np.float64, copy=True)
        boxes_2_b = boxes_2.astype(np.float64, copy=True)

        w1 = boxes_1_b[:, 2] - boxes_1_b[:, 0]
        h1 = boxes_1_b[:, 3] - boxes_1_b[:, 1]
        w2 = boxes_2_b[:, 2] - boxes_2_b[:, 0]
        h2 = boxes_2_b[:, 3] - boxes_2_b[:, 1]

        r = self.buffer_ratio
        boxes_1_b[:, 0] -= r * w1
        boxes_1_b[:, 1] -= r * h1
        boxes_1_b[:, 2] += r * w1
        boxes_1_b[:, 3] += r * h1

        boxes_2_b[:, 0] -= r * w2
        boxes_2_b[:, 1] -= r * h2
        boxes_2_b[:, 2] += r * w2
        boxes_2_b[:, 3] += r * h2

        return sv.box_iou_batch(boxes_1_b, boxes_2_b)


def _promote_boxes(boxes: np.ndarray) -> np.ndarray:
    """Widen before subtracting corners, multiplying areas or squaring distances."""
    if boxes.dtype.type is np.float16:
        return boxes.astype(np.float32)
    if np.issubdtype(boxes.dtype, np.integer):
        return boxes.astype(np.float64)
    return boxes


def _needs_exact_coordinates(boxes: np.ndarray) -> bool:
    """Check whether integer coordinates or twice their centers may round in float64."""
    limit = 2**52
    if boxes.dtype.kind == "O":
        return any(isinstance(value, (int, np.integer)) and abs(int(value)) > limit for value in boxes.flat)
    return (
        boxes.dtype.kind in "iu"
        and boxes.dtype.itemsize >= 8
        and (int(boxes.min()) < -limit or int(boxes.max()) > limit)
    )


def _exact_coordinates(boxes: np.ndarray) -> np.ndarray:
    """Keep integer and mixed floating coordinates exact until their differences are known."""
    objects = boxes.astype(object)
    if boxes.dtype.kind in "iu":
        return objects
    # An object array can hold floats beside integers, so it is converted value by value too.
    values = map(_exact_value, objects.flat)
    return np.fromiter(values, dtype=object, count=objects.size).reshape(objects.shape)


def _exact_value(value: object) -> object:
    """Keep NumPy integers and finite floating coordinates exact in object arithmetic."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)) and np.isfinite(value):
        numerator, denominator = value.as_integer_ratio()
        # Pairwise arithmetic on fractions is far slower than on integers, so only fractional values pay for it.
        return numerator if denominator == 1 else Fraction(numerator, denominator)
    return value


def _round_to_float64(values: np.ndarray) -> np.ndarray:
    """Round each exact value to float64 and use signed infinity on conversion overflow."""
    try:
        return values.astype(np.float64)
    except OverflowError:
        # A value slightly above the largest float can still round to it. Only saturate values whose cast raises.
        rounded = np.empty(values.shape, dtype=np.float64)
        for index, value in enumerate(values.flat):
            try:
                rounded.flat[index] = float(value)
            except OverflowError:
                rounded.flat[index] = np.inf if value > 0 else -np.inf
        return rounded


def _float32_safe(boxes: np.ndarray) -> np.ndarray:
    """Return which boxes have areas that float32 can hold: no huge corner and no tiny positive side."""
    boxes = boxes.astype(np.float64)
    sides = np.abs(boxes[:, 2:4] - boxes[:, :2])
    tiny = (sides > 0) & (sides < _FLOAT32_EXTENT_FLOOR)
    return (np.abs(boxes).max(axis=1) <= _FLOAT32_CORNER_LIMIT) & ~tiny.any(axis=1)


def _prepare_signed_boxes(boxes_1: np.ndarray, boxes_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Widen ordinary boxes to one shared type and preserve exact coordinates for large integers."""
    if _needs_exact_coordinates(boxes_1) or _needs_exact_coordinates(boxes_2):
        dtype = np.result_type(boxes_1, boxes_2)
        # Keep a wider floating operand when it can represent every integer corner.
        if dtype == np.longdouble and np.finfo(dtype).nmant >= 63:
            return boxes_1.astype(dtype, copy=False), boxes_2.astype(dtype, copy=False)
        return _exact_coordinates(boxes_1), _exact_coordinates(boxes_2)
    boxes_1, boxes_2 = _promote_boxes(boxes_1), _promote_boxes(boxes_2)
    # Areas rounded in a narrower type than the intersection can make the union too small and push IoU above 1.
    dtype = np.result_type(boxes_1, boxes_2)
    if dtype.type is np.float32 and any(
        np.abs(boxes).max(initial=0) > _FLOAT32_CORNER_LIMIT for boxes in (boxes_1, boxes_2)
    ):
        dtype = np.dtype(np.float64)
    return boxes_1.astype(dtype, copy=False), boxes_2.astype(dtype, copy=False)


def _coordinate_difference(right: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Subtract before converting exact coordinates to the working floating type."""
    difference = right - left
    return _round_to_float64(difference) if difference.dtype.kind == "O" else difference


def _add_with_error(left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Add floating arrays of one type and return the sum with the rounding error it lost (Knuth's TwoSum)."""
    total = left + right
    right_part = total - left
    left_part = total - right_part
    return total, (left - left_part) + (right - right_part)


def _center_displacement(corners_1: np.ndarray, corners_2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Measure ``(dx, dy)`` from the centers of ``corners_1`` to the centers of ``corners_2``.

    Both inputs come from :func:`_prepare_signed_boxes`, hold ``x1, y1, x2, y2`` along the first axis and broadcast over
    the remaining ones.
    """
    if corners_1.dtype.kind == "O":
        difference = corners_2 - corners_1
        dx, dy = _round_to_float64((difference[:2] + difference[2:]) / 2)
        return dx, dy
    # Opposing corner differences of a large size change cancel down to a small center motion, so add back what each
    # step rounded away. Halve the corners first, so no step overflows unless the displacement itself does.
    # C order keeps each pairwise matrix contiguous although the coordinate axis comes first.
    half_1, half_2 = np.divide(corners_1, 2, order="C"), np.divide(corners_2, 2, order="C")
    difference, error = _add_with_error(half_2, -half_1)
    total, total_error = _add_with_error(difference[:2], difference[2:])
    dx, dy = total + (error[:2] + error[2:] + total_error)
    return dx, dy


def _center_distance_squared(boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
    """Measure squared pairwise center distance while retaining small coordinate differences."""
    dx, dy = _center_displacement(boxes_1.T[:, :, np.newaxis], boxes_2.T[:, np.newaxis])
    return dx * dx + dy * dy


def _compute_iou_and_enclosing(
    boxes_1: np.ndarray, boxes_2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared geometry used by GIoU, DIoU, CIoU and other variants.

    Args:
        boxes_1: ``(N, 4)`` array in ``[x1, y1, x2, y2]`` format.
        boxes_2: ``(M, 4)`` array in ``[x1, y1, x2, y2]`` format.

    Returns:
        Tuple of ``(iou, intersection, union, enclosing_area, enclosing_diagonal_sq)``
        each with shape ``(N, M)``.
    """
    # Intersection
    inter_x1 = np.maximum(boxes_1[:, np.newaxis, 0], boxes_2[np.newaxis, :, 0])
    inter_y1 = np.maximum(boxes_1[:, np.newaxis, 1], boxes_2[np.newaxis, :, 1])
    inter_x2 = np.minimum(boxes_1[:, np.newaxis, 2], boxes_2[np.newaxis, :, 2])
    inter_y2 = np.minimum(boxes_1[:, np.newaxis, 3], boxes_2[np.newaxis, :, 3])
    inter_w = np.maximum(_coordinate_difference(inter_x2, inter_x1), 0)
    inter_h = np.maximum(_coordinate_difference(inter_y2, inter_y1), 0)
    intersection = inter_w * inter_h

    # Areas and union. Extents are clamped at zero exactly as the intersection is
    # above. A box inverted on BOTH axes (``x2 < x1`` and ``y2 < y1``) has a negative
    # width and a negative height whose product is a spuriously positive area; that
    # inflates ``union`` past ``enclosing_area`` and flips GIoU's
    # ``(enclosing - union) / enclosing`` penalty into a bonus. A box inverted on one
    # axis instead yields a negative area that deflates the union. Clamping removes
    # both, and is a no-op for well-formed boxes.
    width_1 = np.maximum(_coordinate_difference(boxes_1[:, 2], boxes_1[:, 0]), 0)
    height_1 = np.maximum(_coordinate_difference(boxes_1[:, 3], boxes_1[:, 1]), 0)
    width_2 = np.maximum(_coordinate_difference(boxes_2[:, 2], boxes_2[:, 0]), 0)
    height_2 = np.maximum(_coordinate_difference(boxes_2[:, 3], boxes_2[:, 1]), 0)
    area_1 = width_1 * height_1
    area_2 = width_2 * height_2
    union = area_1[:, np.newaxis] + area_2[np.newaxis, :] - intersection

    iou = np.divide(
        intersection,
        union,
        out=np.zeros(intersection.shape, dtype=np.float64),
        where=union > 0,
    )

    # Smallest enclosing box C
    enc_x1 = np.minimum(boxes_1[:, np.newaxis, 0], boxes_2[np.newaxis, :, 0])
    enc_y1 = np.minimum(boxes_1[:, np.newaxis, 1], boxes_2[np.newaxis, :, 1])
    enc_x2 = np.maximum(boxes_1[:, np.newaxis, 2], boxes_2[np.newaxis, :, 2])
    enc_y2 = np.maximum(boxes_1[:, np.newaxis, 3], boxes_2[np.newaxis, :, 3])

    enc_w = _coordinate_difference(enc_x2, enc_x1)
    enc_h = _coordinate_difference(enc_y2, enc_y1)
    enclosing_area = enc_w * enc_h
    enclosing_diagonal_sq = enc_w**2 + enc_h**2

    return iou, intersection, union, enclosing_area, enclosing_diagonal_sq


def _shift_signed_to_unit_range(similarity_matrix: np.ndarray) -> np.ndarray:
    """Map a signed similarity matrix into ``[0, 1]`` for score fusion.

    Shifts ``[-1, 1]`` to ``[0, 1]`` via ``(matrix + 1) / 2`` and clamps the
    result. For well-formed boxes GIoU and DIoU bottom out at exactly ``-1``, so
    the clamp is a no-op for them. CIoU subtracts a nonnegative aspect-ratio
    penalty from DIoU, so it can fall below ``-1`` (its infimum over well-formed
    input is around ``-1.5``); without the clamp, those pairs would produce
    **negative** fused similarities, breaking the ``[0, 1]`` contract relied on
    by BoT-SORT score fusion. Malformed boxes break these floors for DIoU and
    CIoU as well, so the clamp is load-bearing on that path; see
    :meth:`BaseIoU.compute`.

    Args:
        similarity_matrix: ``(N, M)`` signed similarity matrix.

    Returns:
        ``(N, M)`` matrix in ``[0, 1]``.
    """
    return np.clip((similarity_matrix + 1.0) / 2.0, 0.0, 1.0)


class _SignedIoU(BaseIoU):
    """Shared base of the signed variants, which computes the score of a pair from its own two boxes only."""

    def _compute(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        if all(boxes.dtype.type in (np.float16, np.float32) for boxes in (boxes_1, boxes_2)):
            safe_1, safe_2 = _float32_safe(boxes_1), _float32_safe(boxes_2)
            if not (safe_1.all() and safe_2.all()):
                # A pair with a box that float32 cannot measure is scored in float64. Every other pair keeps float32,
                # so no score depends on which other boxes are in the batch.
                scores = self._score(*_prepare_signed_boxes(boxes_1.astype(np.float64), boxes_2.astype(np.float64)))
                if safe_1.any() and safe_2.any():
                    safe_pairs = np.ix_(safe_1, safe_2)
                    scores[safe_pairs] = self._score(*_prepare_signed_boxes(boxes_1[safe_1], boxes_2[safe_2]))
                return scores
        return self._score(*_prepare_signed_boxes(boxes_1, boxes_2))

    @abstractmethod
    def _score(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        """Subclass hook — score boxes that :func:`_prepare_signed_boxes` returned.

        Args:
            boxes_1: ``(N, 4)`` array of boxes in ``[x1, y1, x2, y2]`` format.
            boxes_2: ``(M, 4)`` array of boxes in ``[x1, y1, x2, y2]`` format.

        Returns:
            ``(N, M)`` similarity matrix.
        """


class GIoU(_SignedIoU):
    """Generalized Intersection over Union (Rezatofighi et al., 2019).

    Extends standard IoU by penalizing the empty area within the smallest
    enclosing box that is not covered by either box. This provides a
    meaningful gradient even when the two boxes do not overlap.

    ``GIoU = IoU - |C \\ (A U B)| / |C|``

    Values are in ``[-1, 1]``: near -1 for far-apart boxes, 1 for perfect overlap.

    Reference: https://arxiv.org/abs/1902.09630

    Examples:
        GIoU is negative for non-overlapping boxes, providing gradient signal
        unavailable from standard IoU::

            >>> import numpy as np
            >>> metric = GIoU()
            >>> boxes_a = np.array([[0.0, 0.0, 1.0, 1.0]])
            >>> boxes_b = np.array([[5.0, 5.0, 6.0, 6.0]])
            >>> float(metric.compute(boxes_a, boxes_b)[0, 0]) < 0
            True
    """

    def _score(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        iou, _, union, enclosing_area, _ = _compute_iou_and_enclosing(boxes_1, boxes_2)

        penalty = np.divide(
            enclosing_area - union,
            enclosing_area,
            out=np.zeros(enclosing_area.shape, dtype=np.float64),
            where=enclosing_area > 0,
        )

        return iou - penalty

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Shift ``[-1, 1]`` GIoU scores into ``[0, 1]`` for BoT-SORT fusion."""
        return _shift_signed_to_unit_range(similarity_matrix)


class DIoU(_SignedIoU):
    """Distance Intersection over Union (Zheng et al., 2019).

    Extends IoU by penalizing the normalized Euclidean distance between
    bounding-box centers, using the diagonal length of the smallest
    enclosing rectangle as the scale. This yields a smooth signal when
    boxes overlap or are separated and aligns with how many detectors
    localize objects (center-based error).

    ``DIoU = IoU - d^2 / (c^2 + epsilon)``

    where `d` is the center-to-center distance, `c` is the enclosing
    diagonal, and ``\\epsilon`` avoids division by zero (same convention as
    :func:`torchvision.ops.distance_box_iou`).

    Because the penalty is nonnegative, ``DIoU ≤ IoU`` for every pair.
    Values typically lie in ``[-1, 1]`` for well-formed boxes.

    ``epsilon`` is ``1e-7`` in squared coordinate units. It is negligible for pixel
    coordinates, but it shrinks the penalty of :class:`DIoU` and :class:`CIoU` when the
    enclosing diagonal is below about ``1e-2``, as very small normalized boxes can be.

    Reference: https://arxiv.org/abs/1911.08287

    Examples:
        DIoU penalizes center distance, so concentric boxes score their plain IoU::

            >>> import numpy as np
            >>> metric = DIoU()
            >>> boxes_a = np.array([[0.0, 0.0, 4.0, 4.0]])
            >>> boxes_b = np.array([[1.0, 1.0, 3.0, 3.0]])
            >>> float(metric.compute(boxes_a, boxes_b)[0, 0])
            0.25
    """

    _EPS = 1e-7

    def _score(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        iou, _, _, _, enclosing_diagonal_sq = _compute_iou_and_enclosing(boxes_1, boxes_2)

        center_dist_sq = _center_distance_squared(boxes_1, boxes_2)

        denom = enclosing_diagonal_sq + self._EPS
        return iou - center_dist_sq / denom

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Shift ``[-1, 1]`` DIoU scores into ``[0, 1]`` for BoT-SORT fusion."""
        return _shift_signed_to_unit_range(similarity_matrix)


class CIoU(_SignedIoU):
    """Complete Intersection over Union (Zheng et al., 2019).

    Builds on **DIoU** by adding a penalty for mismatched aspect ratio between
    boxes (via a term ``v`` on the difference of box arctan aspect ratios).
    The trade-off is weighted by ``\\alpha`` that depends on IoU and ``v``,
    matching :func:`torchvision.ops.complete_box_iou`.

    ``CIoU = DIoU - alpha * v``, with
    ``alpha = v / (1 - IoU + v + epsilon)``.

    So **CIoU ≤ DIoU ≤ IoU** when widths and heights are positive. Raw scores
    match :func:`torchvision.ops.complete_box_iou` exactly, with an upper bound
    of ``1``; for well-formed boxes GIoU and DIoU bottom out at ``-1`` while the
    aspect-ratio penalty can drive CIoU below it (down to roughly ``-1.5``).
    Malformed boxes break the DIoU and CIoU floors as well; see
    :meth:`BaseIoU.compute`. See :meth:`normalize_for_fusion`, which clamps
    after shifting into ``[0, 1]``.

    Reference: https://arxiv.org/abs/1911.08287

    Examples:
        CIoU adds an aspect-ratio penalty to DIoU, so CIoU <= DIoU::

            >>> import numpy as np
            >>> metric_d = DIoU()
            >>> metric_c = CIoU()
            >>> boxes_a = np.array([[0.0, 0.0, 10.0, 5.0]])
            >>> boxes_b = np.array([[8.0, 3.0, 15.0, 8.0]])
            >>> lhs = float(metric_c.compute(boxes_a, boxes_b)[0, 0])
            >>> rhs = float(metric_d.compute(boxes_a, boxes_b)[0, 0]) + 1e-6
            >>> lhs <= rhs
            True
    """

    _EPS = 1e-7

    def _score(self, boxes_1: np.ndarray, boxes_2: np.ndarray) -> np.ndarray:
        iou, _, _, _, enclosing_diagonal_sq = _compute_iou_and_enclosing(boxes_1, boxes_2)

        center_dist_sq = _center_distance_squared(boxes_1, boxes_2)

        denom = enclosing_diagonal_sq + self._EPS
        diou = iou - center_dist_sq / denom

        w1 = _coordinate_difference(boxes_1[:, 2], boxes_1[:, 0])
        h1 = _coordinate_difference(boxes_1[:, 3], boxes_1[:, 1])
        w2 = _coordinate_difference(boxes_2[:, 2], boxes_2[:, 0])
        h2 = _coordinate_difference(boxes_2[:, 3], boxes_2[:, 1])

        w_pred = w1[:, np.newaxis]
        h_pred = h1[:, np.newaxis]
        w_gt = w2[np.newaxis, :]
        h_gt = h2[np.newaxis, :]

        safe_h_pred = np.maximum(h_pred, self._EPS)
        safe_h_gt = np.maximum(h_gt, self._EPS)

        aspect_ratio_term = (4.0 / (np.pi**2)) * (np.arctan(w_pred / safe_h_pred) - np.arctan(w_gt / safe_h_gt)) ** 2
        alpha = np.divide(
            aspect_ratio_term,
            1.0 - iou + aspect_ratio_term,
            out=np.zeros_like(aspect_ratio_term),
            where=(1.0 - iou + aspect_ratio_term) > 0,
        )
        return diou - alpha * aspect_ratio_term

    def normalize_for_fusion(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Shift and clamp CIoU scores into ``[0, 1]`` for BoT-SORT fusion.

        CIoU can fall below ``-1`` (see class docstring), so the clamp inside :func:`_shift_signed_to_unit_range` is
        non-trivial here.
        """
        return _shift_signed_to_unit_range(similarity_matrix)


_VARIANTS: dict[str, type[BaseIoU]] = {
    "iou": IoU,
    "giou": GIoU,
    "diou": DIoU,
    "ciou": CIoU,
    "biou": BIoU,
}


def variant_from_name(name: str) -> BaseIoU:
    """Resolve a variant name (case-insensitive) to a default-constructed instance.

    Args:
        name: One of ``iou``, ``giou``, ``diou``, ``ciou``, ``biou``
            (case-insensitive).

    Returns:
        A default-constructed instance of the matching :class:`BaseIoU` subclass.

    Raises:
        ValueError: If ``name`` does not match any known variant.

    Examples:
        >>> isinstance(variant_from_name("giou"), GIoU)
        True
        >>> isinstance(variant_from_name("BIOU"), BIoU)
        True
    """
    try:
        return _VARIANTS[name.lower()]()
    except KeyError as exc:
        raise ValueError(f"Unknown IoU variant {name!r}. Valid: {sorted(_VARIANTS)}") from exc
