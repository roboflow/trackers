# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Adapted from TrackEval (https://github.com/JonathonLuiten/TrackEval)
# Copyright (c) Jonathon Luiten. All Rights Reserved.
# Licensed under the MIT License [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Literal

import numpy as np

from trackers.eval.constants import EPS
from trackers.utils.iou import _exact_coordinates, _needs_exact_coordinates, _round_to_float64

BoxFormat = Literal["xyxy", "xywh"]


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert boxes from xywh format to xyxy format.

    Args:
        boxes: Array of shape `(N, 4)` in xywh format `(x, y, width, height)`.

    Returns:
        Array of shape `(N, 4)` in xyxy format `(x0, y0, x1, y1)`.
    """
    # Widen narrow coordinates before addition; 64-bit inputs keep their type.
    if boxes.dtype.kind == "O":
        # An object array can hold narrow NumPy numbers beside exact ones such as fractions, which must stay exact.
        values = [value.item() if isinstance(value, np.generic) else value for value in boxes.flat]
        boxes = np.fromiter(values, dtype=object, count=boxes.size).reshape(boxes.shape)
    else:
        boxes = boxes.astype(np.float64 if boxes.dtype.itemsize < 8 else boxes.dtype, copy=True)
    boxes[:, 2] = boxes[:, 0] + boxes[:, 2]
    boxes[:, 3] = boxes[:, 1] + boxes[:, 3]
    return boxes


def _finite_rows(boxes: np.ndarray) -> np.ndarray:
    """Return which boxes hold finite coordinates only; NaN and inf have no exact value."""
    if boxes.dtype.kind == "O":
        # Object rows can contain wide integers. Inspect their floating coordinates without narrowing the row.
        finite = (
            all(np.isfinite(value) for value in row if isinstance(value, (float, np.floating))) for row in boxes[:, :4]
        )
        return np.fromiter(finite, dtype=bool, count=len(boxes))
    if boxes.dtype.kind != "f":
        return np.ones(len(boxes), dtype=bool)
    return np.isfinite(boxes[:, :4]).all(axis=1)


def _to_corners(boxes: np.ndarray, box_format: BoxFormat, *, exact: bool) -> np.ndarray:
    """Return xyxy corners in float64 or as the exact values given.

    Args:
        boxes: Array of shape `(N, 4)` or wider, in `box_format`.
        box_format: Either `"xyxy"` or `"xywh"`.
        exact: Whether to keep every value exact. Both sets of boxes need the same setting: arithmetic
            between an exact integer and a float rounds the integer.

    Returns:
        float64 corners, or Python integers and fractions if `exact`.
    """
    if not exact:
        if box_format == "xywh":
            boxes = _xywh_to_xyxy(boxes)
        return np.asarray(boxes, dtype=np.float64)

    corners = _exact_coordinates(boxes[:, :4])
    if box_format == "xywh":
        corners[:, 2:] += corners[:, :2]
    return corners


def box_iou(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    box_format: BoxFormat = "xyxy",
) -> np.ndarray:
    """Calculate the IoU (Intersection over Union) between two sets of boxes.
    Compute pairwise IoU between all boxes in boxes1 and boxes2, returning a
    matrix of shape `(N, M)` where N is the number of boxes in boxes1 and M is
    the number of boxes in boxes2.

    Args:
        boxes1: First set of boxes with shape `(N, 4)`.
        boxes2: Second set of boxes with shape `(M, 4)`.
        box_format: Format of the input boxes. Either `"xyxy"` for
            `(x0, y0, x1, y1)` or `"xywh"` for `(x, y, width, height)`.
            Defaults to `"xyxy"`.

    Returns:
        IoU matrix of shape `(N, M)` where element `[i, j]` is the IoU between
        `boxes1[i]` and `boxes2[j]`. Values are in range `[0, 1]`.

    Raises:
        ValueError: If box_format is not `"xyxy"` or `"xywh"`, or if the two box
            arrays disagree on column count or have fewer than 4 columns.

    Note:
        Floating-point boxes are measured in float64. The result is not meaningful once an area or the union of two
        boxes overflows, as for squares about 1e154 px wide. An `"xywh"` box loses its width when that is less than
        half the float64 spacing at its position, which is 1 px at `2**52`, and then does not overlap itself.

    Examples:
        >>> import numpy as np
        >>> from trackers.eval import box_iou
        >>>
        >>> boxes1 = np.array([
        ...     [0,   0, 10, 10],
        ...     [20, 20, 30, 30],
        ...     [5,   5, 15, 15],
        ... ])
        >>> boxes2 = np.array([
        ...     [5,   5, 15, 15],
        ...     [0,   0, 10, 10],
        ... ])
        >>>
        >>> box_iou(boxes1, boxes2, box_format="xyxy")
        array([[0.14285714, 1.        ],
               [0.        , 0.        ],
               [1.        , 0.14285714]])
    """
    return _calculate_box_ious(boxes1, boxes2, box_format=box_format, do_ioa=False)


def box_ioa(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    box_format: BoxFormat = "xyxy",
) -> np.ndarray:
    """Calculate the IoA (Intersection over Area) between two sets of boxes.
    IoA is calculated as intersection divided by the area of boxes1. This is
    commonly used to determine if detections fall within crowd ignore regions.

    Args:
        boxes1: First set of boxes with shape `(N, 4)`. The area of these boxes
            is used as the denominator.
        boxes2: Second set of boxes with shape `(M, 4)`.
        box_format: Format of the input boxes. Either `"xyxy"` for
            `(x0, y0, x1, y1)` or `"xywh"` for `(x, y, width, height)`.
            Defaults to `"xyxy"`.

    Returns:
        IoA matrix of shape `(N, M)` where element `[i, j]` is the IoA between
        `boxes1[i]` and `boxes2[j]`. Values are in range `[0, 1]`.

    Raises:
        ValueError: If box_format is not `"xyxy"` or `"xywh"`, or if the two box
            arrays disagree on column count or have fewer than 4 columns.

    Note:
        Floating-point boxes are measured in float64. The result is not meaningful once an area or the union of two
        boxes overflows, as for squares about 1e154 px wide. An `"xywh"` box loses its width when that is less than
        half the float64 spacing at its position, which is 1 px at `2**52`, and then does not overlap itself.

    Examples:
        >>> import numpy as np
        >>> from trackers.eval import box_ioa
        >>>
        >>> boxes1 = np.array([
        ...     [5,  5, 15, 15],
        ...     [0,  0, 10, 10],
        ... ])
        >>> boxes2 = np.array([
        ...     [0,  0, 20, 20],
        ...     [5,  0, 15, 10],
        ... ])
        >>>
        >>> box_ioa(boxes1, boxes2, box_format="xyxy")
        array([[1. , 0.5],
               [1. , 0.5]])
    """
    return _calculate_box_ious(boxes1, boxes2, box_format=box_format, do_ioa=True)


def _calculate_box_ious(
    boxes1: np.ndarray,
    boxes2: np.ndarray,
    box_format: BoxFormat = "xyxy",
    do_ioa: bool = False,
) -> np.ndarray:
    """Calculate IoU or IoA between two sets of boxes.

    Args:
        boxes1: First set of boxes with shape `(N, 4)`.
        boxes2: Second set of boxes with shape `(M, 4)`.
        box_format: Format of the input boxes. Either `"xyxy"` or `"xywh"`.
        do_ioa: If `True`, calculate IoA (intersection over area of boxes1).
            If `False`, calculate IoU (intersection over union).

    Returns:
        IoU/IoA matrix of shape `(N, M)`.

    Raises:
        ValueError: If box_format is not `"xyxy"` or `"xywh"`, or if the two box
            arrays disagree on column count or have fewer than 4 columns.
    """
    # Handle empty input arrays
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float64)

    # Column counts must agree and cover at least xyxy: broadcasting all four
    # coordinate planes enforced this implicitly, but indexing only columns 0-3
    # would silently accept ragged input. Extra columns (e.g. a trailing score
    # kept alongside the box) stay allowed, as they were before.
    columns1, columns2 = boxes1.shape[-1], boxes2.shape[-1]
    if columns1 != columns2 or columns1 < 4:
        raise ValueError(
            f"boxes1 and boxes2 must have matching trailing dimensions of at least 4, got {columns1} and {columns2}"
        )

    if box_format not in ("xyxy", "xywh"):
        raise ValueError(f"box_format must be 'xyxy' or 'xywh', got '{box_format}'")
    needs_exact = any(_needs_exact_coordinates(boxes[:, :4]) for boxes in (boxes1, boxes2))
    if not needs_exact:
        return _float64_overlaps(boxes1, boxes2, do_ioa, box_format)
    finite1, finite2 = _finite_rows(boxes1), _finite_rows(boxes2)
    if not (finite1.all() and finite2.all()):
        # Only the pairs of a NaN or inf box are left in float64; every other pair keeps its exact score.
        # Object coordinates beyond float64 range must saturate before approximate arithmetic can run.
        approximate1 = _round_to_float64(boxes1[:, :4]) if boxes1.dtype.kind == "O" else boxes1
        approximate2 = _round_to_float64(boxes2[:, :4]) if boxes2.dtype.kind == "O" else boxes2
        overlaps = _float64_overlaps(approximate1, approximate2, do_ioa, box_format)
        if finite1.any() and finite2.any():
            finite_pairs = np.ix_(finite1, finite2)
            overlaps[finite_pairs] = _calculate_box_ious(
                boxes1[finite1], boxes2[finite2], box_format=box_format, do_ioa=do_ioa
            )
        return overlaps
    boxes1 = _to_corners(boxes1, box_format, exact=True)
    boxes2 = _to_corners(boxes2, box_format, exact=True)
    return _corner_overlaps(boxes1, boxes2, do_ioa)


def _float64_overlaps(boxes1: np.ndarray, boxes2: np.ndarray, do_ioa: bool, box_format: BoxFormat) -> np.ndarray:
    """Compute the IoU or IoA matrix with every corner in float64."""
    corners1 = _to_corners(boxes1, box_format, exact=False)
    corners2 = _to_corners(boxes2, box_format, exact=False)
    return _corner_overlaps(corners1, corners2, do_ioa)


def _corner_overlaps(boxes1: np.ndarray, boxes2: np.ndarray, do_ioa: bool) -> np.ndarray:
    """Compute the IoU or IoA matrix of xyxy corners as `_to_corners` returns them.

    Args:
        boxes1: Array of shape `(N, 4)` or wider in xyxy format.
        boxes2: Array of shape `(M, 4)` or wider in xyxy format, exact if `boxes1` is.
        do_ioa: Whether to divide by the area of `boxes1` instead of the union.

    Returns:
        float64 IoU or IoA matrix of shape `(N, M)`.
    """
    # Exact corners stay exact up to the final ratio, which is the only value rounded to float64.
    # xyxy layout: columns 0, 1, 2, 3 = x0, y0, x1, y1
    # Calculate intersection dimensions by broadcasting each coordinate plane
    # directly, without full (N, M, 4) arrays
    intersection_width = np.maximum(
        np.minimum(boxes1[:, np.newaxis, 2], boxes2[np.newaxis, :, 2])
        - np.maximum(boxes1[:, np.newaxis, 0], boxes2[np.newaxis, :, 0]),
        0,
    )
    intersection_height = np.maximum(
        np.minimum(boxes1[:, np.newaxis, 3], boxes2[np.newaxis, :, 3])
        - np.maximum(boxes1[:, np.newaxis, 1], boxes2[np.newaxis, :, 1]),
        0,
    )
    intersection = intersection_width * intersection_height
    # Not dead code: frees 2x (N, M) float64 before the union/IoU tail (-40% peak mem).
    del intersection_width, intersection_height

    # Area of boxes1
    area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])

    if do_ioa:
        # IoA: Intersection over Area of boxes1
        ioas = np.zeros_like(intersection)
        valid_mask = area1 > 0 + EPS
        ioas[valid_mask, :] = intersection[valid_mask, :] / area1[valid_mask][:, np.newaxis]
        return ioas.astype(np.float64, copy=False)
    else:
        # IoU: Intersection over Union
        area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
        union = area1[:, np.newaxis] + area2[np.newaxis, :] - intersection

        # Handle edge cases to avoid division issues
        intersection[area1 <= 0 + EPS, :] = 0
        intersection[:, area2 <= 0 + EPS] = 0
        degenerate = union <= EPS
        intersection[degenerate] = 0
        union[degenerate] = 1

        ious = intersection / union
        return ious.astype(np.float64, copy=False)
