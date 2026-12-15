# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Compressed NPZ storage for independent mask layers and their internal owners."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import numpy as np

from trackers.core.masks.base import MaskOutput


def _image_shape(shape: np.ndarray) -> tuple[int, int]:
    if shape.shape != (2,) or shape.dtype.kind not in "iu" or np.any(shape < 0):
        raise ValueError("Mask image shape must contain two nonnegative integers (height, width).")
    return int(shape[0]), int(shape[1])


def save_masks(
    path: str | Path,
    output: MaskOutput | None,
    shape: tuple[int, int],
    excluded: Collection[int] = (),
) -> None:
    """Save one frame's masks, preserving overlaps and internal ownership.

    The compressed NPZ contains ``internal_ids`` (int64, shape ``(N,)``),
    ``shape`` (int64 height and width), ``packed`` (uint8, shape
    ``(N, ceil(H * W / 8))``), and ``excluded`` (boolean, shape ``(N,)``).
    Each mask is flattened in row-major order and packed with
    ``np.packbits(..., axis=1)`` using big-endian bit order. Independent
    layers preserve overlaps; exclusion flags retain the raw masks while
    recording which owners are excluded from association.

    Only layers named by ``output.tracklet_mask_dict`` are saved, in
    ascending source-row order. Owners are internal tracklet IDs, including
    zero; no conversion to public tracker IDs is performed. ``None`` output,
    missing masks, or an empty ownership mapping saves zero layers at the
    requested image shape. Missing masks never produce invented layers.
    Inputs are not modified; confidence metadata is not stored.

    Args:
        path: Destination archive. NumPy appends ``.npz`` if omitted.
        output: Mask layers and the mapping from internal IDs to layer rows.
        shape: Image height and width, including for an empty archive.
        excluded: Internal IDs excluded from association. IDs absent from
            the saved layers are ignored. Defaults to no exclusions.

    Raises:
        ValueError: If image dimensions, mask dimensions, integer owners,
            or unique in-range owner row indices are inconsistent.
    """
    height, width = _image_shape(np.asarray(shape))
    ids: np.ndarray = np.empty(0, dtype=np.int64)
    masks: np.ndarray = np.empty((0, height, width), dtype=bool)
    if output is not None and output.masks is not None and output.tracklet_mask_dict:
        source = output.masks
        mapping = output.tracklet_mask_dict
        if source.ndim != 3 or source.shape[1:] != (height, width):
            raise ValueError("Masks must have shape (N, H, W) matching the image shape.")
        if any(not isinstance(owner, (int, np.integer)) or isinstance(owner, bool) for owner in mapping):
            raise ValueError("Mask owners must be integer internal tracklet IDs.")
        rows = list(mapping.values())
        if any(
            not isinstance(row, (int, np.integer)) or isinstance(row, bool) or not 0 <= row < len(source)
            for row in rows
        ) or len(set(rows)) != len(rows):
            raise ValueError("Mask owner rows must be unique integer indices within the mask layers.")
        pairs = sorted(mapping.items(), key=lambda pair: pair[1])
        ids = np.asarray([owner for owner, _ in pairs], dtype=np.int64)
        masks = source[[row for _, row in pairs]].astype(bool, copy=False)
    np.savez_compressed(
        path,
        internal_ids=ids,
        shape=np.asarray((height, width), dtype=np.int64),
        packed=np.packbits(masks.reshape(len(ids), height * width), axis=1),
        excluded=np.asarray([int(owner) in excluded for owner in ids], dtype=bool),
    )


def load_masks(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Restore one frame from the packed NPZ format written by ``save_masks``.

    Loading disables pickle and validates image dimensions, unique integer
    owners, packed byte counts, and per-owner exclusion flags. Padding bits
    in the last byte are discarded when the image size is not divisible by
    eight. Files written by the original McByte++ notebook use this format.

    Args:
        path: Path to the compressed mask archive.

    Returns:
        A tuple of boolean masks with shape ``(N, H, W)``, internal tracklet
        IDs with shape ``(N,)``, and boolean association-exclusion flags with
        shape ``(N,)``, all in archive row order. Overlapping and excluded
        masks are preserved. IDs are not converted to public tracker IDs.
        An empty archive returns masks with shape ``(0, H, W)`` and empty
        ID and flag arrays.

    Raises:
        FileNotFoundError: If the archive does not exist.
        ValueError: If required fields are missing, have invalid dtypes or
            inconsistent shapes, contain duplicate IDs, or require pickle.
    """
    with np.load(path, allow_pickle=False) as saved:
        missing = {"internal_ids", "shape", "packed", "excluded"}.difference(saved.files)
        if missing:
            raise ValueError(f"Mask archive is missing fields: {', '.join(sorted(missing))}.")
        height, width = _image_shape(saved["shape"])
        ids = saved["internal_ids"]
        packed = saved["packed"]
        excluded = saved["excluded"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("Mask internal_ids must be a one-dimensional integer array.")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("Mask internal_ids must not contain duplicate owners.")
        pixels = height * width
        if packed.dtype != np.uint8 or packed.shape != (len(ids), (pixels + 7) // 8):
            raise ValueError("Packed masks must be uint8 rows matching the owner count and image shape.")
        if excluded.dtype != np.bool_ or excluded.shape != ids.shape:
            raise ValueError("Mask excluded flags must be a boolean array matching internal_ids.")
        masks = np.unpackbits(packed, axis=1, count=pixels).reshape(len(ids), height, width).astype(bool)
        return masks, ids, excluded
