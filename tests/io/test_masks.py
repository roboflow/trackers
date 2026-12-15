# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from pathlib import Path

import numpy as np
import pytest

from trackers.core.masks.base import MaskOutput
from trackers.io.masks import load_masks, save_masks


def test_round_trip_preserves_overlaps_owners_and_exclusions(tmp_path: Path) -> None:
    masks = np.zeros((3, 3, 5), dtype=bool)
    masks[0, :2, :4] = True
    masks[1, 1:, 2:] = True
    masks[2] = True
    output = MaskOutput(masks, {0: 1, 41: 0}, {0: 0.9, 41: 0.8})
    original_masks = masks.copy()
    excluded = {0, 99}
    path = tmp_path / "masks.npz"

    save_masks(path, output, (3, 5), excluded)
    restored, ids, flags = load_masks(str(path))

    np.testing.assert_array_equal(restored, original_masks[:2])
    np.testing.assert_array_equal(ids, [41, 0])
    np.testing.assert_array_equal(flags, [False, True])
    assert restored.dtype == np.bool_
    assert ids.dtype == np.int64
    assert flags.dtype == np.bool_
    assert restored[0, 1, 2] and restored[1, 1, 2]
    np.testing.assert_array_equal(masks, original_masks)
    assert output.tracklet_mask_dict == {0: 1, 41: 0}
    assert output.mask_avg_prob_dict == {0: 0.9, 41: 0.8}
    assert excluded == {0, 99}
    with np.load(path, allow_pickle=False) as archive:
        assert set(archive.files) == {"internal_ids", "shape", "packed", "excluded"}
        np.testing.assert_array_equal(archive["shape"], [3, 5])
        np.testing.assert_array_equal(archive["packed"], [[247, 128], [1, 206]])
        assert archive["packed"].dtype == np.uint8
        assert archive["shape"].dtype == np.int64


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(None, id="no-output"),
        pytest.param(MaskOutput(None, {}), id="no-masks"),
        pytest.param(MaskOutput(None, {7: 0}), id="no-masks-with-owner"),
        pytest.param(MaskOutput(np.empty((0, 3, 5), dtype=bool), {}), id="empty-layers"),
        pytest.param(MaskOutput(np.empty((0, 0, 0), dtype=bool), {}), id="empty-layers-without-resolution"),
        pytest.param(MaskOutput(np.ones((1, 3, 5), dtype=bool), {}), id="unowned-layers"),
    ],
)
def test_empty_output_round_trip(tmp_path: Path, output: MaskOutput | None) -> None:
    path = tmp_path / "empty.npz"

    save_masks(str(path), output, (3, 5), excluded={7})
    masks, ids, flags = load_masks(path)

    assert masks.shape == (0, 3, 5)
    assert masks.dtype == np.bool_
    assert ids.shape == flags.shape == (0,)
    assert ids.dtype == np.int64
    assert flags.dtype == np.bool_
    with np.load(path, allow_pickle=False) as archive:
        assert archive["packed"].shape == (0, 2)


def test_default_exclusions_and_binary_conversion(tmp_path: Path) -> None:
    masks = np.array([[[0, 2, 0, 255, 0, 1, 0, 0]]], dtype=np.uint8)
    output = MaskOutput(masks, {0: 0})
    path = tmp_path / "binary.npz"

    save_masks(path, output, (1, 8))
    restored, ids, flags = load_masks(path)

    np.testing.assert_array_equal(restored, [[[False, True, False, True, False, True, False, False]]])
    np.testing.assert_array_equal(ids, [0])
    np.testing.assert_array_equal(flags, [False])
    np.testing.assert_array_equal(masks, [[[0, 2, 0, 255, 0, 1, 0, 0]]])


@pytest.mark.parametrize(
    "output",
    [
        pytest.param(MaskOutput(np.ones((3, 5), dtype=bool), {0: 0}), id="missing-layer-axis"),
        pytest.param(MaskOutput(np.ones((1, 5, 3), dtype=bool), {0: 0}), id="wrong-resolution"),
        pytest.param(MaskOutput(np.ones((1, 3, 5), dtype=bool), {0: -1}), id="negative-owner-row"),
        pytest.param(MaskOutput(np.ones((1, 3, 5), dtype=bool), {0: 1}), id="owner-row-out-of-range"),
        pytest.param(MaskOutput(np.ones((2, 3, 5), dtype=bool), {0: 0, 41: 0}), id="duplicate-owner-row"),
        pytest.param(
            MaskOutput(np.ones((1, 3, 5), dtype=bool), {0: 0.5}),  # type: ignore[dict-item]
            id="fractional-owner-row",
        ),
        pytest.param(MaskOutput(np.ones((1, 3, 5), dtype=bool), {0: False}), id="boolean-owner-row"),
        pytest.param(
            MaskOutput(np.ones((1, 3, 5), dtype=bool), {0.5: 0}),  # type: ignore[dict-item]
            id="fractional-owner-id",
        ),
    ],
)
def test_save_rejects_inconsistent_masks_before_writing(tmp_path: Path, output: MaskOutput) -> None:
    path = tmp_path / "invalid.npz"

    with pytest.raises(ValueError):
        save_masks(path, output, (3, 5))

    assert not path.exists()


@pytest.mark.parametrize("shape", [(3,), (3, 5, 1), (-1, 5), (3.5, 5)])
def test_save_rejects_invalid_image_shape(tmp_path: Path, shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="shape"):
        save_masks(tmp_path / "invalid.npz", None, shape)  # type: ignore[arg-type]


@pytest.fixture
def archive_fields() -> dict[str, np.ndarray]:
    """Only array fields; no key can bind NumPy's reserved ``allow_pickle`` option.

    The save calls suppress the resulting **dict typing mismatch with that boolean option while preserving typed arrays
    in the fixture.
    """
    return {
        "internal_ids": np.array([41, 0], dtype=np.int64),
        "shape": np.array([3, 5], dtype=np.int64),
        "packed": np.array([[247, 128], [1, 206]], dtype=np.uint8),
        "excluded": np.array([False, True]),
    }


def test_loads_existing_notebook_archive(tmp_path: Path, archive_fields: dict[str, np.ndarray]) -> None:
    path = tmp_path / "notebook.npz"
    np.savez_compressed(path, **archive_fields)  # type: ignore[arg-type]

    masks, ids, excluded = load_masks(path)

    expected = np.zeros((2, 3, 5), dtype=bool)
    expected[0, :2, :4] = True
    expected[1, 1:, 2:] = True
    np.testing.assert_array_equal(masks, expected)
    np.testing.assert_array_equal(ids, [41, 0])
    np.testing.assert_array_equal(excluded, [False, True])


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        pytest.param("shape", np.array([3]), id="incomplete-shape"),
        pytest.param("shape", np.array([3.5, 5]), id="fractional-shape"),
        pytest.param("shape", np.array([-3, 5]), id="negative-shape"),
        pytest.param("internal_ids", np.array([[41, 0]]), id="ids-not-vector"),
        pytest.param("internal_ids", np.array([41.5, 0]), id="fractional-ids"),
        pytest.param("internal_ids", np.array([0, 0]), id="duplicate-ids"),
        pytest.param("packed", np.zeros((4,), dtype=np.uint8), id="packed-not-matrix"),
        pytest.param("packed", np.zeros((1, 2), dtype=np.uint8), id="missing-mask-row"),
        pytest.param("packed", np.zeros((2, 1), dtype=np.uint8), id="truncated-mask-bits"),
        pytest.param("packed", np.zeros((2, 3), dtype=np.uint8), id="extra-mask-bytes"),
        pytest.param("packed", np.zeros((2, 2), dtype=np.int64), id="packed-not-bytes"),
        pytest.param("excluded", np.array([False]), id="missing-exclusion-flag"),
        pytest.param("excluded", np.array([0, 1]), id="exclusions-not-boolean"),
    ],
)
def test_load_rejects_inconsistent_storage(
    tmp_path: Path, archive_fields: dict[str, np.ndarray], field: str, invalid: np.ndarray
) -> None:
    path = tmp_path / "invalid.npz"
    archive_fields[field] = invalid
    np.savez_compressed(path, **archive_fields)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        load_masks(path)


@pytest.mark.parametrize("field", ["shape", "internal_ids", "packed", "excluded"])
def test_load_rejects_missing_fields(tmp_path: Path, archive_fields: dict[str, np.ndarray], field: str) -> None:
    path = tmp_path / "incomplete.npz"
    del archive_fields[field]
    np.savez_compressed(path, **archive_fields)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="missing"):
        load_masks(path)


def test_load_does_not_allow_pickled_arrays(tmp_path: Path, archive_fields: dict[str, np.ndarray]) -> None:
    path = tmp_path / "pickled.npz"
    archive_fields["internal_ids"] = np.array([41, 0], dtype=object)
    np.savez_compressed(path, **archive_fields)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        load_masks(path)
