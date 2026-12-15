# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests for the ``trackers inspect`` component group.

These tests cover command discovery, parsing, validation and use without optional model dependencies. They require no
model weights; an invalid invocation must be rejected before inference begins.
"""

from __future__ import annotations

import inspect
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from trackers.cli._legacy import _translate_legacy_args
from trackers.cli._parser import _SUBCOMMANDS
from trackers.cli.inspect import INSPECT_COMPONENTS
from trackers.cli.inspect._common import (
    IMAGE_EXTENSIONS,
    INSPECT_OUTPUT_ROOT,
    get_mask_tracklet_ids_in_order,
    get_masked_tracklet_ids,
    list_selected_frame_paths,
    parse_xyxy_box,
    require_torch,
    timestamped_run_dir,
    tracklet_boxes,
    validate_and_clip_xyxy_box,
)
from trackers.cli.inspect.mask_manager import (
    _GT_ONLY_OPTIONS,
    _MANUAL_ONLY_OPTIONS,
    MaskManagerMode,
    _raise_for_mode_option_conflict,
    mask_manager_inspection,
)
from trackers.core.masks.base import MaskOutput, TrackletSnapshot


class TestInspectRegistration:
    """The component table and its wiring into the shared CLI machinery."""

    def test_every_component_names_what_it_inspects(self) -> None:
        """Component keys name the inspected thing, not the tracker that uses it."""
        assert set(INSPECT_COMPONENTS) == {
            "sam",
            "cutie",
            "edgetam",
            "mask-manager",
            "mcbyte",
            "mcbyteplusplus",
            "mcbyte++",
        }
        assert INSPECT_COMPONENTS["mcbyte++"] is INSPECT_COMPONENTS["mcbyteplusplus"]

    def test_components_are_callables(self) -> None:
        """Each entry dispatches to a command function."""
        assert all(callable(command) for command in INSPECT_COMPONENTS.values())

    def test_cli_discovery_and_tracker_use_without_optional_dependencies(self) -> None:
        """Discover commands and use disabled or custom masks without Torch or Transformers.

        A fresh process prevents cached imports from hiding eager dependencies. Only enabling the default backend should
        require the EdgeTAM extra.
        """
        script = """
import sys
sys.modules["torch"] = None
sys.modules["transformers"] = None

import numpy as np
import supervision as sv
from trackers import McBytePlusPlusTracker
from trackers.cli.inspect import INSPECT_COMPONENTS
from trackers.core.masks.dummy import DummyBoxMaskGenerator, DummyIdentityMaskPropagator
from trackers.core.masks.manager import MaskManager

assert "edgetam" in INSPECT_COMPONENTS
assert "mcbyteplusplus" in INSPECT_COMPONENTS
detections = sv.Detections(xyxy=np.array([[1.0, 1.0, 5.0, 7.0]]), confidence=np.ones(1))
tracker = McBytePlusPlusTracker(enable_cmc=False, enable_mask_manager=False)
assert tracker.update(detections).tracker_id.tolist() == [0]

manager = MaskManager(DummyBoxMaskGenerator(), DummyIdentityMaskPropagator())
tracker = McBytePlusPlusTracker(enable_cmc=False, mask_manager=manager, enable_mask_refresh=False)
frame = np.zeros((8, 12, 3), dtype=np.uint8)
tracker.update(detections, frame)
tracker.update(detections, frame)
assert tracker.last_mask_output is not None
assert tracker.last_mask_output.tracklet_mask_dict == {0: 0}

try:
    McBytePlusPlusTracker(enable_cmc=False, enable_mask_manager=True)
except ImportError as error:
    assert "trackers[edgetam]" in str(error)
else:
    raise AssertionError("The default mask backend must report its missing dependencies.")
"""
        # Both executable and script are fixed test inputs, with no shell involved.
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)  # noqa: S603
        assert result.returncode == 0, result.stderr

    def test_inspect_is_a_registered_subcommand(self) -> None:
        """An absent entry makes the legacy translator skip the hyphen sweep."""
        assert "inspect" in _SUBCOMMANDS

    def test_benchmark_replaced_mcbyte_at_the_top_level(self) -> None:
        """The top level holds verbs only; ``mcbyte`` is now an argument to one."""
        assert "benchmark" in _SUBCOMMANDS
        assert "mcbyte" not in _SUBCOMMANDS


class TestInspectArgumentNormalisation:
    """Hyphen and underscore spellings reach the components identically."""

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            pytest.param(
                ["inspect", "sam", "--image-path", "a.jpg"],
                ["inspect", "sam", "--image_path", "a.jpg"],
                id="sam-image-path",
            ),
            pytest.param(
                ["inspect", "mask-manager", "--gt-file", "gt.txt"],
                ["inspect", "mask-manager", "--gt_file", "gt.txt"],
                id="mask-manager-gt-file",
            ),
            pytest.param(
                ["inspect", "mcbyte", "--sequence.image-dir", "frames"],
                ["inspect", "mcbyte", "--sequence.image_dir", "frames"],
                id="mcbyte-dotted-group",
            ),
        ],
    )
    def test_hyphenated_options_normalise(self, argv: list[str], expected: list[str]) -> None:
        """Option names normalise while the component token is left alone."""
        assert _translate_legacy_args(argv) == expected

    def test_hyphenated_component_token_survives(self) -> None:
        """``mask-manager`` is a positional, so the hyphen sweep must not touch it."""
        translated = _translate_legacy_args(["inspect", "mask-manager", "--mode", "gt"])
        assert translated[1] == "mask-manager"


# Parameters of ``mask_manager_command`` that belong to neither mode: the two
# frame sources (``image_dir``), the selector itself (``mode``), and the model
# and output settings both modes read. Everything else is mode-specific and must
# be registered in one of the two tuples, which is what the guard below asserts.
_SHARED_MASK_MANAGER_OPTIONS = frozenset(
    {
        "image_dir",
        "mode",
        "output_root",
        "device",
        "sam_model_type",
        "cutie_model_type",
        "cutie_config_path",
        "cutie_config_name",
    }
)


class TestMaskManagerModeValidation:
    """``--mode`` selects one option set, and the other is rejected, not ignored."""

    def test_manual_and_gt_option_sets_are_disjoint(self) -> None:
        """The two tables must not overlap, or an option would be foreign to both modes."""
        assert not set(_MANUAL_ONLY_OPTIONS) & set(_GT_ONLY_OPTIONS)

    def test_every_mode_specific_parameter_is_registered(self) -> None:
        """A new mode-specific option must join a mode tuple, or its mode is never enforced.

        The tuples are hand-maintained, so they drift from the signature silently: an unregistered option is accepted
        under both modes instead of one. Equality rather than containment, so a tuple entry left behind by a rename is
        caught in the same assertion.
        """
        parameters = set(inspect.signature(mask_manager_inspection).parameters)

        mode_specific = parameters - _SHARED_MASK_MANAGER_OPTIONS

        assert mode_specific == set(_MANUAL_ONLY_OPTIONS) | set(_GT_ONLY_OPTIONS)

    @pytest.mark.parametrize(
        ("mode", "supplied", "expected"),
        [
            pytest.param(
                "manual",
                {"start_file": "a.jpg", "end_file": "b.jpg", "box": [(1.0, 2.0, 3.0, 4.0)], "gt_file": "gt.txt"},
                r"--gt_file \(or --gt-file\) is a --mode gt option",
                id="gt-option-under-manual",
            ),
            pytest.param(
                "gt",
                {"gt_file": "gt.txt", "start_frame": 1, "end_frame": 2, "box": [(1.0, 2.0, 3.0, 4.0)]},
                "--box is a --mode manual option",
                id="manual-option-under-gt",
            ),
        ],
    )
    def test_foreign_option_is_rejected(self, mode: MaskManagerMode, supplied: dict, expected: str) -> None:
        """An option belonging to the other mode names itself in the error."""
        with pytest.raises(ValueError, match=expected):
            _raise_for_mode_option_conflict(mode, supplied)

    @pytest.mark.parametrize(
        ("mode", "supplied", "expected"),
        [
            pytest.param("manual", {}, "--mode manual requires", id="manual-missing-all"),
            pytest.param("gt", {}, "--mode gt requires", id="gt-missing-all"),
            pytest.param(
                "gt",
                {"gt_file": "gt.txt", "start_frame": 1},
                "--end_frame",
                id="gt-missing-one",
            ),
        ],
    )
    def test_missing_required_option_is_reported(self, mode: MaskManagerMode, supplied: dict, expected: str) -> None:
        """Each mode's own required options are enforced by name."""
        with pytest.raises(ValueError, match=expected):
            _raise_for_mode_option_conflict(mode, supplied)

    @pytest.mark.parametrize(
        ("mode", "supplied"),
        [
            pytest.param(
                "manual",
                {
                    "start_file": "a.jpg",
                    "end_file": "b.jpg",
                    "box": [(1.0, 2.0, 3.0, 4.0)],
                    "add_at": ["a.jpg:1,2,3,4"],
                },
                id="manual-complete",
            ),
            pytest.param(
                "gt",
                {"gt_file": "gt.txt", "start_frame": 1, "end_frame": 9, "tracklet_id": [3]},
                id="gt-complete",
            ),
        ],
    )
    def test_valid_invocation_passes(self, mode: MaskManagerMode, supplied: dict) -> None:
        """A complete, single-mode invocation raises nothing."""
        _raise_for_mode_option_conflict(mode, supplied)

    def test_conflict_is_reported_before_any_model_loads(self, capsys: pytest.CaptureFixture) -> None:
        """The command returns non-zero without importing SAM or Cutie.

        The image directory does not exist either. Reaching the filesystem check first would mean the mode check ran too
        late to be the guard it claims.
        """
        exit_code = mask_manager_inspection(Path("does-not-exist"), mode="manual", gt_file=Path("gt.txt"))

        assert exit_code == 1
        assert "--gt_file (or --gt-file) is a --mode gt option" in capsys.readouterr().err


class TestInspectCommonHelpers:
    """Helpers shared by the components, extracted only where implementations matched."""

    def test_parse_xyxy_box_returns_four_floats(self) -> None:
        """A well-formed box parses to a float 4-tuple."""
        assert parse_xyxy_box("10,20,110,220") == (10.0, 20.0, 110.0, 220.0)

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param("10,20,110", id="too-few"),
            pytest.param("10,20,110,220,330", id="too-many"),
            pytest.param("a,b,c,d", id="non-numeric"),
            pytest.param("10,20,110,left", id="one-non-numeric"),
            pytest.param("", id="empty"),
        ],
    )
    def test_parse_xyxy_box_rejects_malformed_input(self, box: str) -> None:
        """Wrong count and non-numeric tokens are the same mistake, reported the same way.

        A non-numeric token used to escape as a bare ``could not convert string to float`` from the standard library,
        naming neither the option nor the expected format.
        """
        with pytest.raises(ValueError, match="exactly 4 comma-separated numbers"):
            parse_xyxy_box(box)

    def test_require_torch_names_the_mask_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A torch-free install is told which extra to install, not that an import failed.

        ``None`` in ``sys.modules`` makes the interpreter itself refuse the import, which is the closest stand-in for
        the extra being absent.
        """
        monkeypatch.setitem(sys.modules, "torch", None)

        with pytest.raises(ImportError, match=re.escape("trackers[mask]")):
            require_torch()

    def test_output_root_is_relative_to_the_working_directory(self) -> None:
        """Outputs land where the caller ran the command, never in the source tree."""
        assert not INSPECT_OUTPUT_ROOT.is_absolute()
        assert INSPECT_OUTPUT_ROOT.parts[0] == "outputs"

    def test_timestamped_run_dir_creates_a_fresh_directory(self, tmp_path: Path) -> None:
        """Each run gets its own directory under the given root."""
        run_dir = timestamped_run_dir(tmp_path)

        assert run_dir.is_dir()
        assert run_dir.parent == tmp_path

    def test_list_selected_frame_paths_is_inclusive(self, tmp_path: Path) -> None:
        """Both endpoints are included in the returned range."""
        for index in range(1, 5):
            (tmp_path / f"{index:06d}.jpg").write_bytes(b"")

        selected = list_selected_frame_paths(tmp_path, "000002.jpg", "000004.jpg")

        assert [path.name for path in selected] == ["000002.jpg", "000003.jpg", "000004.jpg"]

    def test_list_selected_frame_paths_ignores_non_images(self, tmp_path: Path) -> None:
        """Files whose suffix is not a frame extension are not part of the range."""
        (tmp_path / "000001.jpg").write_bytes(b"")
        (tmp_path / "000002.jpg").write_bytes(b"")
        (tmp_path / "notes.txt").write_bytes(b"")

        selected = list_selected_frame_paths(tmp_path, "000001.jpg", "000002.jpg")

        assert [path.name for path in selected] == ["000001.jpg", "000002.jpg"]
        assert ".txt" not in IMAGE_EXTENSIONS

    def test_list_selected_frame_paths_rejects_reversed_range(self, tmp_path: Path) -> None:
        """An end frame before the start frame is an error, not an empty result."""
        for index in range(1, 3):
            (tmp_path / f"{index:06d}.jpg").write_bytes(b"")

        with pytest.raises(ValueError, match="must not come before"):
            list_selected_frame_paths(tmp_path, "000002.jpg", "000001.jpg")

    def test_list_selected_frame_paths_reports_a_missing_endpoint(self, tmp_path: Path) -> None:
        """A start file that is not in the directory names itself in the error."""
        (tmp_path / "000001.jpg").write_bytes(b"")

        with pytest.raises(FileNotFoundError, match=re.escape("000009.jpg")):
            list_selected_frame_paths(tmp_path, "000009.jpg", "000001.jpg")


class TestInspectBoxAndMaskHelpers:
    """Box validation and mask-output helpers shared by the components."""

    def test_validate_and_clip_xyxy_box_keeps_a_box_inside_the_image(self) -> None:
        """A box fully inside the image comes back unchanged, as float32."""
        clipped = validate_and_clip_xyxy_box((1.0, 2.0, 5.0, 6.0), (10, 10))

        assert clipped.dtype == np.float32
        np.testing.assert_array_equal(clipped, [1.0, 2.0, 5.0, 6.0])

    @pytest.mark.parametrize(
        ("box", "expected"),
        [
            pytest.param((-5.0, -5.0, 5.0, 5.0), [0.0, 0.0, 5.0, 5.0], id="top-left-overflow"),
            pytest.param((5.0, 5.0, 50.0, 40.0), [5.0, 5.0, 20.0, 10.0], id="bottom-right-overflow"),
        ],
    )
    def test_validate_and_clip_xyxy_box_clips_to_the_image(self, box: tuple, expected: list[float]) -> None:
        """Coordinates are clipped to the image; ``image_shape`` is ``(height, width)``.

        The image is wider than it is tall, so swapping height and width would change the result.
        """
        clipped = validate_and_clip_xyxy_box(box, (10, 20))

        np.testing.assert_array_equal(clipped, expected)

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param((10.0, 10.0, 10.0, 20.0), id="zero-width"),
            pytest.param((10.0, 10.0, 20.0, 10.0), id="zero-height"),
            pytest.param((5.0, 5.0, 3.0, 8.0), id="reversed-x"),
        ],
    )
    def test_validate_and_clip_xyxy_box_rejects_a_box_without_area(self, box: tuple) -> None:
        """A box with no positive area is rejected before any clipping."""
        with pytest.raises(ValueError, match="non-positive size"):
            validate_and_clip_xyxy_box(box, (100, 100))

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param((30.0, 2.0, 40.0, 8.0), id="right-of-image"),
            pytest.param((2.0, 15.0, 8.0, 25.0), id="below-image"),
            pytest.param((20.0, 2.0, 30.0, 8.0), id="touching-the-right-edge"),
        ],
    )
    def test_validate_and_clip_xyxy_box_rejects_a_box_outside_the_image(self, box: tuple) -> None:
        """A box that has no area left after clipping is rejected."""
        with pytest.raises(ValueError, match="outside image after clipping"):
            validate_and_clip_xyxy_box(box, (10, 20))

    def test_get_mask_tracklet_ids_in_order_follows_the_mask_rows(self) -> None:
        """IDs are ordered by their mask row, not by their value or insertion order."""
        assert get_mask_tracklet_ids_in_order({7: 1, 3: 0, 9: 2}) == [3, 7, 9]
        assert get_mask_tracklet_ids_in_order({9: 0, 3: 1, 7: 2}) == [9, 3, 7]

    def test_get_mask_tracklet_ids_in_order_handles_an_empty_mapping(self) -> None:
        """No masks means no IDs."""
        assert get_mask_tracklet_ids_in_order({}) == []

    @pytest.mark.parametrize(
        "mask_output",
        [
            pytest.param(None, id="no-output"),
            pytest.param(MaskOutput(masks=None, tracklet_mask_dict={1: 0}), id="no-masks"),
        ],
    )
    def test_get_masked_tracklet_ids_is_empty_without_masks(self, mask_output: MaskOutput | None) -> None:
        """Neither a missing output nor an output without masks holds any tracklet."""
        assert get_masked_tracklet_ids(mask_output) == set()

    def test_get_masked_tracklet_ids_returns_the_masked_tracklets(self) -> None:
        """Every tracklet in the mapping is reported as masked."""
        mask_output = MaskOutput(masks=np.zeros((2, 4, 4), dtype=bool), tracklet_mask_dict={5: 0, 8: 1})

        assert get_masked_tracklet_ids(mask_output) == {5, 8}

    def test_tracklet_boxes_is_empty_without_tracklets(self) -> None:
        """An empty list gives a ``(0, 4)`` array the annotators can still consume."""
        assert tracklet_boxes([]).shape == (0, 4)

    def test_tracklet_boxes_stacks_boxes_in_tracklet_order(self) -> None:
        """Each tracklet contributes one row, in the order given."""
        tracklets = [
            TrackletSnapshot(tracker_id=2, xyxy=np.array([10.0, 20.0, 30.0, 40.0])),
            TrackletSnapshot(tracker_id=1, xyxy=np.array([1.0, 2.0, 3.0, 4.0])),
        ]

        np.testing.assert_array_equal(tracklet_boxes(tracklets), [[10.0, 20.0, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]])
