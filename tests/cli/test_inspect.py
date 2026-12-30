# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Tests for the ``trackers inspect`` component group.

None of the components can run without SAM and Cutie weights. Most tests stop at the parsing and validation surface,
where the contract is that a wrong invocation is rejected before any model is touched. The McByte frame test runs the
command's tracking loop with a stand-in for the mask pipeline.
"""

from __future__ import annotations

import inspect
import re
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import numpy as np
import pytest
import supervision as sv
import torch

from trackers.cli._detections import DetectionRecord, find_frame_path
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
from trackers.cli.inspect.cutie import cutie_inspection, parse_add_mask_event
from trackers.cli.inspect.mask_manager import (
    _GT_ONLY_OPTIONS,
    _MANUAL_ONLY_OPTIONS,
    MaskManagerMode,
    _raise_for_mode_option_conflict,
    mask_manager_inspection,
    parse_add_tracklet_event,
)
from trackers.cli.inspect.mcbyte import RunMode, SequenceOptions, mcbyte_inspection, run_mode
from trackers.core.masks.base import MaskOutput, TrackletSnapshot
from trackers.core.masks.dummy import DummyBoxMaskGenerator, DummyIdentityMaskPropagator
from trackers.core.mcbyte.tracker import McByteTracker
from trackers.io._image import _read_image, _write_image
from trackers.utils.cmc import CMC


class TestInspectRegistration:
    """The component table and its wiring into the shared CLI machinery."""

    def test_every_component_names_what_it_inspects(self) -> None:
        """Component keys name the inspected thing, not the tracker that uses it."""
        assert set(INSPECT_COMPONENTS) == {"sam", "cutie", "mask-manager", "mcbyte"}

    def test_components_are_callables(self) -> None:
        """Each entry dispatches to a command function."""
        assert all(callable(command) for command in INSPECT_COMPONENTS.values())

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


class TestMaskManagerGroundTruthReplay:
    """``--mode gt`` checks the ground-truth file before it builds a model or processes a frame."""

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param("nan,20,30,40", id="nan-left"),
            pytest.param("10,-inf,30,40", id="negative-inf-top"),
            pytest.param("10,20,inf,40", id="inf-width"),
            pytest.param("10,20,30,1e39", id="height-overflows-float32"),
        ],
    )
    @pytest.mark.parametrize("frame", [pytest.param(2, id="replayed"), pytest.param(5, id="after-end-frame")])
    def test_non_finite_box_is_rejected(
        self, box: str, frame: int, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        """A box that is not finite as float32 fails with its position before the run directory exists."""
        gt_file = tmp_path / "gt.txt"
        gt_file.write_text(f"1,7,10,20,30,40,1\n{frame},7,{box},1\n", encoding="utf-8")
        output_root = tmp_path / "outputs"

        exit_code = mask_manager_inspection(
            tmp_path, mode="gt", gt_file=gt_file, start_frame=1, end_frame=2, output_root=output_root, device="cpu"
        )

        assert exit_code == 1
        assert f"non-finite coordinates in {gt_file}, frame {frame}, tracklet 7: {box}" in capsys.readouterr().err
        assert not output_root.exists()

    @pytest.mark.parametrize(
        "frame_name",
        [
            pytest.param("{:06d}.jpg", id="jpg"),
            pytest.param("{:06d}.tif", id="tif"),
            pytest.param("{:08d}.png", id="eight-digits"),
        ],
    )
    def test_frames_are_found_by_number(self, frame_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Replay reads every image type and name width that the other inspect commands find by frame number."""
        monkeypatch.setattr("trackers.core.masks.sam.SAMBoxMaskGenerator", _DummySAM)
        monkeypatch.setattr("trackers.core.masks.cutie.CutieMaskPropagator", _DummyCutie)
        image_dir = tmp_path / "frames"
        image_dir.mkdir()
        names = [frame_name.format(number) for number in (1, 2)]
        for name in names:
            assert _write_image(image_dir / name, np.zeros((60, 60, 3), dtype=np.uint8))
        gt_file = tmp_path / "gt.txt"
        gt_file.write_text("1,7,10,20,30,30,1\n2,7,10,20,30,30,1\n", encoding="utf-8")
        output_root = tmp_path / "outputs"

        exit_code = mask_manager_inspection(
            image_dir, mode="gt", gt_file=gt_file, start_frame=1, end_frame=2, output_root=output_root, device="cpu"
        )

        assert exit_code == 0
        assert sorted(path.name for path in output_root.rglob("*.*") if path.is_file()) == names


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

    @pytest.mark.parametrize(
        "parse_event",
        [
            pytest.param(parse_add_mask_event, id="cutie"),
            pytest.param(parse_add_tracklet_event, id="mask-manager"),
        ],
    )
    @pytest.mark.parametrize("coordinate", ["nan", "inf", "-inf"])
    def test_scheduled_add_rejects_non_finite_coordinates(
        self, parse_event: Callable[[str], object], coordinate: str
    ) -> None:
        """Reject a non-finite scheduled box while parsing the event."""
        with pytest.raises(ValueError, match=r"frame\.png.*non-finite coordinates"):
            parse_event(f"frame.png:{coordinate},0,10,10")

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

    @pytest.mark.parametrize("suffix", [".webp", ".tiff", ".tif"])
    def test_frame_lookups_accept_less_common_image_types(self, tmp_path: Path, suffix: str) -> None:
        """Listing a range and finding one frame by number accept the same image types."""
        frame_path = tmp_path / f"000001{suffix}"
        frame_path.write_bytes(b"")

        assert list_selected_frame_paths(tmp_path, frame_path.name, frame_path.name) == [frame_path]
        assert find_frame_path(tmp_path, 1) == frame_path

    def test_find_frame_path_does_not_depend_on_earlier_lookups(self, tmp_path: Path) -> None:
        """A second run over a folder with mixed frame names reads the same file for frame 1 as the first run."""
        for name in ("000001.tif", "00000001.jpg", "00000002.jpg"):
            (tmp_path / name).write_bytes(b"")

        first_run, second_run = ([find_frame_path(tmp_path, number).name for number in (1, 2)] for _ in range(2))

        assert first_run == second_run == ["000001.tif", "00000002.jpg"]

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

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param((float("nan"), 0.0, 10.0, 10.0), id="nan-x1"),
            pytest.param((0.0, 0.0, 10.0, float("nan")), id="nan-y2"),
            pytest.param((0.0, 0.0, float("inf"), 10.0), id="inf-x2"),
            pytest.param((float("-inf"), 0.0, 10.0, 10.0), id="negative-inf-x1"),
        ],
    )
    def test_validate_and_clip_xyxy_box_rejects_non_finite_coordinates(self, box: tuple) -> None:
        """A NaN or infinite coordinate is rejected instead of leaking into the returned box.

        Every comparison with ``NaN`` is false, so a ``NaN`` coordinate used to pass both size checks and come back in
        the clipped box.
        """
        with pytest.raises(ValueError, match="non-finite coordinates"):
            validate_and_clip_xyxy_box(box, (100, 100))

    @pytest.mark.parametrize(
        "box",
        [
            pytest.param((1000.00001, 0.0, 1000.00002, 10.0), id="width"),
            pytest.param((0.0, 1000.00001, 10.0, 1000.00002), id="height"),
            pytest.param((0.0, 0.0, 1e-25, 1e-25), id="area-underflows"),
        ],
    )
    def test_validate_and_clip_xyxy_box_rejects_a_box_too_thin_for_float32(self, box: tuple) -> None:
        """A box with an area as given but none in the returned float32 box is rejected."""
        with pytest.raises(ValueError, match="too thin"):
            validate_and_clip_xyxy_box(box, (2000, 2000))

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


class _DummySAM(DummyBoxMaskGenerator):
    """Box-shaped masks in place of SAM, with the constructor options and device the commands use."""

    device = torch.device("cpu")

    def __init__(self, **_kwargs: object) -> None:
        super().__init__()


class _DummyCutie(DummyIdentityMaskPropagator):
    """Unchanged masks in place of Cutie, with the constructor options the commands use."""

    def __init__(self, **_kwargs: object) -> None:
        super().__init__()


class TestScheduledBoxValidation:
    """A scheduled box is checked against its frame while frames are processed, after the options were accepted."""

    @pytest.mark.parametrize(
        ("inspection", "options"),
        [
            pytest.param(cutie_inspection, {}, id="cutie"),
            pytest.param(mask_manager_inspection, {"mode": "manual"}, id="mask-manager"),
        ],
    )
    @pytest.mark.parametrize(
        ("box", "message"),
        [
            pytest.param("1000.00001,0,1000.00002,10", "too thin", id="too-thin"),
            pytest.param("2000,0,2100,10", "outside image", id="outside"),
        ],
    )
    def test_invalid_box_reports_error_and_returns_one(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        inspection: Callable[..., int],
        options: dict[str, str],
        box: str,
        message: str,
    ) -> None:
        """The command prints the box error and returns 1 instead of ending in a traceback."""
        monkeypatch.setattr("trackers.core.masks.sam.SAMBoxMaskGenerator", _DummySAM)
        monkeypatch.setattr("trackers.core.masks.cutie.CutieMaskPropagator", _DummyCutie)
        image_dir = tmp_path / "frames"
        image_dir.mkdir()
        for name in ("a.png", "b.png"):
            _write_image(image_dir / name, np.zeros((40, 1200, 3), dtype=np.uint8))

        exit_code = inspection(
            image_dir,
            start_file="a.png",
            end_file="b.png",
            box=[(1.0, 1.0, 20.0, 20.0)],
            add_at=[f"a.png:{box}"],
            output_root=tmp_path / "out",
            device="cpu",
            **options,
        )

        assert exit_code == 1
        error = capsys.readouterr().err
        assert error.startswith("Error: ")
        assert message in error


class TestMcByteInspectionDependencies:
    """``inspect mcbyte`` without a working mask extra ends in an error message, as the other components do."""

    @staticmethod
    def _inspect(tmp_path: Path, output_dir: Path) -> int:
        det_file = tmp_path / "det.txt"
        det_file.write_text("1,-1,5,5,20,20,0.9,-1,-1,-1\n")
        return mcbyte_inspection(
            sequence=SequenceOptions(image_dir=tmp_path, det_file=det_file, start_frame=1, end_frame=1),
            output_dir=output_dir,
        )

    @pytest.mark.parametrize("missing", ["torch", "segment_anything", "cutie"])
    def test_missing_package_is_reported_before_any_run(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        missing: str,
    ) -> None:
        """The missing package and the extra are named, and no mode has written output yet."""
        monkeypatch.setitem(sys.modules, missing, None)
        monkeypatch.setattr("trackers.cli.inspect.mcbyte.find_spec", lambda name: None if name == missing else object())
        output_dir = tmp_path / "out"

        exit_code = self._inspect(tmp_path, output_dir)

        assert exit_code == 1
        error = capsys.readouterr().err
        assert error.startswith("Error: ")
        assert missing in error
        assert "trackers[mask]" in error
        assert not output_dir.exists()

    def test_broken_package_keeps_the_original_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An installed SAM that cannot be imported is told apart from a missing one."""
        monkeypatch.setitem(sys.modules, "segment_anything", ModuleType("segment_anything"))
        monkeypatch.setattr("trackers.cli.inspect.mcbyte.find_spec", lambda _name: object())
        monkeypatch.setattr("trackers.cli.inspect.mcbyte.RUN_MODES", ("mask_conditioned",))

        exit_code = self._inspect(tmp_path, tmp_path / "out")

        assert exit_code == 1
        assert "cannot import name 'SamPredictor'" in capsys.readouterr().err


class TestMcByteInspectionFrames:
    """The compared McByte modes differ in the channel order their tracker expects."""

    @pytest.mark.parametrize("enable_cmc", [True, False], ids=["cmc", "no-cmc"])
    @pytest.mark.parametrize("mode", ["locked_iou", "mask_conditioned"])
    def test_camera_motion_receives_bgr_and_masks_receive_rgb(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RunMode, enable_cmc: bool
    ) -> None:
        """A red source reaches camera motion as BGR and the masks as RGB; with no consumer no frame is passed."""
        red_bgr = np.full((256, 256, 3), (0, 0, 255), dtype=np.uint8)
        for frame_number in (1, 2):
            assert _write_image(tmp_path / f"{frame_number:06d}.png", red_bgr)

        mask_manager = Mock(_pending_tracklet_ids=set())
        mask_manager.get_updated_masks.return_value = None
        monkeypatch.setattr("trackers.core.mcbyte.tracker._build_default_mask_manager", lambda config: mask_manager)
        motion_frames: list[np.ndarray] = []

        def capture_motion_frame(_: CMC, frame: np.ndarray, dets_xyxy: np.ndarray | None = None) -> np.ndarray:
            """Record the frame given to camera motion compensation and report no motion."""
            motion_frames.append(frame.copy())
            return np.eye(2, 3)

        monkeypatch.setattr(CMC, "estimate", capture_motion_frame)
        tracker_frames: list[np.ndarray | None] = []
        update = McByteTracker.update

        def capture_tracker_frame(
            tracker: McByteTracker, detections: sv.Detections, frame: np.ndarray | None = None
        ) -> sv.Detections:
            """Record the frame given to the tracker and run the real update."""
            tracker_frames.append(frame)
            return update(tracker, detections, frame=frame)

        monkeypatch.setattr(McByteTracker, "update", capture_tracker_frame)

        record = DetectionRecord(xyxy=np.array([4, 4, 20, 20], dtype=np.float32), confidence=0.9)
        run_mode(
            mode_name=mode,
            detections_by_frame={1: [record], 2: [record]},
            image_dir=tmp_path,
            start_frame=1,
            end_frame=2,
            output_root=tmp_path / "out",
            frame_rate=30.0,
            device="cpu",
            enable_cmc=enable_cmc,
            cmc_method="sparseOptFlow",
            cmc_downscale=1,
            enable_isolated_mask_matching=False,
        )

        assert len(motion_frames) == (2 if enable_cmc else 0)
        for frame in motion_frames:
            np.testing.assert_array_equal(frame, red_bgr)
        has_consumer = enable_cmc or mode == "mask_conditioned"
        assert [frame is not None for frame in tracker_frames] == [has_consumer] * 2
        mask_frames = [call.kwargs["frame"] for call in mask_manager.get_updated_masks.call_args_list]
        assert len(mask_frames) == (2 if mode == "mask_conditioned" else 0)
        for frame in mask_frames:
            np.testing.assert_array_equal(frame, red_bgr[..., ::-1])
        saved = _read_image(tmp_path / "out" / mode / "frames" / "000002.jpg")
        assert saved is not None
        np.testing.assert_allclose(saved[-1, -1], [0, 0, 255], atol=5)
