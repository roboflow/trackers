# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import inspect
import json
import shlex
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, get_args

import pytest

from trackers import CMCMethod
from trackers.cli._legacy import _translate_legacy_args
from trackers.cli._parser import _add_track_arguments, _CLIParser
from trackers.cli.track import DEFAULT_CONFIDENCE, DEFAULT_DEVICE, ShowOptions, _expand_parameter_name, _init_tracker
from trackers.core.base import BaseTracker

# The command builder on the Track Objects page loads this file, so checking it here covers what the page shows.
_DATA_PATH = Path(__file__).resolve().parents[2] / "docs" / "javascripts" / "command_builder.json"
_DATA: dict[str, Any] = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
_PAGE_PATH = Path(__file__).with_name("command_builder_page.js")
_NODE = shutil.which("node")
# Stands for "any larger number" in checks of a field without a maximum.
_LARGE_NUMBER = 1_000_000


def _shipped_constructors() -> dict[str, dict[str, Any]]:
    """Map each tracker of the package to its constructor defaults, without the trackers other tests register."""
    constructors = {}
    for tracker_id in BaseTracker._registered_trackers():
        info = BaseTracker._lookup_tracker(tracker_id)
        if info is not None and info.tracker_class.__module__.startswith("trackers."):
            signature = inspect.signature(info.tracker_class.__init__)
            constructors[tracker_id] = {name: parameter.default for name, parameter in signature.parameters.items()}
    return constructors


def _track_parser() -> _CLIParser:
    parser = _CLIParser()
    _add_track_arguments(parser)
    return parser


def _number_cases() -> list[Any]:
    """List each number field of each tracker with the limits the builder applies to it."""
    return [
        pytest.param(
            tracker_id,
            name,
            {"max": _LARGE_NUMBER, **field, **_DATA["limits"].get(tracker_id, {}).get(name, {})},
            id=f"{tracker_id}-{name}",
        )
        for tracker_id, defaults in _DATA["trackers"].items()
        for name, field in _DATA["fields"].items()
        if name in defaults and field["type"] == "number"
    ]


def _build_tracker(words: list[str]) -> tuple[Any, BaseTracker]:
    """Parse the words after ``trackers`` like the CLI and build the tracker, with warnings as errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parser = _track_parser()
        options = parser.instantiate(parser.parse_args(_translate_legacy_args(words)[1:]))
        return options, _init_tracker(options.tracker)


def _use_builder(*actions: tuple[str, ...]) -> dict[str, Any]:
    """Apply user actions to the real builder scripts and return the command, errors and field texts it shows."""
    result = subprocess.run(  # noqa: S603
        [str(_NODE), str(_PAGE_PATH), str(_DATA_PATH.parent)],
        input=json.dumps(actions),
        capture_output=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _split_command(command: str, shell: str = "") -> list[str]:
    """Return the words after ``trackers``, split by a real shell or, without one, by ``shlex``."""
    assert command.startswith("trackers track ")
    if not shell:
        return shlex.split(command.replace("\\\n", " "))[1:]
    script = command.replace("trackers", "printf '%s\\0'", 1)
    output = subprocess.run(  # noqa: S603
        [*shell.split(), "-c", script], capture_output=True, encoding="utf-8", timeout=60, check=True
    )
    return output.stdout.split("\0")[:-1]


class TestCommandBuilderTrackers:
    def test_offers_every_shipped_tracker(self) -> None:
        """A tracker added to or removed from the package has to change in the builder too."""
        assert set(_DATA["trackers"]) == set(_shipped_constructors())

    @pytest.mark.parametrize("tracker_id", _DATA["trackers"])
    def test_fields_and_defaults_match_the_constructor(self, tracker_id: str) -> None:
        """Each tracker lists exactly the builder fields its constructor accepts, with the constructor defaults."""
        constructor = _shipped_constructors()[tracker_id]
        expected = {
            field: constructor[_expand_parameter_name(field)]
            for field in _DATA["fields"]
            if _expand_parameter_name(field) in constructor
        }

        assert _DATA["trackers"][tracker_id] == expected

    @pytest.mark.parametrize("tracker_id", _DATA["trackers"])
    def test_flags_reach_the_tracker(self, tracker_id: str) -> None:
        """The parser accepts every flag offered for a tracker, and the tracker drops none of them with a warning."""
        flags = [
            f"--tracker.{field}={value if isinstance(value, str) else json.dumps(value)}"
            for field, value in _DATA["trackers"][tracker_id].items()
        ]
        parser = _track_parser()
        options = parser.instantiate(parser.parse_args(["--tracker.name", tracker_id, *flags]))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tracker = _init_tracker(options.tracker)

        assert tracker.tracker_id == tracker_id

    @pytest.mark.parametrize("bound", ["min", "max"])
    @pytest.mark.parametrize(("tracker_id", "name", "limits"), _number_cases())
    def test_number_limits_are_accepted_by_the_constructor(
        self, tracker_id: str, name: str, limits: dict[str, Any], bound: str
    ) -> None:
        """The builder shows no error for its smallest and largest number, so the tracker has to take both."""
        _build_tracker(["track", "--tracker", tracker_id, f"--tracker.{name}={limits[bound]}"])

    def test_mcbyte_limit_starts_right_above_the_rejected_value(self) -> None:
        """McByte rejects 0.1, so its lowest value is the next one with the two decimals the form uses."""
        minimum = _DATA["limits"]["mcbyte"]["high_conf_det_threshold"]["min"]

        with pytest.raises(ValueError, match="high_conf_det_threshold must be greater"):
            _build_tracker(["track", "--tracker=mcbyte", f"--tracker.high_conf_det_threshold={minimum - 0.01:.2f}"])

    def test_reid_is_offered_where_an_encoder_is_accepted(self) -> None:
        """ReID options appear only for trackers whose constructor takes a ``reid_model``."""
        accepting = {name for name, constructor in _shipped_constructors().items() if "reid_model" in constructor}

        assert set(_DATA["reid_trackers"]) == accepting

    def test_camera_motion_methods_match_the_library(self) -> None:
        """The method choices are the ones camera motion compensation supports."""
        assert set(_DATA["fields"]["cmc_method"]["choices"]) == set(get_args(CMCMethod))


class TestCommandBuilderSharedOptions:
    @pytest.mark.parametrize("flag", _DATA["flags"].values())
    def test_flag_exists_in_the_cli(self, flag: str) -> None:
        """Every flag that does not depend on the tracker is an option of ``trackers track``."""
        assert flag in _track_parser()._option_string_actions

    def test_defaults_match_the_cli(self) -> None:
        """The builder leaves out values equal to these defaults, so they have to be the CLI defaults."""
        assert _DATA["show"] == asdict(ShowOptions())
        assert _DATA["detection"] == {"confidence": DEFAULT_CONFIDENCE, "device": DEFAULT_DEVICE}


@pytest.mark.skipif(_NODE is None, reason="needs node to run the builder scripts")
class TestCommandBuilderPage:
    def test_changed_values_reach_the_command(self) -> None:
        """The command carries the changed values in a spelling that the CLI reads as the same values."""
        page = _use_builder(
            ("toggle", "showModelOptions"),
            ("type", "confidence", "0.30"),
            ("type", "classes", "person, traffic light"),
            ("toggle", "showTrackerOptions"),
            ("type", "track_activation_threshold", "0.25"),
            ("type", "lost_track_buffer", "45.0"),
            ("step", "min_consecutive_frames", "increment"),
            ("type", "source", "my clips/it's 1.mp4"),
            ("type", "mot_results", "results.txt"),
        )

        options, tracker = _build_tracker(_split_command(page["command"]))

        assert page["errors"] == []
        assert options.detection.confidence == 0.3
        assert options.filters.classes == ["person", "traffic light"]
        assert options.source == "my clips/it's 1.mp4"
        assert (str(options.output.video), str(options.output.mot_results)) == ("output.mp4", "results.txt")
        assert tracker.tracker_id == "bytetrack"
        assert vars(tracker)["track_activation_threshold"] == 0.25
        assert vars(tracker)["maximum_frames_without_update"] == 45
        assert vars(tracker)["minimum_consecutive_frames"] == 3

    def test_switching_tracker_drops_options_it_lacks(self) -> None:
        """A new tracker keeps the edits it accepts, and the flags it would reject leave the command."""
        edits = (
            ("toggle", "showTrackerOptions"),
            ("pick", "tracker", "botsort"),
            ("toggle", "reid"),
            ("toggle", "enable_cmc"),
            ("type", "min_iou_threshold_first_assoc", "0.35"),
            ("type", "lost_track_buffer", "60"),
        )

        before = _use_builder(*edits)["command"]
        page = _use_builder(*edits, ("pick", "tracker", "sort"))

        assert all(flag in before for flag in ("--reid.enable", "--tracker.enable_cmc false", "first_assoc 0.35"))
        assert [word for word in _split_command(page["command"]) if word.startswith(("--tracker", "--reid"))] == [
            "--tracker",
            "--tracker.lost_track_buffer",
        ]
        assert page["fields"]["min_iou_threshold"] == "0.3"

    @pytest.mark.parametrize("shell", ["", "bash", "zsh -f"])
    def test_paths_survive_the_shell_and_the_parser(self, shell: str) -> None:
        """Text that a shell would expand or the parser would take for a flag arrives unchanged."""
        if shell and (sys.platform == "win32" or shutil.which(shell.split()[0]) is None):
            pytest.skip(f"needs {shell}")
        texts = [
            "-clip.mp4",
            "--clip 1.mp4",
            "=ls",
            "~root/a.mp4",
            "a=~/b",
            "$HOME/`a`!.mp4",
            'it\'s "1".mp4',
            "C:\\a b\\",
        ]

        for text in texts:
            command = _use_builder(("type", "source", text), ("type", "video", f"{text}.out"))["command"]
            options, _ = _build_tracker(_split_command(command, shell))

            assert (options.source, str(options.output.video)) == (text, str(Path(f"{text}.out")))

    @pytest.mark.parametrize(
        ("text", "word"),
        [("~", "~"), ("~/a.mp4", "~/a.mp4"), ("~/my clips/a.mp4", '~/"my clips/a.mp4"')],
    )
    def test_home_directory_is_left_to_the_shell(self, text: str, word: str) -> None:
        """Quotes around a leading ``~`` would turn the home directory into a folder with that name."""
        assert f"--source {word} " in _use_builder(("type", "source", text))["command"]

    @pytest.mark.parametrize(
        ("tracker_id", "name", "text", "error"),
        [
            ("bytetrack", "lost_track_buffer", "-1", "lost_track_buffer must be a whole number of 0 or more"),
            ("bytetrack", "lost_track_buffer", "1e-1", "lost_track_buffer must be a whole number of 0 or more"),
            ("bytetrack", "lost_track_buffer", "1e21", "lost_track_buffer must be a whole number of 0 or more"),
            ("bytetrack", "min_iou_threshold", "1,5", "min_iou_threshold must be a number from 0 to 1"),
            ("cbiou", "buffer_ratio_second", "-0.1", "buffer_ratio_second must be a number of 0 or more"),
            ("cbiou", "buffer_ratio_second", "1e999", "buffer_ratio_second must be a number of 0 or more"),
            (
                "mcbyte",
                "high_conf_det_threshold",
                "0.10",
                "high_conf_det_threshold must be a number above 0.1 and up to 1",
            ),
        ],
    )
    def test_invalid_number_is_kept_and_reported(self, tracker_id: str, name: str, text: str, error: str) -> None:
        """The form never turns a wrong number into another one: it stays in the field and the command."""
        page = _use_builder(("pick", "tracker", tracker_id), ("toggle", "showTrackerOptions"), ("type", name, text))

        assert page["errors"] == [f"# {error}"]
        assert page["fields"][name] == text
        assert text in [word.split("=")[-1] for word in _split_command(page["command"])]

    @pytest.mark.parametrize(
        ("tracker_id", "name", "text"),
        [
            ("bytetrack", "lost_track_buffer", "1000"),
            ("bytetrack", "min_consecutive_frames", "100"),
            ("ocsort", "direction_consistency_weight", "1.5"),
            ("ocsort", "delta_t", "100"),
            ("botsort", "cmc_downscale", "17"),
            ("cbiou", "buffer_ratio_first", "1.25"),
            ("cbiou", "buffer_ratio_second", "1.5"),
            ("mcbyte", "high_conf_det_threshold", "0.105"),
        ],
    )
    def test_number_the_tracker_takes_is_no_error(self, tracker_id: str, name: str, text: str) -> None:
        """A value that the CLI and the constructor accept without a warning reaches the command without an error."""
        page = _use_builder(("pick", "tracker", tracker_id), ("toggle", "showTrackerOptions"), ("type", name, text))

        options, _ = _build_tracker(_split_command(page["command"]))

        assert page["errors"] == []
        assert getattr(options.tracker, name) == float(text)

    def test_step_buttons_go_on_from_large_number(self) -> None:
        """The increase button of a field without a maximum raises a large typed number instead of cutting it."""
        page = _use_builder(
            ("toggle", "showTrackerOptions"),
            ("type", "lost_track_buffer", "1000"),
            ("step", "lost_track_buffer", "increment"),
        )

        assert page["errors"] == []
        assert page["fields"]["lost_track_buffer"] == "1001"

    def test_tracker_limit_applies_to_the_step_buttons(self) -> None:
        """Stepping down stops at the limit of the selected tracker, not at the shared one."""
        steps = [("step", "high_conf_det_threshold", "decrement")] * 20

        page = _use_builder(("toggle", "showTrackerOptions"), ("pick", "tracker", "mcbyte"), *steps)

        assert page["errors"] == []
        assert page["fields"]["high_conf_det_threshold"] == "0.11"

    @pytest.mark.parametrize(
        ("actions", "errors"),
        [
            pytest.param([("type", "video", "source.mp4")], ["output.video must differ from the source"], id="video"),
            pytest.param(
                [("type", "source", "det.txt"), ("type", "mot_results", " det.txt")],
                ["output.mot_results must differ from the source"],
                id="mot-results",
            ),
            pytest.param(
                [("type", "mot_results", "output.mp4")],
                ["output.video and output.mot_results must be different files"],
                id="same-outputs",
            ),
            pytest.param([("type", "mot_results", "results.txt")], [], id="different-files"),
            pytest.param(
                [("type", "source", "clips.v1/frames"), ("type", "video", "clips.v1/frames")], [], id="video-in-source-folder"
            ),
            pytest.param(
                [("type", "source", "frames."), ("type", "video", "frames.")],
                ["output.video must differ from the source"],
                id="video-name-ends-with-dot",
            ),
            pytest.param(
                [("type", "source", "frames"), ("type", "mot_results", "frames")],
                ["output.mot_results must differ from the source"],
                id="mot-results-get-no-extension",
            ),
            pytest.param(
                [("type", "video", "")],
                ["This command saves and shows nothing. Set an output path or turn on display"],
                id="no-output",
            ),
        ],
    )
    def test_output_paths_are_checked(self, actions: list[tuple[str, ...]], errors: list[str]) -> None:
        """An output that would overwrite the source or the other output is an error, and so is no output at all."""
        assert _use_builder(*actions)["errors"] == [f"# {error}" for error in errors]
