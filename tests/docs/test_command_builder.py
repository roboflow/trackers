# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import inspect
import json
import warnings
from dataclasses import asdict
from pathlib import Path
from typing import Any, get_args

import pytest

from trackers import CMCMethod
from trackers.cli._parser import _add_track_arguments, _CLIParser
from trackers.cli.track import DetectionOptions, ShowOptions, _expand_parameter_name, _init_tracker
from trackers.core.base import BaseTracker

# The command builder on the Track Objects page loads this file, so checking it here covers what the page shows.
_DATA_PATH = Path(__file__).resolve().parents[2] / "docs" / "javascripts" / "command_builder.json"
_DATA: dict[str, Any] = json.loads(_DATA_PATH.read_text(encoding="utf-8"))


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
        detection = asdict(DetectionOptions())

        assert _DATA["show"] == asdict(ShowOptions())
        assert _DATA["detection"] == {name: detection[name] for name in _DATA["detection"]}
