# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import builtins
import os
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, Mock

import cv2
import numpy as np
import pytest
import supervision as sv
import yaml

from trackers import frames_from_source
from trackers.cli.__main__ import main
from trackers.cli._parser import _add_track_arguments, _CLIParser
from trackers.cli.track import (
    _EXCLUDED_TRACKER_PARAMETERS,
    DetectionOptions,
    FilterOptions,
    OutputOptions,
    ReIDModelConfig,
    ShowOptions,
    TrackerOptions,
    _abbreviate_parameter_name,
    _abbreviated_tracker_parameters,
    _expand_parameter_name,
    _format_labels,
    _init_annotators,
    _init_tracker,
    _load_reid_model,
    _reid_requested,
    _resolve_class_filter,
    _resolve_track_id_filter,
    _resolve_tracker_kwargs,
    _tracker_options_as_dict,
    track_command,
)
from trackers.core.base import BaseTracker
from trackers.core.botsort.tracker import BoTSORTTracker
from trackers.core.bytetrack.tracker import ByteTrackTracker
from trackers.io._image import _write_image
from trackers.io.paths import _is_same_file
from trackers.reid.config import ReIDConfig
from trackers.utils.cmc import CMC


class TestInitAnnotators:
    @pytest.mark.parametrize(
        "flags,expected_types,has_label_annotator",
        [
            (
                {"boxes": True, "masks": False, "ids": False},
                [sv.BoxAnnotator],
                False,
            ),
            (
                {"boxes": False, "masks": True, "ids": False},
                [sv.MaskAnnotator],
                False,
            ),
            (
                {"boxes": False, "masks": False, "ids": True},
                [],
                True,
            ),
            (
                {"boxes": True, "masks": True, "ids": True},
                [sv.BoxAnnotator, sv.MaskAnnotator],
                True,
            ),
        ],
    )
    def test_creates_annotators_based_on_flags(
        self,
        flags: dict,
        expected_types: list,
        has_label_annotator: bool,
    ) -> None:
        annotators, label_annotator = _init_annotators(ShowOptions(**flags))

        assert len(annotators) == len(expected_types)
        for annotator, expected_type in zip(annotators, expected_types):
            assert isinstance(annotator, expected_type)

        if has_label_annotator:
            assert isinstance(label_annotator, sv.LabelAnnotator)
        else:
            assert label_annotator is None


class TestFormatLabels:
    @pytest.mark.parametrize(
        "detections_kwargs,class_names,label_flags,expected",
        [
            pytest.param(
                {
                    "xyxy": np.array([[0, 0, 10, 10], [20, 20, 30, 30]]),
                    "class_id": np.array([0, 1]),
                },
                ["person", "car"],
                {"labels": True},
                ["person", "car"],
                id="class_names_from_list",
            ),
            pytest.param(
                {
                    "xyxy": np.array([[0, 0, 10, 10]]),
                    "class_id": np.array([5]),
                },
                ["person", "car"],
                {"labels": True},
                ["5"],
                id="fallback_to_class_id_when_out_of_range",
            ),
            pytest.param(
                {
                    "xyxy": np.array([[0, 0, 10, 10]]),
                    "tracker_id": np.array([42]),
                },
                [],
                {"ids": True},
                ["#42"],
                id="tracker_ids_only",
            ),
            pytest.param(
                {
                    "xyxy": np.array([[0, 0, 10, 10]]),
                    "class_id": np.array([0]),
                    "confidence": np.array([0.95]),
                    "tracker_id": np.array([1]),
                },
                ["person"],
                {"ids": True, "labels": True, "confidence": True},
                ["#1 person 0.95"],
                id="combined_id_class_confidence",
            ),
        ],
    )
    def test_generates_labels(
        self,
        detections_kwargs: dict,
        class_names: list[str],
        label_flags: dict,
        expected: list[str],
    ) -> None:
        detections = sv.Detections(**detections_kwargs)
        labels = _format_labels(detections, class_names, ShowOptions(**label_flags))
        assert labels == expected


class TestResolveClassFilter:
    CLASS_NAMES: ClassVar[list[str]] = [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "airplane",
    ]

    @pytest.mark.parametrize(
        "classes_arg,expected",
        [
            pytest.param(None, None, id="none_returns_none"),
            pytest.param([], None, id="empty_returns_none"),
            pytest.param([0, 2], [0, 2], id="integer_ids"),
            pytest.param(["0", "2"], [0, 2], id="quoted_integer_ids"),
            pytest.param(["person", "car"], [0, 2], id="class_names"),
            pytest.param(["person", 2, "motorcycle"], [0, 2, 3], id="mixed_names_and_ids"),
            pytest.param([" person ", " car "], [0, 2], id="whitespace_stripped"),
            pytest.param([99], [99], id="out_of_range_id_kept"),
        ],
    )
    def test_resolves_classes(
        self,
        classes_arg: list[str | int] | None,
        expected: list[int] | None,
    ) -> None:
        result = _resolve_class_filter(classes_arg, self.CLASS_NAMES)
        assert result == expected

    def test_unknown_name_warns_and_skips(self, capsys: pytest.CaptureFixture) -> None:
        result = _resolve_class_filter(["person", "unicorn", "car"], self.CLASS_NAMES)
        assert result == [0, 2]
        assert "unicorn" in capsys.readouterr().err

    def test_all_unknown_names_raise(self) -> None:
        """A filter without one known class is an error, because ``None`` would mean no filter."""
        with pytest.raises(ValueError, match=r"--filters\.classes: 'unicorn', 'dragon'"):
            _resolve_class_filter(["unicorn", "dragon"], self.CLASS_NAMES)


class TestResolveTrackIdFilter:
    @pytest.mark.parametrize(
        "track_ids_arg,expected",
        [
            pytest.param(None, None, id="none_returns_none"),
            pytest.param([], None, id="empty_returns_none"),
            pytest.param([0, 2], [0, 2], id="integer_ids"),
            pytest.param(["0", "2"], [0, 2], id="quoted_integer_ids"),
            pytest.param(["person", 2, "motorcycle"], [2], id="mixed_names_and_ids"),
            pytest.param([" 1 ", " 3 "], [1, 3], id="whitespace_stripped"),
            pytest.param([99], [99], id="out_of_range_id_kept"),
        ],
    )
    def test_resolves_track_ids(
        self,
        track_ids_arg: list[str | int] | None,
        expected: list[int] | None,
    ) -> None:
        result = _resolve_track_id_filter(track_ids_arg)
        assert result == expected

    def test_non_integer_warns_and_skips(self, capsys: pytest.CaptureFixture) -> None:
        result = _resolve_track_id_filter([1, "abc", 3])
        assert result == [1, 3]
        assert "abc" in capsys.readouterr().err

    def test_all_non_integer_raise(self) -> None:
        """A filter without one numeric ID is an error, because ``None`` would mean no filter."""
        with pytest.raises(ValueError, match=r"--filters\.track_ids: 'abc', 'def'"):
            _resolve_track_id_filter(["abc", "def"])


class TestTrackerParameterAbbreviations:
    """Abbreviated CLI parameter names must survive the trip to the constructor.

    ``_init_tracker`` forwards only keys matching the tracker ``__init__`` signature, so a CLI-side rename with no
    matching alias is dropped without an error and the tracker silently keeps its own default. These tests make that
    failure mode visible.
    """

    @pytest.mark.parametrize(
        ("name", "abbreviated"),
        [
            pytest.param("minimum_iou_threshold", "min_iou_threshold", id="minimum_prefix"),
            pytest.param("maximum_age", "max_age", id="maximum_prefix"),
            pytest.param("lost_track_buffer", "lost_track_buffer", id="no_standard_prefix"),
            pytest.param("minimum_iou_threshold_first_assoc", "min_iou_threshold_first_assoc", id="suffix_preserved"),
        ],
    )
    def test_only_standard_leading_tokens_are_abbreviated(self, name: str, abbreviated: str) -> None:
        """Leading minimum_/maximum_ shorten while domain words stay spelled out."""
        assert _abbreviate_parameter_name(name) == abbreviated
        assert _expand_parameter_name(abbreviated) == name

    @pytest.mark.parametrize(
        ("tracker_id", "option_field", "keyword", "value"),
        [
            pytest.param("bytetrack", "min_iou_threshold", "minimum_iou_threshold", 0.42, id="bytetrack_iou"),
            pytest.param("sort", "min_consecutive_frames", "minimum_consecutive_frames", 7, id="sort_frames"),
            pytest.param("ocsort", "min_iou_threshold", "minimum_iou_threshold", 0.33, id="ocsort_iou"),
            pytest.param(
                "botsort",
                "min_iou_threshold_first_assoc",
                "minimum_iou_threshold_first_assoc",
                0.11,
                id="botsort_first_assoc",
            ),
        ],
    )
    def test_short_cli_name_reaches_the_tracker(
        self,
        tracker_id: str,
        option_field: str,
        keyword: str,
        value: float,
    ) -> None:
        """A short CLI parameter is forwarded under its long constructor keyword."""
        options = TrackerOptions(name=tracker_id)
        setattr(options, option_field, value)

        tracker = _init_tracker(options)

        assert getattr(tracker, keyword) == pytest.approx(value)

    def test_registry_parameters_map_bidirectionally_to_option_fields(self) -> None:
        """TrackerOptions fields and the registry union agree in both directions.

        The old version of this test only checked that every ``TrackerOptions``
        field mapped to a known registry parameter — sufficient for a
        hand-maintained dataclass, but vacuous once the fields are generated
        from that same registry. The reverse direction is what actually
        guards against drift: a newly registered tracker parameter that never
        made it into the generated dataclass.
        """
        # ``name`` selects the tracker and ``iou_variant`` aliases ``iou``;
        # neither is a registry parameter under its own field name. Walking
        # ``.items()`` rather than the dict directly matters: it is the
        # override that drops ``iou`` (see ``TrackerParameters.items``),
        # matching what ``_tracker_parameter_union`` itself iterates over.
        accepted = {"name", "iou_variant"}
        registry_names: set[str] = set()
        for tracker_id in BaseTracker._registered_trackers():
            info = BaseTracker._lookup_tracker(tracker_id)
            assert info is not None
            registry_names.update(name for name, _ in info.parameters.items())
        accepted.update(registry_names)

        option_fields = {field.name for field in fields(TrackerOptions)}

        unmatched_fields = [
            name for name in option_fields if name not in accepted and _expand_parameter_name(name) not in accepted
        ]
        unmatched_registry_names = [
            name
            for name in registry_names
            if name not in _EXCLUDED_TRACKER_PARAMETERS and _abbreviate_parameter_name(name) not in option_fields
        ]

        assert unmatched_fields == []
        assert unmatched_registry_names == []

    def test_abbreviation_round_trips_for_every_registry_parameter(self) -> None:
        """Every registry parameter's CLI name expands back to its Python name."""
        for tracker_id in BaseTracker._registered_trackers():
            info = BaseTracker._lookup_tracker(tracker_id)
            assert info is not None
            for python_name, _ in info.parameters.items():
                if python_name in _EXCLUDED_TRACKER_PARAMETERS:
                    continue
                cli_name = _abbreviate_parameter_name(python_name)
                assert _expand_parameter_name(cli_name) == python_name

    def test_mask_rename_is_not_listed_as_a_deprecation(self) -> None:
        """``mask_config`` never shipped under its Python name, so it is not deprecated.

        Pins the deliberate exclusion in ``_abbreviated_tracker_parameters``: warning that ``--tracker.mask_config`` is
        deprecated would be a lie, since no released CLI ever exposed that spelling.
        """
        assert "mask_config" not in _abbreviated_tracker_parameters()

    def test_mask_field_reaches_the_tracker_as_a_dataclass_not_a_dict(self) -> None:
        """``mask`` is forwarded intact, not flattened by ``dataclasses.asdict``.

        Regression guard for the bug ``_init_tracker`` had before it stopped using ``asdict``: that call recurses into
        nested dataclass fields, so ``mask`` would have reached ``McByteTracker`` as a plain ``dict`` instead of the
        ``McByteMaskConfig`` instance it requires.
        """
        from trackers.core.mcbyte.tracker import McByteMaskConfig

        mask_config = McByteMaskConfig(cutie_mem_every=7)
        options = TrackerOptions(name="mcbyte", mask=mask_config)

        raw = _tracker_options_as_dict(options)
        assert raw["mask"] is mask_config

        info = BaseTracker._lookup_tracker("mcbyte")
        assert info is not None
        kwargs, dropped = _resolve_tracker_kwargs(
            {k: v for k, v in raw.items() if k not in ("name", "iou_variant")},
            set(info.parameters),
        )

        assert dropped == []
        assert kwargs["mask_config"] is mask_config

    def test_unsupported_override_is_dropped_with_a_warning(self) -> None:
        """A field the selected tracker does not accept warns instead of vanishing."""
        options = TrackerOptions(name="sort", min_mask_coverage=0.3)

        with pytest.warns(UserWarning, match=r"sort.*--tracker\.min_mask_coverage"):
            tracker = _init_tracker(options)

        assert not hasattr(tracker, "minimum_mask_coverage")


class _FakeReIDModel:
    """Stand-in for ``reid.ReIDModel`` that records its loading kwargs."""

    last_kwargs: ClassVar[dict | None] = None

    @classmethod
    def from_pretrained(cls, **kwargs: object) -> _FakeReIDModel:
        cls.last_kwargs = dict(kwargs)
        return cls()

    def extract_embeddings(self, detections: sv.Detections, frame: np.ndarray) -> np.ndarray:
        return np.zeros((len(detections), 8), dtype=np.float32)


@pytest.fixture
def fake_reid_module(monkeypatch: pytest.MonkeyPatch) -> type[_FakeReIDModel]:
    """Install a fake ``reid`` module so loading needs no checkpoint download."""
    import sys
    from types import ModuleType

    module = ModuleType("reid")
    module.ReIDModel = _FakeReIDModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "reid", module)
    _FakeReIDModel.last_kwargs = None
    return _FakeReIDModel


class TestReIDModelConfig:
    """CLI wiring for optional appearance-encoder loading."""

    def test_model_source_implies_enable(self) -> None:
        """Naming a checkpoint is enough; --reid.enable is not also required."""
        assert _reid_requested(ReIDModelConfig(model="osnet_x1_0_msmt17_combineall"))

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param(ReIDModelConfig(architecture="osnet_x1_0"), id="architecture"),
            pytest.param(ReIDModelConfig(device="cpu"), id="device"),
        ],
    )
    def test_non_default_options_imply_enable(self, options: ReIDModelConfig) -> None:
        assert _reid_requested(options)

    def test_explicit_disable_conflicts_with_model(self) -> None:
        with pytest.raises(ValueError, match="cannot be combined"):
            _reid_requested(ReIDModelConfig(enable=False, model="osnet_x1_0_msmt17_combineall"))

    def test_absent_by_default(self) -> None:
        """Default options leave ReID off, so geometry-only tracking is unchanged."""
        assert not _reid_requested(ReIDModelConfig())

    def test_track_command_rejects_reid_without_source(self, capsys: pytest.CaptureFixture[str]) -> None:
        """The command entry point rejects ReID when MOT input supplies no frames."""
        exit_code = track_command(
            detection=DetectionOptions(mot_file=Path("detections.txt")),
            reid=ReIDModelConfig(enable=True),
        )

        assert exit_code == 1
        assert capsys.readouterr().err == (
            "Error: ReID requires --source (video/webcam/images) so appearance embeddings "
            "can be extracted from frames.\n"
        )

    def test_track_command_reports_conflicting_reid_options(self, capsys: pytest.CaptureFixture[str]) -> None:
        """An encoder together with an explicit disable is a usage error, not a traceback."""
        exit_code = track_command(
            detection=DetectionOptions(mot_file=Path("detections.txt")),
            reid=ReIDModelConfig(enable=False, model="fastreid_mot17_sbs50"),
        )

        assert exit_code == 1
        assert capsys.readouterr().err == (
            "Error: --reid.model cannot be combined with --reid.no_enable or --reid.enable false.\n"
        )

    def test_missing_optional_extra_reports_install_command(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A missing ReID dependency is translated into actionable CLI guidance."""
        import sys
        from types import ModuleType

        monkeypatch.setitem(sys.modules, "reid", ModuleType("reid"))

        with pytest.raises(ValueError) as exc_info:
            _load_reid_model(ReIDModelConfig(enable=True))

        assert str(exc_info.value) == (
            "ReID tracking requires the optional `trackers[reid]` extra.\nInstall with: pip install 'trackers[reid]'"
        )
        assert isinstance(exc_info.value.__cause__, ImportError)

    @pytest.mark.parametrize(
        "load_error",
        [
            pytest.param(OSError("checkpoint unavailable"), id="os_error"),
            pytest.param(ValueError("checkpoint unavailable"), id="value_error"),
            pytest.param(RuntimeError("checkpoint unavailable"), id="runtime_error"),
        ],
    )
    def test_model_load_errors_include_reid_context(
        self,
        load_error: Exception,
        fake_reid_module: type[_FakeReIDModel],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Expected loader failures identify the ReID checkpoint operation."""
        monkeypatch.setattr(fake_reid_module, "from_pretrained", Mock(side_effect=load_error))

        with pytest.raises(ValueError, match="Failed to load ReID model: checkpoint unavailable") as exc_info:
            _load_reid_model(ReIDModelConfig(enable=True))

        assert exc_info.value.__cause__ is load_error

    def test_encoder_reaches_the_tracker(self, fake_reid_module: type[_FakeReIDModel]) -> None:
        """A requested encoder is injected as the tracker's reid_model."""
        tracker = _init_tracker(TrackerOptions(name="botsort"), ReIDModelConfig(enable=True, device="cpu"))

        assert isinstance(tracker, BoTSORTTracker)
        assert isinstance(tracker.reid_model, _FakeReIDModel)
        assert fake_reid_module.last_kwargs is not None
        assert fake_reid_module.last_kwargs["source"] == "fastreid_mot17_sbs50"
        assert fake_reid_module.last_kwargs["device"] == "cpu"

    def test_architecture_is_forwarded(self, fake_reid_module: type[_FakeReIDModel], tmp_path: Path) -> None:
        """Bare weights pass both source and architecture through to the loader."""
        weights = tmp_path / "weights.pth"
        weights.touch()

        _init_tracker(
            TrackerOptions(name="botsort"),
            ReIDModelConfig(model=str(weights), device="cpu", architecture="osnet_x1_0"),
        )

        assert fake_reid_module.last_kwargs is not None
        assert fake_reid_module.last_kwargs["architecture"] == "osnet_x1_0"
        assert fake_reid_module.last_kwargs["source"] == str(weights)

    def test_architecture_requires_model(self, fake_reid_module: type[_FakeReIDModel]) -> None:
        """An architecture with no checkpoint to apply it to is rejected."""
        with pytest.raises(ValueError, match=r"--reid\.architecture requires --reid\.model"):
            _init_tracker(TrackerOptions(name="botsort"), ReIDModelConfig(enable=True, architecture="osnet_x0_25"))

    def test_tracker_without_encoder_support_is_rejected(self, fake_reid_module: type[_FakeReIDModel]) -> None:
        """Requesting ReID on a geometry-only tracker fails loudly."""
        with pytest.raises(ValueError, match=r"--reid\.\* options apply only to a tracker that accepts an encoder"):
            _init_tracker(TrackerOptions(name="bytetrack"), ReIDModelConfig(enable=True))

    def test_transitive_reid_import_error_is_preserved(self, monkeypatch: pytest.MonkeyPatch) -> None:
        original_import = builtins.__import__

        def fail_reid_import(
            name: str,
            global_vars: Mapping[str, object] | None = None,
            local_vars: Mapping[str, object] | None = None,
            fromlist: Sequence[str] | None = None,
            level: int = 0,
        ) -> object:
            if name == "reid":
                raise ImportError("No module named 'broken_dependency'", name="broken_dependency")
            return original_import(name, global_vars, local_vars, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", fail_reid_import)

        with pytest.raises(ImportError, match="broken_dependency") as exc_info:
            _load_reid_model(ReIDModelConfig(enable=True))

        assert exc_info.value.name == "broken_dependency"

    def test_reid_model_is_not_a_cli_flag(self) -> None:
        """The encoder is built from ReIDModelConfig, so it must not become a --tracker flag."""
        assert "reid_model" in _EXCLUDED_TRACKER_PARAMETERS
        assert "reid_model" not in {field.name for field in fields(TrackerOptions)}

    def test_appearance_parameters_stay_cli_reachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The Re-ID config is generated from the tracker constructor."""
        option_fields = {field.name for field in fields(TrackerOptions)}
        assert "reid_config" in option_fields
        assert {"reid_appearance_threshold", "reid_ema_alpha", "reid_proximity_threshold"}.isdisjoint(option_fields)
        config = ReIDConfig(appearance_threshold=0.2)
        monkeypatch.setattr("trackers.cli.track._load_reid_model", lambda _: object())
        tracker = _init_tracker(TrackerOptions(name="botsort", reid_config=config), ReIDModelConfig(enable=True))
        assert isinstance(tracker, BoTSORTTracker)
        assert tracker.reid_config == config

    def test_appearance_config_parses_from_cli(self) -> None:
        parser = _CLIParser()
        _add_track_arguments(parser)
        args = parser.instantiate(parser.parse_args(["--tracker.reid_config.appearance_threshold", "0.2"]))
        assert args.tracker.reid_config == ReIDConfig(appearance_threshold=0.2)

    def test_adaptive_config_parses_from_cli(self) -> None:
        parser = _CLIParser()
        _add_track_arguments(parser)
        args = parser.instantiate(
            parser.parse_args(
                [
                    "--tracker.reid_config.fusion",
                    "adaptive",
                    "--tracker.reid_config.appearance_weight",
                    "1.25",
                    "--tracker.reid_config.adaptive_weight_cap",
                    "1.0",
                    "--tracker.reid_config.appearance_threshold",
                    "0.1",
                ]
            )
        )
        assert args.tracker.reid_config == ReIDConfig(
            fusion="adaptive", appearance_weight=1.25, adaptive_weight_cap=1.0, appearance_threshold=0.1
        )


class TestInitTrackerDetectedFrameRate:
    """``detected_frame_rate`` should seed ``frame_rate`` unless the CLI already overrode it.

    Regression coverage for H-FRAME-RATE-NEVER-PROPAGATED: every tracker's ``frame_rate`` defaults to a hardcoded
    30.0 (see e.g. ``BaseTracker._compute_maximum_frames_without_update``, ``trackers.utils.motion_models``), and
    without this parameter ``_init_tracker`` had no way to fill it in from the source's real fps.
    """

    def test_detected_frame_rate_reaches_the_tracker(self) -> None:
        """A source fps with no explicit ``--tracker.frame_rate`` override reaches the constructor."""
        options = TrackerOptions(name="bytetrack")

        tracker = _init_tracker(options, detected_frame_rate=24.0)

        assert tracker._frame_rate == pytest.approx(24.0)

    def test_explicit_override_wins_over_detected_frame_rate(self) -> None:
        """``--tracker.frame_rate`` set explicitly must not be clobbered by the detected value."""
        options = TrackerOptions(name="bytetrack", frame_rate=60.0)

        tracker = _init_tracker(options, detected_frame_rate=24.0)

        assert tracker._frame_rate == pytest.approx(60.0)

    def test_no_detected_frame_rate_keeps_the_constructor_default(self) -> None:
        """``detected_frame_rate=None`` (unknown source fps, e.g. a webcam) changes nothing."""
        options = TrackerOptions(name="bytetrack")

        tracker = _init_tracker(options, detected_frame_rate=None)

        assert tracker._frame_rate == pytest.approx(30.0)

    @pytest.mark.parametrize("bad_value", [0.0, -24.0, float("nan"), float("inf")])
    def test_non_positive_or_non_finite_detected_frame_rate_is_ignored(self, bad_value: float) -> None:
        """A degenerate probed fps (``<= 0``, non-finite, e.g. a corrupt container) falls back to the tracker default.

        Without the ``math.isfinite`` guard, ``inf``/``nan`` pass the old ``> 0`` check (``inf > 0`` is ``True``) and
        reach the tracker constructor, which raises ``ValueError`` inside
        ``BaseTracker._compute_maximum_frames_without_update`` instead of falling back cleanly.
        """
        options = TrackerOptions(name="bytetrack")

        tracker = _init_tracker(options, detected_frame_rate=bad_value)

        assert tracker._frame_rate == pytest.approx(30.0)

    def test_every_registered_tracker_accepts_frame_rate(self) -> None:
        """Every tracker in the registry accepts ``frame_rate`` today.

        Backs the ``"frame_rate" in accepted`` guard in ``_init_tracker``: that guard exists so a detected value is
        silently skipped for a tracker that has no such parameter, but no registered tracker currently exercises that
        branch — this pins the current registry shape so the guard's dead branch is visible rather than silently
        unreachable forever.
        """
        for tracker_id in BaseTracker._registered_trackers():
            info = BaseTracker._lookup_tracker(tracker_id)
            assert info is not None
            assert "frame_rate" in info.parameters


class TestTrackCommandDetectsSourceFrameRate:
    """``track_command`` must read the source's real fps before building the tracker.

    ``_init_tracker`` used to be called before ``source_info`` (which holds the real fps) even
    existed in this function's scope — the CLI entry point had no way to reach the fix in
    ``TestInitTrackerDetectedFrameRate`` above without first reordering ``track_command`` itself.
    This is the end-to-end wiring check for that reorder: a real (tiny) video written at a
    non-default fps, replayed through ``--detection.mot_file`` so no detection model is needed.
    """

    @staticmethod
    def _write_video(path: Path, fps: float, frame_count: int = 3) -> None:
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (4, 4))
        try:
            for _ in range(frame_count):
                writer.write(np.zeros((4, 4, 3), dtype=np.uint8))
        finally:
            writer.release()

    def test_video_fps_reaches_the_tracker(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The video's real (non-30) fps is what the tracker is built with."""
        video_path = tmp_path / "clip.mp4"
        self._write_video(video_path, fps=24.0)

        detection_file = tmp_path / "dets.txt"
        detection_file.write_text("1,1,1,1,2,2,0.9,-1,-1,-1\n2,1,1,1,2,2,0.9,-1,-1,-1\n")

        real_init_tracker = _init_tracker
        captured: dict[str, float | None] = {}

        def spy_init_tracker(
            params: TrackerOptions | None,  # type: ignore[valid-type]
            reid: ReIDModelConfig | None = None,
            *,
            detected_frame_rate: float | None = None,
        ) -> BaseTracker:
            captured["detected_frame_rate"] = detected_frame_rate
            return real_init_tracker(params, reid, detected_frame_rate=detected_frame_rate)

        monkeypatch.setattr("trackers.cli.track._init_tracker", spy_init_tracker)

        exit_code = track_command(
            source=str(video_path),
            detection=DetectionOptions(mot_file=detection_file),
            tracker=TrackerOptions(name="bytetrack"),
            output=OutputOptions(mot_results=tmp_path / "out.txt"),
        )

        assert exit_code == 0
        assert captured["detected_frame_rate"] == pytest.approx(24.0)

    def test_mot_file_only_run_has_no_detected_frame_rate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No video source at all (pure ``--detection.mot_file`` replay): nothing to detect from."""
        detection_file = tmp_path / "dets.txt"
        detection_file.write_text("1,1,1,1,2,2,0.9,-1,-1,-1\n2,1,1,1,2,2,0.9,-1,-1,-1\n")

        real_init_tracker = _init_tracker
        captured: dict[str, float | None] = {}

        def spy_init_tracker(
            params: TrackerOptions | None,  # type: ignore[valid-type]
            reid: ReIDModelConfig | None = None,
            *,
            detected_frame_rate: float | None = None,
        ) -> BaseTracker:
            captured["detected_frame_rate"] = detected_frame_rate
            return real_init_tracker(params, reid, detected_frame_rate=detected_frame_rate)

        monkeypatch.setattr("trackers.cli.track._init_tracker", spy_init_tracker)

        exit_code = track_command(
            detection=DetectionOptions(mot_file=detection_file),
            tracker=TrackerOptions(name="bytetrack"),
            output=OutputOptions(mot_results=tmp_path / "out.txt"),
        )

        assert exit_code == 0
        assert captured["detected_frame_rate"] is None


def test_mot_results_include_only_confirmed_tracks(tmp_path: Path) -> None:
    """Unconfirmed boxes share ID -1; keep only the confirmed box when a new one appears."""
    detections = tmp_path / "det.txt"
    detections.write_text(
        "1,-1,10,20,30,40,0.90,-1,-1,-1\n"
        "1,-1,80,20,30,40,0.85,-1,-1,-1\n"
        "2,-1,10,20,30,40,0.90,-1,-1,-1\n"
        "2,-1,150,20,30,40,0.85,-1,-1,-1\n",
        encoding="utf-8",
    )
    results = tmp_path / "results.txt"

    exit_code = track_command(
        detection=DetectionOptions(mot_file=detections),
        tracker=TrackerOptions(name="bytetrack", min_consecutive_frames=2),
        output=OutputOptions(mot_results=results),
    )

    assert exit_code == 0
    assert results.read_text(encoding="utf-8").splitlines() == ["2,0,10.00,20.00,30.00,40.00,0.9000,-1,-1,-1"]


class TestTrackCommandInvalidMotFile:
    """A detection file that cannot be loaded ends in an error message instead of a traceback."""

    @pytest.mark.parametrize(
        ("filename", "message"),
        [
            pytest.param("nan-id.txt", "Error: Invalid id in", id="nan-id"),
            pytest.param("large-class.txt", "Error: Invalid class in", id="out-of-range-class"),
            pytest.param("nan-box.txt", "Error: Invalid bb_left in", id="nan-box"),
            pytest.param("missing.txt", "Error: MOT file not found", id="missing-file"),
            pytest.param("folder", "Error: ", id="directory"),
        ],
    )
    def test_reports_error_and_returns_one(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], filename: str, message: str
    ) -> None:
        """The command prints the loader's message to stderr and returns the validation exit code."""
        (tmp_path / "nan-id.txt").write_text("1,nan,1,1,2,2,0.9,-1,-1,-1\n", encoding="utf-8")
        (tmp_path / "large-class.txt").write_text("1,1,1,1,2,2,0.9,1e30,-1,-1\n", encoding="utf-8")
        (tmp_path / "nan-box.txt").write_text("1,1,nan,1,2,2,0.9,-1,-1,-1\n", encoding="utf-8")
        (tmp_path / "folder").mkdir()

        exit_code = track_command(
            detection=DetectionOptions(mot_file=tmp_path / filename),
            tracker=TrackerOptions(name="bytetrack"),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(message)

    def test_corrupt_frame_number_stops_before_tracking(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Without a source, a last frame above the limit is reported and no results file is written."""
        monkeypatch.setattr("trackers.io.mot._MAX_INFERRED_FRAMES", 5)
        mot_file = tmp_path / "det.txt"
        mot_file.write_text("1,-1,1,1,2,2,0.9,-1,-1,-1\n6,-1,1,1,2,2,0.9,-1,-1,-1\n", encoding="utf-8")
        results = tmp_path / "results.txt"

        exit_code = track_command(
            detection=DetectionOptions(mot_file=mot_file),
            tracker=TrackerOptions(name="bytetrack"),
            output=OutputOptions(mot_results=results),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: Invalid frame number in {mot_file}: 6")
        assert not results.exists()


class TestTrackCommandFrameChannelOrder:
    """``track_command`` must give McByte RGB frames when masks are enabled and leave every other run on BGR."""

    @pytest.mark.parametrize(
        ("tracker_name", "enable_mask_manager", "expected_pixel"),
        [
            pytest.param("mcbyte", True, (255, 0, 0), id="mcbyte-masks-rgb"),
            pytest.param("mcbyte", None, (0, 0, 255), id="mcbyte-mask-free-bgr"),
            pytest.param("botsort", None, (0, 0, 255), id="botsort-bgr"),
        ],
    )
    def test_red_source_frame_reaches_the_tracker(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        tracker_name: str,
        enable_mask_manager: bool | None,
        expected_pixel: tuple[int, int, int],
    ) -> None:
        """A pure red source is RGB red for McByte's SAM + Cutie masks and stays BGR for every other run."""
        frame_dir = tmp_path / "frames"
        frame_dir.mkdir()
        red_bgr = np.full((32, 32, 3), (0, 0, 255), dtype=np.uint8)
        for index in (1, 2):
            assert _write_image(frame_dir / f"{index}.png", red_bgr)
        detection_file = tmp_path / "dets.txt"
        detection_file.write_text("1,-1,4,4,8,8,0.9,-1,-1,-1\n2,-1,4,4,8,8,0.9,-1,-1,-1\n")

        mask_manager = Mock()
        mask_manager.get_updated_masks.return_value = None
        monkeypatch.setattr(
            "trackers.core.mcbyte.tracker._build_default_mask_manager", lambda *args, **kwargs: mask_manager
        )
        info = BaseTracker._lookup_tracker(tracker_name)
        assert info is not None
        update = Mock(side_effect=lambda detections, frame: detections)
        monkeypatch.setattr(info.tracker_class, "update", update)

        exit_code = track_command(
            source=str(frame_dir),
            detection=DetectionOptions(mot_file=detection_file),
            tracker=TrackerOptions(name=tracker_name, enable_mask_manager=enable_mask_manager),
            output=OutputOptions(mot_results=tmp_path / "out.txt"),
        )

        assert exit_code == 0
        assert [tuple(call.args[1][0, 0].tolist()) for call in update.call_args_list] == [expected_pixel] * 2

    @pytest.mark.parametrize(
        "mask_oom",
        [
            pytest.param(False, id="masks-active"),
            pytest.param(True, id="masks-disabled-after-oom"),
        ],
    )
    def test_mask_and_camera_motion_receive_correct_frames(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mask_oom: bool
    ) -> None:
        """Exercise RGB mask input and BGR camera-motion input through real McByte updates."""
        frame_dir = tmp_path / "frames"
        frame_dir.mkdir()
        frame_bgr = np.full((32, 32, 3), (0, 0, 255), dtype=np.uint8)
        frame_bgr[:, 16:] = (255, 0, 0)
        for index in range(1, 5):
            assert _write_image(frame_dir / f"{index}.png", frame_bgr)
        detection_file = tmp_path / "dets.txt"
        detection_file.write_text(
            "".join(f"{index},-1,4,4,8,8,0.9,-1,-1,-1\n" for index in range(1, 5)),
            encoding="utf-8",
        )

        mask_manager = Mock()
        mask_manager.get_updated_masks.return_value = None
        if mask_oom:
            mask_manager.get_updated_masks.side_effect = RuntimeError("CUDA out of memory")
        monkeypatch.setattr(
            "trackers.core.mcbyte.tracker._build_default_mask_manager", lambda *args, **kwargs: mask_manager
        )

        original_estimate = CMC.estimate
        motion_frames: list[np.ndarray] = []

        def capture_motion_frame(estimator: CMC, frame: np.ndarray, dets_xyxy: np.ndarray | None = None) -> np.ndarray:
            """Record the frame consumed by the real camera-motion estimator."""
            motion_frames.append(frame.copy())
            return original_estimate(estimator, frame, dets_xyxy)

        monkeypatch.setattr(CMC, "estimate", capture_motion_frame)

        exit_code = track_command(
            source=str(frame_dir),
            detection=DetectionOptions(mot_file=detection_file),
            tracker=TrackerOptions(name="mcbyte", enable_mask_manager=True),
            output=OutputOptions(mot_results=tmp_path / "out.txt"),
        )

        assert exit_code == 0
        mask_calls = mask_manager.get_updated_masks.call_args_list
        assert len(mask_calls) == (3 if mask_oom else 4)
        for call in mask_calls:
            np.testing.assert_array_equal(call.kwargs["frame"], frame_bgr[..., ::-1])
        assert len(motion_frames) == 4
        for frame in motion_frames:
            np.testing.assert_array_equal(frame, frame_bgr)


class _FakeCapture:
    """A ``cv2.VideoCapture`` stand-in that yields some frames and then fails every read."""

    readable_frames: ClassVar[int] = 5
    frame_count: ClassVar[float] = 0.0
    opened: ClassVar[bool] = True
    error_at_end: ClassVar[BaseException | type[BaseException] | None] = None

    def __init__(self, source: str | int) -> None:
        self._reads = 0

    def isOpened(self) -> bool:
        return self.opened

    def get(self, prop: int) -> float:
        return self.frame_count if prop == cv2.CAP_PROP_FRAME_COUNT else 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._reads == self.readable_frames:
            if self.error_at_end is not None:
                raise self.error_at_end
            return False, None
        self._reads += 1
        return True, np.zeros((32, 32, 3), dtype=np.uint8)

    def release(self) -> None:
        """Match the ``cv2.VideoCapture`` interface."""


class _FakeDetectionModel:
    """A detection model that reports one low and one high confidence box on every frame."""

    class_names: ClassVar[list[str]] = ["person", "car"]

    def __call__(self, frame: np.ndarray) -> list[Mock]:
        detections = sv.Detections(
            xyxy=np.array([[2, 2, 10, 10], [16, 16, 28, 28]], dtype=np.float32),
            confidence=np.array([0.3, 0.9], dtype=np.float32),
            class_id=np.array([0, 1]),
        )
        return [Mock(to_supervision=Mock(return_value=detections))]


def _write_mot_file(
    path: Path, confidences: Sequence[float] = (0.9,), frame_count: int = 5, class_ids: Sequence[int] | None = None
) -> Path:
    """Write one well separated box per confidence on every frame, of class 0 unless ``class_ids`` says otherwise."""
    if class_ids is None:
        class_ids = [0] * len(confidences)
    path.write_text(
        "".join(
            f"{frame},-1,{40 * column + 1},1,8,8,{confidence},{class_id},-1,-1\n"
            for frame in range(1, frame_count + 1)
            for column, (confidence, class_id) in enumerate(zip(confidences, class_ids, strict=True))
        ),
        encoding="utf-8",
    )
    return path


def _write_image_folder(path: Path, frame_count: int = 5) -> Path:
    """Write black PNG frames numbered from 1."""
    path.mkdir()
    for index in range(1, frame_count + 1):
        assert _write_image(path / f"{index}.png", np.zeros((32, 32, 3), dtype=np.uint8))
    return path


def _fake_window(*, quit_requested: bool) -> MagicMock:
    """Return a display window stand-in that needs no screen."""
    window = MagicMock(quit_requested=quit_requested)
    window.__enter__.return_value = window
    window.__exit__.return_value = None
    return window


def _written_confidences(results: Path) -> set[float]:
    """Return the distinct confidence values in a MOT results file."""
    return {float(line.split(",")[6]) for line in results.read_text(encoding="utf-8").splitlines()}


class TestTrackCommandFiltersThatMatchNothing:
    """A filter without one valid entry stops the run instead of tracking everything."""

    @pytest.mark.parametrize(
        ("use_mot_file", "filters", "message"),
        [
            pytest.param(True, FilterOptions(classes=["person"]), "Only numeric class IDs work", id="mot-class-name"),
            pytest.param(True, FilterOptions(track_ids=["abc"]), "--filters.track_ids", id="mot-track-id"),
            pytest.param(False, FilterOptions(classes=["unicorn", "dragon"]), "'unicorn', 'dragon'", id="model-class"),
        ],
    )
    def test_reports_error_and_writes_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        use_mot_file: bool,
        filters: FilterOptions,
        message: str,
    ) -> None:
        """The command names the bad entries, exits 1 and does not create the results file."""
        monkeypatch.setattr("trackers.cli.track._init_model", lambda *args, **kwargs: _FakeDetectionModel())
        mot_file = _write_mot_file(tmp_path / "det.txt") if use_mot_file else None
        results = tmp_path / "results.txt"

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions(mot_file=mot_file),
            filters=filters,
            output=OutputOptions(mot_results=results),
        )

        error_lines = [line for line in capsys.readouterr().err.splitlines() if line.startswith("Error: ")]
        assert exit_code == 1
        assert len(error_lines) == 1
        assert message in error_lines[0]
        assert not results.exists()

    @pytest.mark.parametrize(
        "filters",
        [
            pytest.param(FilterOptions(classes=["person", 0]), id="classes"),
            pytest.param(FilterOptions(track_ids=["person", 0]), id="track-ids"),
        ],
    )
    def test_partly_valid_filter_warns_and_continues(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], filters: FilterOptions
    ) -> None:
        """The invalid entry is only reported; the valid one still excludes the second box, of class 1 and track 1."""
        results = tmp_path / "results.txt"
        mot_file = _write_mot_file(tmp_path / "det.txt", confidences=(0.9, 0.8), class_ids=(0, 1))

        exit_code = track_command(
            detection=DetectionOptions(mot_file=mot_file),
            filters=filters,
            output=OutputOptions(mot_results=results),
        )

        assert exit_code == 0
        assert "Warning: " in capsys.readouterr().err
        assert _written_confidences(results) == {0.9}


class TestTrackCommandLostSource:
    """A live source that ends by itself is a failure, while a finished recording is a success."""

    @pytest.mark.parametrize(
        ("source", "readable_frames"),
        [
            *[
                (source, readable_frames)
                for source in (
                    "0",
                    "rtsp://camera/stream",
                    "rtmp://camera/live",
                    "udp://127.0.0.1:1234",
                    "srt://127.0.0.1:1234",
                )
                for readable_frames in (5, 0)
            ],
            ("http://camera/live.mjpg", 0),
        ],
    )
    def test_dropped_live_source_exits_with_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str,
        readable_frames: int,
    ) -> None:
        """The run exits 1, reports the loss, and keeps the rows written before it."""
        monkeypatch.chdir(tmp_path)  # a folder named `0` in the working directory would be read instead of the webcam
        monkeypatch.setattr(_FakeCapture, "readable_frames", readable_frames)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        results = tmp_path / "results.txt"

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),  # confirms boxes on the first frame, so every frame gives a row
            output=OutputOptions(mot_results=results),
        )

        captured = capsys.readouterr()
        assert exit_code == 1
        assert f"lost after {readable_frames} frame" in captured.err
        assert "(source lost)" in captured.out
        assert len(results.read_text(encoding="utf-8").splitlines()) == readable_frames

    def test_dropped_live_source_leaves_a_playable_video(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The annotated video is closed properly, so it holds every frame seen before the loss."""
        video = tmp_path / "out.mp4"
        with monkeypatch.context() as patch:
            patch.setattr(cv2, "VideoCapture", _FakeCapture)
            exit_code = track_command(
                source="rtsp://camera/stream",
                detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
                output=OutputOptions(video=video),
            )

        assert exit_code == 1
        assert len(list(frames_from_source(video))) == 5

    @pytest.mark.parametrize(
        ("source", "frame_count"),
        [
            pytest.param("https://host/clip.mp4", 5.0, id="http-recording"),
            pytest.param("clip.mp4", 5.0, id="local-file"),
            pytest.param("clip.mp4", 0.0, id="local-file-of-unknown-length"),
        ],
    )
    def test_finished_recording_is_a_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str, frame_count: float
    ) -> None:
        """Reaching the end of a finite video exits 0, also when it is served over HTTP."""
        monkeypatch.setattr(_FakeCapture, "frame_count", frame_count)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
        )

        assert exit_code == 0

    @pytest.mark.parametrize(
        ("source", "frame_count"),
        [
            pytest.param("clip.mp4", 12.0, id="local-file"),
            pytest.param("clip.mp4", 0.0, id="local-file-of-unknown-length"),
            pytest.param("https://host/clip.mp4", 12.0, id="http-recording"),
        ],
    )
    def test_recording_without_readable_frame_exits_with_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str,
        frame_count: float,
    ) -> None:
        """A recording that opens but gives no frame, such as one with damaged data, is not a finished run."""
        monkeypatch.setattr(_FakeCapture, "readable_frames", 0)
        monkeypatch.setattr(_FakeCapture, "frame_count", frame_count)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
        )

        captured = capsys.readouterr()
        assert exit_code == 1
        assert captured.err.startswith("Error: No frame could be read from the source.")
        assert "✗" in captured.out

    @pytest.mark.parametrize("stop_with", ["quit-key", "ctrl-c", "ctrl-c-while-connecting"])
    def test_stopping_a_live_source_is_a_success(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], stop_with: str
    ) -> None:
        """The quit key and Ctrl+C are user decisions, not a lost source."""
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        if stop_with == "ctrl-c":
            monkeypatch.setattr(_FakeCapture, "error_at_end", KeyboardInterrupt)
        elif stop_with == "ctrl-c-while-connecting":
            monkeypatch.setattr(_FakeCapture, "isOpened", Mock(side_effect=KeyboardInterrupt))
        else:
            monkeypatch.setattr("trackers.cli.track._DisplayWindow", lambda: _fake_window(quit_requested=True))

        exit_code = track_command(
            source="rtsp://camera/stream",
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
            display=stop_with == "quit-key",
        )

        assert exit_code == 0
        assert "lost" not in capsys.readouterr().err

    @pytest.mark.parametrize(
        ("source", "reported_frames", "stop_with", "warning"),
        [
            pytest.param("https://host/clip.mp4", 12.0, None, "5 of 12 reported frames", id="network-short"),
            pytest.param("https://host/clip.mp4", 5.0, None, None, id="network-complete"),
            pytest.param("https://host/clip.mp4", 3.0, None, None, id="network-longer-than-reported"),
            pytest.param("https://host/clip.mp4", 12.0, "ctrl-c", None, id="network-ctrl-c"),
            pytest.param("https://host/clip.mp4", 12.0, "quit-key", None, id="network-quit-key"),
            pytest.param("https://host/clip.mp4", 0.0, None, "did not report its length", id="https-unknown-length"),
            pytest.param("HTTP://host/clip", 0.0, None, "did not report its length", id="http-unknown-length"),
            pytest.param("https://host/clip.mp4", 0.0, "ctrl-c", None, id="unknown-length-ctrl-c"),
            pytest.param("https://host/clip.mp4", 0.0, "quit-key", None, id="unknown-length-quit-key"),
            pytest.param("clip.mp4", 12.0, None, None, id="local-short"),
        ],
    )
    def test_network_recording_that_may_be_incomplete_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str,
        reported_frames: float,
        stop_with: str | None,
        warning: str | None,
    ) -> None:
        """Five frames arrive.

        Fewer than reported is worth a warning, not an error, as reports can be approximate. So is an unknown length,
        because a finished recording then looks like a lost camera.
        """
        monkeypatch.setattr(_FakeCapture, "frame_count", reported_frames)
        monkeypatch.setattr(_FakeCapture, "error_at_end", KeyboardInterrupt if stop_with == "ctrl-c" else None)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        monkeypatch.setattr("trackers.cli.track._DisplayWindow", lambda: _fake_window(quit_requested=True))

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
            display=stop_with == "quit-key",
        )

        captured = capsys.readouterr()
        warnings = [line for line in captured.err.splitlines() if line.startswith("Warning: ")]
        assert exit_code == 0
        assert "(source lost)" not in captured.out
        assert len(warnings) == (warning is not None)
        assert all("ended after 5 " in line and str(warning) in line for line in warnings)

    @pytest.mark.parametrize(
        ("failure", "message", "rows"),
        [
            pytest.param("stream-read-error", "Error: Failed while reading from capture source", 5, id="stream"),
            pytest.param("vanished-file", "Error: Cannot open video/capture source: 'clip.mp4'", 0, id="vanished-file"),
            pytest.param("corrupt-image", "Error: Failed to read image: ", 2, id="corrupt-image"),
        ],
    )
    def test_failure_while_reading_frames_exits_with_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        failure: str,
        message: str,
        rows: int,
    ) -> None:
        """The run exits 1 with one error instead of a traceback, and keeps the rows written before it."""
        source = {"stream-read-error": "rtsp://camera/stream", "vanished-file": "clip.mp4"}.get(failure)
        if failure == "stream-read-error":
            monkeypatch.setattr(_FakeCapture, "error_at_end", cv2.error("decoder failed"))
            monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        elif failure == "vanished-file":
            opened_once = Mock(side_effect=[_FakeCapture("clip.mp4"), Mock(isOpened=Mock(return_value=False))])
            monkeypatch.setattr(cv2, "VideoCapture", opened_once)
        else:
            folder = _write_image_folder(tmp_path / "frames")
            (folder / "3.png").write_bytes(b"not an image")
            source = str(folder)
        results = tmp_path / "results.txt"

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),  # confirms boxes on the first frame, so every frame gives a row
            output=OutputOptions(mot_results=results),
        )

        captured = capsys.readouterr()
        assert exit_code == 1
        assert captured.err.startswith(message)
        assert captured.err.count("Error: ") == 1
        assert ("decoder failed" in captured.err) is (failure == "stream-read-error")
        assert "(source lost)" in captured.out
        assert len(results.read_text(encoding="utf-8").splitlines()) == rows

    @pytest.mark.parametrize("error", [ValueError("bug"), RuntimeError("bug"), OSError("bug"), cv2.error("bug")])
    @pytest.mark.parametrize("failing", ["tracker", "model"])
    def test_tracker_and_model_errors_are_not_reported_as_source_errors(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        failing: str,
        error: Exception,
    ) -> None:
        """Error types that frame reading can raise still propagate, and do not blame the source, from elsewhere."""
        model = Mock(side_effect=error) if failing == "model" else _FakeDetectionModel()
        monkeypatch.setattr("trackers.cli.track._init_model", lambda *args, **kwargs: model)
        if failing == "tracker":
            monkeypatch.setattr(ByteTrackTracker, "update", Mock(side_effect=error))

        with pytest.raises(type(error), match="bug"):
            track_command(source=str(_write_image_folder(tmp_path / "frames")))

        progress = capsys.readouterr().out
        assert "(failed)" in progress
        assert "source lost" not in progress


class TestTrackCommandWithoutOutput:
    """A run whose results go nowhere says so."""

    @pytest.mark.parametrize(
        ("with_source", "kept", "warns"),
        [
            pytest.param(True, None, True, id="frames-nothing"),
            pytest.param(False, None, True, id="mot-only-nothing"),
            pytest.param(True, "mot_results", False, id="frames-mot-results"),
            pytest.param(False, "mot_results", False, id="mot-only-mot-results"),
            pytest.param(True, "video", False, id="frames-video"),
            pytest.param(True, "display", False, id="frames-display"),
        ],
    )
    def test_warns_only_when_nothing_is_kept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        with_source: bool,
        kept: str | None,
        warns: bool,
    ) -> None:
        """The run still succeeds, and stderr warns only if no output was requested."""
        monkeypatch.setattr("trackers.cli.track._DisplayWindow", lambda: _fake_window(quit_requested=False))

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")) if with_source else None,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(
                video=tmp_path / "out.mp4" if kept == "video" else None,
                mot_results=tmp_path / "results.txt" if kept == "mot_results" else None,
            ),
            display=kept == "display",
        )

        assert exit_code == 0
        assert ("Warning: No output was requested" in capsys.readouterr().err) is warns

    def test_warning_precedes_processing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The warning is already printed when the first frame reaches the tracker."""
        monkeypatch.setattr(ByteTrackTracker, "update", Mock(side_effect=RuntimeError("first frame")))

        with pytest.raises(RuntimeError, match="first frame"):
            track_command(detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")))

        assert "Warning: No output was requested" in capsys.readouterr().err


class TestTrackCommandSourceAndOutputMistakes:
    """A missing source or an existing output ends in an error message instead of a traceback."""

    @pytest.mark.parametrize(
        ("source", "message"),
        [
            pytest.param("missing.mp4", "Error: Cannot open", id="missing-file"),
            pytest.param("empty", "Error: No supported image files", id="empty-folder"),
        ],
    )
    def test_unreadable_source_stops_before_the_model_loads(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str,
        message: str,
    ) -> None:
        """The command exits 1 without loading a detection model or creating the results file."""
        load_model = Mock(return_value=_FakeDetectionModel())
        monkeypatch.setattr("trackers.cli.track._init_model", load_model)
        (tmp_path / "empty").mkdir()
        results = tmp_path / "results.txt"

        exit_code = track_command(source=str(tmp_path / source), output=OutputOptions(mot_results=results))

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(message)
        load_model.assert_not_called()
        assert not results.exists()

    def test_unlistable_image_folder(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """An image folder without list permission exits 1 with one error and creates no results file."""
        folder = _write_image_folder(tmp_path / "frames")
        mot_file = _write_mot_file(tmp_path / "det.txt")
        monkeypatch.setattr(Path, "iterdir", Mock(side_effect=PermissionError("not allowed")))
        results = tmp_path / "results.txt"

        exit_code = track_command(
            source=str(folder),
            detection=DetectionOptions(mot_file=mot_file),
            output=OutputOptions(mot_results=results),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: Cannot read source {folder}: ")
        assert not results.exists()

    @pytest.mark.parametrize("source", ["7", "rtsp://camera/stream"])
    def test_unreachable_live_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], source: str
    ) -> None:
        """A webcam or stream that cannot be opened exits 1 and leaves no empty results file."""
        monkeypatch.chdir(tmp_path)  # a folder named `7` in the working directory would be read instead of the webcam
        monkeypatch.setattr(_FakeCapture, "opened", False)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        results = tmp_path / "results.txt"

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=results),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith("Error: Cannot open")
        assert not results.exists()

    @pytest.mark.parametrize("output_name", ["video", "mot_results"])
    def test_existing_output_is_kept(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], output_name: str
    ) -> None:
        """Without the overwrite option the command exits 1 and does not touch the existing file."""
        existing = tmp_path / "existing.mp4"
        existing.write_text("keep me", encoding="utf-8")

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(
                video=existing if output_name == "video" else None,
                mot_results=existing if output_name == "mot_results" else None,
            ),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: Output file '{existing}' already exists")
        assert existing.read_text(encoding="utf-8") == "keep me"

    def test_image_folder_with_a_numeric_name_is_not_a_webcam(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An existing folder named ``0`` is read, and no camera is opened."""
        _write_image_folder(tmp_path / "0")
        monkeypatch.chdir(tmp_path)
        open_capture = Mock(side_effect=_FakeCapture)
        monkeypatch.setattr(cv2, "VideoCapture", open_capture)

        exit_code = track_command(
            source="0",
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
        )

        assert exit_code == 0
        open_capture.assert_not_called()

    @pytest.mark.parametrize("overwrite", [True, False], ids=["overwrite", "no-overwrite"])
    @pytest.mark.parametrize(
        ("source", "video", "mot_results", "options"),
        [
            pytest.param("clip.mp4", "clip.mp4", None, "--output.video and --source", id="video-source"),
            pytest.param("clip.mp4", "clip", None, "--output.video and --source", id="video-source-suffix-added"),
            pytest.param(
                "clip.mp4", "new/../clip.mp4", None, "--output.video and --source", id="video-source-spelling"
            ),
            pytest.param("clip.mp4", "symlink.mp4", None, "--output.video and --source", id="video-source-symlink"),
            pytest.param("clip.mp4", "hardlink.mp4", None, "--output.video and --source", id="video-source-hard-link"),
            pytest.param("file:clip.mp4", "clip.mp4", None, "--output.video and --source", id="video-source-file-url"),
            pytest.param("folder/output.mp4", "folder", None, "--output.video and --source", id="video-folder-source"),
            pytest.param("clip.mp4", None, "clip.mp4", "--output.mot_results and --source", id="results-source"),
            pytest.param("frames", None, "frames", "--output.mot_results and --source", id="results-source-folder"),
            pytest.param(None, None, "det.txt", "--output.mot_results and --detection.mot_file", id="results-mot-file"),
            pytest.param("clip.mp4", "det.txt", None, "--output.video and --detection.mot_file", id="video-mot-file"),
            pytest.param("clip.mp4", "new/a", "new/a.mp4", "--output.mot_results and --output.video", id="outputs"),
        ],
    )
    def test_output_that_is_also_an_input_or_the_other_output_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str | None,
        video: str | None,
        mot_results: str | None,
        options: str,
        overwrite: bool,
    ) -> None:
        """The command names both options, exits 1, and neither changes nor creates a file or folder."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        _write_image_folder(tmp_path / "frames", frame_count=1)
        (tmp_path / "folder").mkdir()
        (tmp_path / "folder" / "output.mp4").write_bytes(b"other input")
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"input")
        try:
            if video == "symlink.mp4":
                (tmp_path / video).symlink_to(clip)
            elif video == "hardlink.mp4":
                (tmp_path / video).hardlink_to(clip)
        except OSError as exc:
            pytest.skip(f"Links are unavailable: {exc}")
        mot_file = _write_mot_file(Path("det.txt"))

        def contents() -> dict[Path, bytes | None]:
            return {path: path.read_bytes() if path.is_file() else None for path in tmp_path.rglob("*")}

        before = contents()

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=mot_file),
            output=OutputOptions(
                video=Path(video) if video else None,
                mot_results=Path(mot_results) if mot_results else None,
                overwrite=overwrite,
            ),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: {options} are the same file: ")
        assert contents() == before

    @pytest.mark.parametrize("overwrite", [True, False], ids=["overwrite", "no-overwrite"])
    @pytest.mark.parametrize(
        ("option", "output"),
        [
            pytest.param("video", "frames/1.png", id="video-frame"),
            pytest.param("mot_results", "frames/1.png", id="results-frame"),
            pytest.param("video", "frames/9.PNG", id="video-new-image-in-the-folder"),
            pytest.param("mot_results", "frames/9.png", id="results-new-image-in-the-folder"),
            pytest.param("mot_results", "link.txt", id="results-link-to-a-frame"),
        ],
    )
    def test_output_that_is_a_frame_of_the_source_folder_is_rejected(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], option: str, output: str, overwrite: bool
    ) -> None:
        """The command names the option, exits 1, and leaves the folder as it was."""
        folder = _write_image_folder(tmp_path / "frames", frame_count=2)
        if output == "link.txt":
            try:
                (tmp_path / output).symlink_to(folder / "1.png")
            except OSError as exc:
                pytest.skip(f"Links are unavailable: {exc}")
        before = {path: path.read_bytes() for path in folder.iterdir()}

        exit_code = track_command(
            source=str(folder),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(
                video=tmp_path / output if option == "video" else None,
                mot_results=tmp_path / output if option == "mot_results" else None,
                overwrite=overwrite,
            ),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: --output.{option} is an image in the --source folder: ")
        assert {path: path.read_bytes() for path in folder.iterdir()} == before

    @pytest.mark.parametrize(
        ("source", "output"),
        [
            pytest.param("frames", "new/../alias.txt", id="hard-link-past-missing-folder"),
            pytest.param("frames/%d.png", "frames/1.png", id="numbered-pattern"),
        ],
    )
    def test_frame_reached_indirectly_is_kept(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str, output: str
    ) -> None:
        """A frame stays protected behind a hard link and a missing folder, and in a numbered source pattern."""
        folder = _write_image_folder(tmp_path / "frames", frame_count=2)
        try:
            (tmp_path / "alias.txt").hardlink_to(folder / "1.png")
        except OSError as exc:
            pytest.skip(f"Links are unavailable: {exc}")
        before = {path: path.read_bytes() for path in folder.iterdir()}

        exit_code = track_command(
            source=str(tmp_path / source),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / output, overwrite=True),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith("Error: --output.mot_results is an image in the --source folder: ")
        assert {path: path.read_bytes() for path in folder.iterdir()} == before

    @pytest.mark.parametrize(
        ("video", "mot_results", "message"),
        [
            pytest.param(
                "out.mp4", "out.mp4/output.mp4", "--output.mot_results is inside --output.video", id="results-in-video"
            ),
            pytest.param(
                "out", "out.mp4/output.mp4", "--output.mot_results is inside --output.video", id="suffix-added-to-video"
            ),
            pytest.param(
                "clip.mp4", "clip.mp4/tracks.txt", "--output.mot_results is inside --output.video", id="video-is-file"
            ),
            pytest.param(
                "run.v1",
                "run.v1/output.mp4",
                "--output.mot_results is inside --output.video",
                id="results-named-like-video-in-dotted-folder",
            ),
            pytest.param("out/a.mp4", "out", "--output.video is inside --output.mot_results", id="video-in-results"),
            pytest.param("folder", None, "Output path 'folder/output.mp4' is a folder", id="video-is-folder"),
            pytest.param(None, "folder", "Output path 'folder' is a folder", id="results-is-folder"),
        ],
    )
    @pytest.mark.parametrize("overwrite", [True, False], ids=["overwrite", "no-overwrite"])
    def test_output_path_used_as_folder_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        video: str | None,
        mot_results: str | None,
        message: str,
        overwrite: bool,
    ) -> None:
        """An output file cannot also be the folder of the other output, or an existing folder.

        OpenCV would then write the video to `output.mp4` inside that folder, a path that was never checked.
        """
        monkeypatch.chdir(tmp_path)
        _write_image_folder(tmp_path / "frames", frame_count=1)
        (tmp_path / "folder" / "output.mp4").mkdir(parents=True)
        (tmp_path / "clip.mp4").write_bytes(b"earlier video")
        mot_file = _write_mot_file(tmp_path / "det.txt")
        before = set(tmp_path.rglob("*"))

        exit_code = track_command(
            source="frames",
            detection=DetectionOptions(mot_file=mot_file),
            output=OutputOptions(
                video=Path(video) if video else None,
                mot_results=Path(mot_results) if mot_results else None,
                overwrite=overwrite,
            ),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.replace("\\", "/").startswith(f"Error: {message}")
        assert set(tmp_path.rglob("*")) == before

    @pytest.mark.parametrize(
        ("names", "source", "output"),
        [
            pytest.param(["1.webp", "2.webp"], "frames", "frames/result.webp", id="new-webp-in-webp-folder"),
            pytest.param(["1.webp", "2.webp"], "frames", "frames/result.png", id="new-png-in-webp-folder"),
            pytest.param(["1.png", "1.webp"], "frames/%d.webp", "frames/1.webp", id="webp-frame-of-numbered-source"),
        ],
    )
    def test_webp_that_could_be_read_is_kept(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], names: list[str], source: str, output: str
    ) -> None:
        """A `.webp` output is refused where the run, or the next run over the folder, reads it as a frame."""
        (tmp_path / "frames").mkdir()
        for name in names:
            assert _write_image(tmp_path / "frames" / name, np.zeros((32, 32, 3), dtype=np.uint8))
        before = {path: path.read_bytes() for path in (tmp_path / "frames").iterdir()}

        exit_code = track_command(
            source=str(tmp_path / source),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=tmp_path / output, overwrite=True),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith("Error: --output.mot_results is an image in the --source folder: ")
        assert {path: path.read_bytes() for path in (tmp_path / "frames").iterdir()} == before

    @pytest.mark.parametrize("output", ["frames/result.webp", "frames/notes.webp"])
    def test_webp_beside_other_images_takes_results(self, tmp_path: Path, output: str) -> None:
        """A folder source skips `.webp` files beside other images, so results may go to one."""
        folder = _write_image_folder(tmp_path / "frames", frame_count=2)
        (folder / "notes.webp").write_bytes(b"not a frame")

        exit_code = track_command(
            source=str(folder),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),  # confirms boxes on the first frame, so every frame gives a row
            output=OutputOptions(mot_results=tmp_path / output, overwrite=True),
        )

        assert exit_code == 0
        assert _written_confidences(tmp_path / output) == {0.9}

    def test_video_link_to_folder_that_results_create_holds_video(self, tmp_path: Path) -> None:
        """A link to a folder that does not exist yet stands for `output.mp4` in it once the results create it."""
        try:
            (tmp_path / "alias.mp4").symlink_to("runs", target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"Links are unavailable: {exc}")
        results = tmp_path / "runs" / "tracks.txt"

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),
            output=OutputOptions(video=tmp_path / "alias.mp4", mot_results=results),
        )

        assert exit_code == 0
        assert _written_confidences(results) == {0.9}
        assert len(list(frames_from_source(tmp_path / "runs" / "output.mp4"))) == 5

    def test_results_in_missing_folder_named_like_video_do_not_move_video(self, tmp_path: Path) -> None:
        """`--output.video out` writes `out.mp4`, also when the results create a folder `out` during the run.

        Resolving the option again after that folder exists would give `out/output.mp4`, the results file.
        """
        results = tmp_path / "out" / "output.mp4"

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),  # confirms boxes on the first frame, so every frame gives a row
            output=OutputOptions(video=tmp_path / "out", mot_results=results),
        )

        assert exit_code == 0
        assert _written_confidences(results) == {0.9}
        assert len(list(frames_from_source(tmp_path / "out.mp4"))) == 5

    def test_numbered_source_in_folder_without_list_permission_stays_refused(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The names such a source reads are unknown, so no output is written that could be one of its frames."""
        folder = _write_image_folder(tmp_path / "frames", frame_count=2)
        for index in (1, 2):  # names that are not numbered MOT frames
            (folder / f"{index}.png").rename(folder / f"frame_{index:04d}.png")
        victim = folder / "frame_0002.png"
        try:
            (tmp_path / "alias.txt").hardlink_to(victim)
        except OSError as exc:
            pytest.skip(f"Links are unavailable: {exc}")
        before = victim.read_bytes()
        folder.chmod(0o111)
        try:
            if os.access(folder, os.R_OK):
                pytest.skip("Folder permissions cannot be restricted")
            exit_code = track_command(
                source=str(folder / "frame_%04d.png"),
                detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
                output=OutputOptions(mot_results=tmp_path / "alias.txt", overwrite=True),
            )
        finally:
            folder.chmod(0o755)

        assert exit_code == 1
        assert capsys.readouterr().err.startswith("Error: ")
        assert victim.read_bytes() == before

    @pytest.mark.parametrize("folder", ["runs", "run.v1", "run.mp4", "RUN.MP4"])
    def test_video_goes_into_missing_folder_that_holds_the_results(self, tmp_path: Path, folder: str) -> None:
        """`--output.video runs` writes `runs/output.mp4` when the results create the folder `runs`."""
        results = tmp_path / folder / "tracks.txt"

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),
            output=OutputOptions(video=tmp_path / folder, mot_results=results),
        )

        assert exit_code == 0
        assert _written_confidences(results) == {0.9}
        assert len(list(frames_from_source(tmp_path / folder / "output.mp4"))) == 5

    @pytest.mark.skipif(os.name == "nt", reason="Windows does not allow a colon in a file name")
    @pytest.mark.parametrize(
        ("source", "output", "message"),
        [
            pytest.param("file:frames", "file:frames/1.png", "is an image in the --source folder", id="image-folder"),
            pytest.param("file:clip.mp4", "file:clip.mp4", "and --source are the same file", id="video-file"),
        ],
    )
    def test_input_with_literal_name_like_file_url_is_kept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str,
        output: str,
        message: str,
    ) -> None:
        """A source that really is named `file:...` is protected under that name, also with the overwrite option."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        _write_image_folder(Path("file:frames"), frame_count=2)
        Path("file:clip.mp4").write_bytes(b"input")
        before = Path(output).read_bytes()

        exit_code = track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(mot_results=Path(output), overwrite=True),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: --output.mot_results {message}: ")
        assert Path(output).read_bytes() == before

    @pytest.mark.skipif(os.name == "nt", reason="Windows does not allow a colon in a file name")
    def test_video_output_with_name_like_file_url_keeps_file_without_prefix(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """`--output.video file:clip.mp4` writes a file of that name, while FFmpeg alone would replace `clip.mp4`."""
        monkeypatch.chdir(tmp_path)
        _write_image_folder(tmp_path / "frames")
        clip = tmp_path / "clip.mp4"
        clip.write_bytes(b"keep me")

        exit_code = track_command(
            source="frames",
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(video=Path("file:clip.mp4")),
        )

        assert exit_code == 0
        assert clip.read_bytes() == b"keep me"
        assert (tmp_path / "file:clip.mp4").stat().st_size > 0

    @pytest.mark.parametrize("option", ["video", "mot_results"])
    def test_output_targeted_by_dangling_image_link_is_rejected(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], option: str
    ) -> None:
        """Creating the output would turn the link into a frame of the source, so nothing is created."""
        folder = _write_image_folder(tmp_path / "frames", frame_count=2)
        output = tmp_path / "result.out"
        try:
            (folder / "3.png").symlink_to(output)
        except OSError as exc:
            pytest.skip(f"Links are unavailable: {exc}")

        exit_code = track_command(
            source=str(folder),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            output=OutputOptions(
                video=output if option == "video" else None, mot_results=output if option == "mot_results" else None
            ),
        )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: --output.{option} is an image in the --source folder: ")
        assert not output.exists()

    @pytest.mark.parametrize(
        ("video", "mot_results"),
        [
            pytest.param("result.mp4", "RESULT.mp4", id="file-name"),
            pytest.param("new/result.mp4", "NEW/result.mp4", id="folder-name"),
        ],
    )
    def test_outputs_differing_only_in_case_follow_file_system(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], video: str, mot_results: str
    ) -> None:
        """The file system of the outputs decides: one file on most macOS and Windows disks, two files on Linux."""
        (tmp_path / "case").touch()
        ignores_case = (tmp_path / "CASE").exists()
        frames = _write_image_folder(tmp_path / "frames")
        mot_file = _write_mot_file(tmp_path / "det.txt")
        before = set(tmp_path.rglob("*"))

        exit_code = track_command(
            source=str(frames),
            detection=DetectionOptions(mot_file=mot_file),
            output=OutputOptions(video=tmp_path / video, mot_results=tmp_path / mot_results),
        )

        created = {path for path in set(tmp_path.rglob("*")) - before if path.is_file()}
        assert exit_code == int(ignores_case)
        assert ("are the same file" in capsys.readouterr().err) is ignores_case
        assert created == (set() if ignores_case else {tmp_path / video, tmp_path / mot_results})

    @pytest.mark.parametrize("ignores_case", [True, False])
    def test_file_system_decides_about_case(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignores_case: bool
    ) -> None:
        """Both answers of the file system are followed on every platform."""
        monkeypatch.setattr(os.path, "normcase", str.lower)  # as on Windows, where a folder can be case-sensitive
        monkeypatch.setattr("trackers.io.paths._names_one_file", lambda *args: ignores_case)

        assert _is_same_file(tmp_path / "new" / "a.txt", tmp_path / "new" / "A.txt") is ignores_case
        assert not _is_same_file(tmp_path / "new" / "a.txt", tmp_path / "new" / "b.txt")

    @pytest.mark.parametrize("is_one_file", [True, False])
    def test_existing_files_differing_in_case_are_compared_by_identity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_one_file: bool
    ) -> None:
        """`Clip.mp4` and `clip.mp4` are two files in a case-sensitive folder, also on Windows."""
        monkeypatch.setattr(os.path, "normcase", str.lower)  # as on Windows
        monkeypatch.setattr(os.path, "samefile", lambda *args: is_one_file)

        assert _is_same_file(tmp_path / "Clip.mp4", tmp_path / "clip.mp4") is is_one_file

    @pytest.mark.parametrize(
        ("source", "video", "mot_results", "written"),
        [
            pytest.param("frames", "frames", None, ["frames/output.mp4"], id="video-inside-the-source-folder"),
            pytest.param("frames", None, "frames/out.txt", ["frames/out.txt"], id="results-inside-the-source-folder"),
            pytest.param("0", None, "0", ["0"], id="results-named-like-the-webcam"),
            pytest.param("frames", "out", "out.txt", ["out.mp4", "out.txt"], id="outputs-that-differ-in-suffix"),
        ],
    )
    def test_similar_but_separate_paths_are_accepted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        source: str,
        video: str | None,
        mot_results: str | None,
        written: list[str],
    ) -> None:
        """Paths that only look alike do not stop the run."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(cv2, "VideoCapture", _FakeCapture)
        _write_image_folder(tmp_path / "frames")

        track_command(
            source=source,
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="cbiou"),  # confirms boxes on the first frame, so every frame gives a row
            output=OutputOptions(
                video=Path(video) if video else None, mot_results=Path(mot_results) if mot_results else None
            ),
        )

        assert "same file" not in capsys.readouterr().err
        assert all((tmp_path / name).stat().st_size > 0 for name in written)


class TestTrackCommandConfidenceThreshold:
    """The threshold applies to a model; for MOT rows it is ignored until 2.10.0 and warns when set."""

    @pytest.mark.parametrize("with_source", [True, False], ids=["frames", "mot-only"])
    @pytest.mark.parametrize(
        ("arguments", "config", "warns"),
        [
            pytest.param([], {}, False, id="unset"),
            pytest.param(["--detection.confidence", "0.5"], {}, True, id="explicit-model-default"),
            pytest.param([], {"confidence": 0.9}, True, id="config-file"),
            pytest.param([], {"confidence": None}, False, id="config-file-null"),
        ],
    )
    def test_mot_rows_are_all_kept(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recwarn: pytest.WarningsRecorder,
        with_source: bool,
        arguments: list[str],
        config: dict[str, float | None],
        warns: bool,
    ) -> None:
        """Every row is kept, as in 2.7.2, and only a run that sets the threshold is told it will filter."""
        config_file = tmp_path / "run.yaml"
        config_file.write_text(yaml.dump({"detection": config}), encoding="utf-8")
        mot_file = _write_mot_file(tmp_path / "det.txt", confidences=(0.3, 0.5, 0.9))
        results = tmp_path / "results.txt"
        source = ["--source", str(_write_image_folder(tmp_path / "frames"))] if with_source else []
        outputs = ["--detection.mot_file", str(mot_file), "--output.mot_results", str(results)]
        # SORT confirms low-confidence boxes too, so only the threshold could remove a row.
        tracker = ["--tracker", "sort", "--tracker.min_consecutive_frames", "1"]
        monkeypatch.setattr(
            "sys.argv", ["trackers", "track", "--config", str(config_file), *source, *arguments, *tracker, *outputs]
        )

        exit_code = main()

        assert exit_code == 0
        assert _written_confidences(results) == {0.3, 0.5, 0.9}
        messages = [str(w.message) for w in recwarn if w.category is FutureWarning]
        assert any("from 2.10.0 it filters these rows" in message for message in messages) is warns

    @pytest.mark.parametrize(
        ("confidence", "expected"),
        [pytest.param(None, {0.9}, id="default"), pytest.param(0.2, {0.3, 0.9}, id="explicit")],
    )
    def test_model_detections_use_the_default_threshold(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confidence: float | None, expected: set[float]
    ) -> None:
        """A model run without the option still drops detections below 0.5."""
        monkeypatch.setattr("trackers.cli.track._init_model", lambda *args, **kwargs: _FakeDetectionModel())
        results = tmp_path / "results.txt"

        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions() if confidence is None else DetectionOptions(confidence=confidence),
            tracker=TrackerOptions(name="sort", min_consecutive_frames=1),
            output=OutputOptions(mot_results=results),
        )

        assert exit_code == 0
        assert _written_confidences(results) == expected


class TestTrackCommandPassesFramesOnlyWhenUsed:
    """Frames reach a tracker only if one of its enabled features reads them."""

    @pytest.mark.parametrize("tracker_name", BaseTracker._registered_trackers())
    def test_default_run_has_no_unused_frame_warning(
        self, tmp_path: Path, recwarn: pytest.WarningsRecorder, tracker_name: str
    ) -> None:
        """No tracker complains about a frame that the user never asked to pass."""
        exit_code = track_command(
            source=str(_write_image_folder(tmp_path / "frames")),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name=tracker_name),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
        )

        assert exit_code == 0
        assert not [warning for warning in recwarn if "received a frame argument" in str(warning.message)]

    @pytest.mark.parametrize(
        ("tracker", "reid", "gets_frame"),
        [
            pytest.param(TrackerOptions(name="bytetrack"), None, False, id="bytetrack"),
            pytest.param(TrackerOptions(name="ocsort"), None, False, id="ocsort-default"),
            pytest.param(TrackerOptions(name="ocsort", enable_cmc=True), None, True, id="ocsort-cmc"),
            pytest.param(TrackerOptions(name="botsort", enable_cmc=False), None, False, id="botsort-no-cmc"),
            pytest.param(
                TrackerOptions(name="botsort", enable_cmc=False), ReIDModelConfig(enable=True), True, id="botsort-reid"
            ),
        ],
    )
    def test_enabled_features_decide(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        tracker: TrackerOptions,  # type: ignore[valid-type]
        reid: ReIDModelConfig | None,
        gets_frame: bool,
    ) -> None:
        """Camera motion compensation and ReID get the frame; a geometry-only run gets ``None``."""
        monkeypatch.setattr("trackers.cli.track._load_reid_model", lambda reid: Mock())
        info = BaseTracker._lookup_tracker(tracker.name)  # type: ignore[attr-defined]
        assert info is not None
        update = Mock(side_effect=lambda detections, frame: detections)
        monkeypatch.setattr(info.tracker_class, "update", update)

        track_command(
            source=str(_write_image_folder(tmp_path / "frames", frame_count=1)),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=tracker,
            reid=reid,
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
        )

        assert (update.call_args.args[1] is not None) is gets_frame

    def test_tracker_from_outside_the_package_gets_the_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A user-registered tracker may read frames in ways this package does not know, so it gets them unchanged."""
        monkeypatch.setattr(BaseTracker, "_registry", dict(BaseTracker._registry))
        received: list[np.ndarray | None] = []

        class ExternalTracker(ByteTrackTracker):
            tracker_id = "external_test"

            def update(
                self, detections: sv.Detections, frame: np.ndarray | None = None, timestamp: float | None = None
            ) -> sv.Detections:
                received.append(frame)
                return super().update(detections, timestamp=timestamp)

        image = np.full((32, 32, 3), (10, 20, 30), dtype=np.uint8)
        (tmp_path / "frames").mkdir()
        assert _write_image(tmp_path / "frames" / "1.png", image)

        exit_code = track_command(
            source=str(tmp_path / "frames"),
            detection=DetectionOptions(mot_file=_write_mot_file(tmp_path / "det.txt")),
            tracker=TrackerOptions(name="external_test"),
            output=OutputOptions(mot_results=tmp_path / "results.txt"),
        )

        assert exit_code == 0
        assert len(received) == 1
        np.testing.assert_array_equal(received[0], image)
