# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import supervision as sv

from trackers.cli._parser import _add_track_arguments, _CLIParser
from trackers.cli.track import (
    _EXCLUDED_TRACKER_PARAMETERS,
    DetectionOptions,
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
from trackers.io._image import _write_image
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

    def test_all_unknown_names_returns_none(self, capsys: pytest.CaptureFixture) -> None:
        result = _resolve_class_filter(["unicorn", "dragon"], self.CLASS_NAMES)
        assert result is None
        assert "unicorn" in capsys.readouterr().err


class TestResolveTrackIdFilter:
    @pytest.mark.parametrize(
        "track_ids_arg,expected",
        [
            pytest.param(None, None, id="none_returns_none"),
            pytest.param([], None, id="empty_returns_none"),
            pytest.param([0, 2], [0, 2], id="integer_ids"),
            pytest.param(["0", "2"], [0, 2], id="quoted_integer_ids"),
            pytest.param(["person", "car"], None, id="words_returns_none"),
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

    def test_all_non_integer_returns_none(self, capsys: pytest.CaptureFixture) -> None:
        result = _resolve_track_id_filter(["abc", "def"])
        assert result is None
        assert "abc" in capsys.readouterr().err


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
