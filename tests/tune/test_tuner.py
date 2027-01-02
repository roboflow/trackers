# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import errno
import locale
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
import supervision as sv

import trackers.tune.tuner as tuner_module
from trackers import BoTSORTTracker, ByteTrackTracker
from trackers.eval.mot_classes import MOTClassConfig, MOTClassPreset
from trackers.eval.results import (
    BenchmarkResult,
    CLEARMetrics,
    HOTAMetrics,
    IdentityMetrics,
    SequenceResult,
)
from trackers.tune.tuner import (
    Tuner,
    _CachedReIDEncoder,
    _create_optuna_study,
    _default_trial_params,
    _extract_metric,
)

optuna = pytest.importorskip("optuna")


_MOT_LINE = "1,-1,10,20,100,80,0.9,1\n"


def _make_benchmark_result(
    mota: float = 0.75,
    hota: float | None = None,
    idf1: float | None = None,
) -> BenchmarkResult:
    clear = CLEARMetrics(
        MOTA=mota,
        MOTP=0.8,
        MODA=0.76,
        CLR_Re=0.8,
        CLR_Pr=0.9,
        MTR=0.7,
        PTR=0.2,
        MLR=0.1,
        sMOTA=0.72,
        CLR_TP=100,
        CLR_FN=20,
        CLR_FP=10,
        IDSW=5,
        MT=7,
        PT=2,
        ML=1,
        Frag=3,
    )
    hota_metrics = (
        HOTAMetrics(
            HOTA=hota,
            DetA=0.7,
            AssA=0.65,
            DetRe=0.72,
            DetPr=0.85,
            AssRe=0.68,
            AssPr=0.9,
            LocA=0.78,
            OWTA=0.69,
            HOTA_TP=1000,
            HOTA_FN=300,
            HOTA_FP=200,
        )
        if hota is not None
        else None
    )
    identity_metrics = (
        IdentityMetrics(IDF1=idf1, IDR=0.7, IDP=0.8, IDTP=90, IDFN=15, IDFP=10) if idf1 is not None else None
    )
    return BenchmarkResult(
        sequences={},
        aggregate=SequenceResult(
            sequence="COMBINED",
            CLEAR=clear,
            HOTA=hota_metrics,
            Identity=identity_metrics,
        ),
    )


def _setup_dirs(tmp_path: Path) -> tuple[Path, Path]:
    gt_dir = tmp_path / "gt"
    gt_dir.mkdir()
    (gt_dir / "seq1.txt").write_text(_MOT_LINE)

    det_dir = tmp_path / "det"
    det_dir.mkdir()
    (det_dir / "seq1.txt").write_text(_MOT_LINE)

    return gt_dir, det_dir


@pytest.mark.parametrize(
    "metric,make_kwargs,expected",
    [
        ("MOTA", {"mota": 0.75}, 0.75),
        ("HOTA", {"hota": 0.62}, 0.62),
        ("IDF1", {"idf1": 0.71}, 0.71),
    ],
)
def test_extract_metric(metric: str, make_kwargs: dict, expected: float) -> None:
    result = _make_benchmark_result(**make_kwargs)
    assert _extract_metric(result, metric) == pytest.approx(expected)


@pytest.mark.parametrize("metric", ["NONEXISTENT", "HOTA"])
def test_extract_metric_raises(metric: str) -> None:
    # Default result has no HOTA/Identity families — both should raise
    result = _make_benchmark_result()
    with pytest.raises(ValueError, match=r"not found in BenchmarkResult\.aggregate"):
        _extract_metric(result, metric)


class TestDefaultTrialParams:
    def test_bytetrack_defaults_match_init(self) -> None:
        assert ByteTrackTracker.search_space is not None
        defaults = _default_trial_params(ByteTrackTracker, ByteTrackTracker.search_space)
        assert defaults["lost_track_buffer"] == 30
        assert defaults["track_activation_threshold"] == 0.7
        assert defaults["minimum_iou_threshold"] == 0.1
        assert defaults["high_conf_det_threshold"] == 0.6
        assert defaults["minimum_consecutive_frames"] == 2


class TestTunerGroundTruthValidation:
    def test_invalid_ground_truth_fails_before_tracking(self, tmp_path: Path) -> None:
        """Reject an unnamed class before running the first tuning trial."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq1.txt").write_text("1,1,10,20,100,80,1,-1,-1,-1\n")

        with patch(
            "trackers.tune.tuner._run_tracker_on_detections", wraps=tuner_module._run_tracker_on_detections
        ) as tracking:
            with pytest.raises(ValueError, match=r"seq1\.txt has classes \[-1\]"):
                Tuner("bytetrack", gt_dir, det_dir, n_trials=1).run()

        tracking.assert_not_called()


class TestTunerFixedParams:
    def test_fixed_params_merged_into_best_result(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)

        with (
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
        ):
            tuner = Tuner(
                "bytetrack",
                gt_dir,
                det_dir,
                n_trials=1,
                enqueue_defaults=False,
                fixed_params={"frame_rate": 25.0},
                fixed_defaults=["lost_track_buffer"],
            )
            best = tuner.run()

        assert best["frame_rate"] == 25.0
        assert best["lost_track_buffer"] == 30

    def test_raises_when_enable_cmc_without_images(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        with pytest.raises(ValueError, match=r"images_dir"):
            Tuner(
                "botsort",
                gt_dir,
                det_dir,
                fixed_params={"enable_cmc": True},
            )

    def test_raises_on_unknown_fixed_param(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        with pytest.raises(ValueError, match=r"Unknown tracker parameter"):
            Tuner("bytetrack", gt_dir, det_dir, fixed_params={"not_a_param": 1})

    def test_fixed_params_excluded_from_tunable_search_space(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner(
            "bytetrack",
            gt_dir,
            det_dir,
            fixed_params={"lost_track_buffer": 42},
        )
        assert "lost_track_buffer" in tuner._search_space
        assert "lost_track_buffer" not in tuner._tunable_search_space
        assert tuner._fixed_params["lost_track_buffer"] == 42

    def test_fixed_defaults_use_constructor_values_and_are_not_tuned(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner(
            "botsort",
            gt_dir,
            det_dir,
            fixed_defaults=["lost_track_buffer", "minimum_iou_threshold_unconfirmed_assoc"],
            fixed_params={"enable_cmc": False},
        )
        assert tuner._fixed_params["lost_track_buffer"] == 30
        assert tuner._fixed_params["minimum_iou_threshold_unconfirmed_assoc"] == 0.3
        assert "lost_track_buffer" not in tuner._tunable_search_space
        assert "minimum_iou_threshold_unconfirmed_assoc" not in tuner._tunable_search_space

    def test_explicit_fixed_param_overrides_fixed_default(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner(
            "bytetrack",
            gt_dir,
            det_dir,
            fixed_defaults=["lost_track_buffer"],
            fixed_params={"lost_track_buffer": 42},
        )
        assert tuner._fixed_params["lost_track_buffer"] == 42

    def test_fixed_defaults_reject_unknown_name(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        with pytest.raises(ValueError, match="Unknown tracker parameter"):
            Tuner("bytetrack", gt_dir, det_dir, fixed_defaults=["not_a_param"])


class TestTunerInit:
    def test_raises_for_unknown_tracker(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        with pytest.raises(ValueError, match=r"not registered"):
            Tuner("nonexistent_tracker", gt_dir, det_dir)

    def test_raises_for_tracker_without_search_space(self, tmp_path: Path) -> None:
        from trackers.core.base import BaseTracker

        class _NoSearchSpaceTracker(BaseTracker):
            tracker_id = "_test_no_ss"
            search_space = None

            def update(self, detections):  # type: ignore[override]
                return detections

            def reset(self) -> None:
                pass

        gt_dir, det_dir = _setup_dirs(tmp_path)
        try:
            with pytest.raises(ValueError, match=r"does not define a search_space"):
                Tuner("_test_no_ss", gt_dir, det_dir)
        finally:
            BaseTracker._registry.pop("_test_no_ss", None)

    def test_raises_when_no_sequences_found(self, tmp_path: Path) -> None:
        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        with pytest.raises(ValueError, match=r"No sequences found"):
            Tuner("bytetrack", gt_dir, det_dir)

    def test_valid_init_stores_attributes(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=10)
        assert tuner._tracker_id == "bytetrack"
        assert tuner._objective_metric == "MOTA"
        assert tuner._metrics == ["CLEAR"]
        assert tuner._n_trials == 10
        assert tuner._sequences == ["seq1"]

    def test_seqmap_filters_sequences(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (det_dir / "seq2.txt").write_text(_MOT_LINE)
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text("seq1\n")
        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap)
        assert tuner._sequences == ["seq1"]

    @pytest.mark.parametrize("content", ["seq1\nseq2\n", "name\nseq1\nseq2\n"], ids=["bare", "header"])
    def test_seqmap_with_utf8_bom_keeps_first_sequence_name(self, tmp_path: Path, content: str) -> None:
        """A byte order mark saved by some editors is not part of the first sequence name or header."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq2.txt").write_text(_MOT_LINE)
        (det_dir / "seq2.txt").write_text(_MOT_LINE)
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(content, encoding="utf-8-sig")

        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap)

        assert tuner._sequences == ["seq1", "seq2"]

    @pytest.mark.parametrize(
        "content",
        [
            pytest.param("  # note\nseq1\nseq2\n", id="space-top"),
            pytest.param("seq1\n  # note\nseq2\n", id="space-between"),
            pytest.param("\t# note\nseq1\nseq2\n", id="tab-top"),
            pytest.param("seq1\n\t# note\nseq2\n", id="tab-between"),
        ],
    )
    def test_seqmap_skips_indented_comments(self, tmp_path: Path, content: str) -> None:
        """An indented comment line is a comment, not a sequence name."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq2.txt").write_text(_MOT_LINE)
        (det_dir / "seq2.txt").write_text(_MOT_LINE)
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(content)

        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap)

        assert tuner._sequences == ["seq1", "seq2"]

    def test_seqmap_splits_unicode_line_separator(self, tmp_path: Path) -> None:
        """A Unicode line separator divides two sequence names."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq2.txt").write_text(_MOT_LINE)
        (det_dir / "seq2.txt").write_text(_MOT_LINE)
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text("seq1\u2028seq2\n", encoding="utf-8-sig")

        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap)

        assert tuner._sequences == ["seq1", "seq2"]

    @pytest.mark.parametrize(
        "template",
        [
            pytest.param("{det_dir}/seq1", id="absolute"),
            pytest.param("../det/seq1", id="parent"),
            pytest.param("..", id="parent-only"),
            pytest.param("nested/../../det/seq1", id="parent-inside"),
            pytest.param("nested\\..\\..\\det\\seq1", id="windows-parent-inside"),
            pytest.param("\\det\\seq1", id="windows-root"),
            pytest.param("C:\\det\\seq1", id="windows-absolute"),
            pytest.param("C:seq1", id="windows-drive"),
            pytest.param("nested/C:/det/seq1", id="windows-drive-inside"),
            pytest.param(".. /det/seq1", id="windows-parent-trailing-space"),
            pytest.param("nested\\.. \\.. . \\det\\seq1", id="windows-parent-inside-trailing-space"),
            pytest.param(".../det/seq1", id="windows-dots-only"),
        ],
    )
    def test_seqmap_path_cannot_overwrite_detections(self, tmp_path: Path, template: str) -> None:
        """A sequence map entry that can lead out of its folder is rejected, and the detection file is unchanged."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        detection_file = det_dir / "seq1.txt"
        original = detection_file.read_bytes()
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(template.format(det_dir=det_dir.as_posix()) + "\n")

        with pytest.raises(ValueError, match=r"seqmap\.txt"):
            Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap, n_trials=1, seed=0).run()

        assert detection_file.read_bytes() == original

    def test_missing_seqmap_preserves_os_error_details(self, tmp_path: Path) -> None:
        """A missing sequence map reports the OS error number and requested filename."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        seqmap = tmp_path / "missing-seqmap.txt"

        with pytest.raises(FileNotFoundError) as error:
            Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap)

        assert error.value.errno == errno.ENOENT
        assert error.value.filename == str(seqmap)

    def test_hidden_detection_files_are_skipped(self, tmp_path: Path) -> None:
        """Skip hidden metadata and hidden sequences even when ground truth exists."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (det_dir / "._seq1.txt").write_text(_MOT_LINE)
        (gt_dir / ".seq2.txt").write_text(_MOT_LINE)
        (det_dir / ".seq2.txt").write_text(_MOT_LINE)
        tuner = Tuner("bytetrack", gt_dir, det_dir)
        assert tuner._sequences == ["seq1"]

    @pytest.mark.parametrize(
        "objective,initial_metrics,expected_metrics",
        [
            ("HOTA", ["CLEAR"], ["CLEAR", "HOTA"]),
            ("IDF1", ["CLEAR"], ["CLEAR", "Identity"]),
            ("MOTA", ["CLEAR"], ["CLEAR"]),
            ("HOTA", ["CLEAR", "HOTA"], ["CLEAR", "HOTA"]),
        ],
    )
    def test_auto_adds_required_metric_family(
        self,
        tmp_path: Path,
        objective: str,
        initial_metrics: list[str],
        expected_metrics: list[str],
    ) -> None:
        """Tuner auto-adds the metric family required by the objective."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner("bytetrack", gt_dir, det_dir, metrics=initial_metrics, objective=objective)
        assert tuner._metrics == expected_metrics

    def test_objective_normalized_to_uppercase(self, tmp_path: Path) -> None:
        """Objective string is normalized to uppercase regardless of input case."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner("bytetrack", gt_dir, det_dir, objective="mota")
        assert tuner._objective_metric == "MOTA"


class TestTunerClassConfig:
    """`class_config` selects the ground-truth class rules that score every trial."""

    @pytest.mark.parametrize(
        ("class_config", "other_class", "expected_mota"),
        [
            pytest.param("mot17", 6, 0.0, id="mot17"),
            pytest.param("mot20", 6, 0.5, id="mot20"),
            pytest.param(MOTClassConfig(distractor_classes=(6,)), 6, 0.5, id="custom"),
            pytest.param(MOTClassConfig(distractor_classes=(0,)), 0, 0.5, id="custom-class-below-one"),
        ],
    )
    def test_distractor_classes_change_the_objective(
        self,
        tmp_path: Path,
        class_config: MOTClassPreset | MOTClassConfig,
        other_class: int,
        expected_mota: float,
    ) -> None:
        """A tracked object of another class is a false positive unless the configuration names it as a distractor.

        Class 0 also passes the check before the trials only when that check uses the same configuration.
        """
        gt_dir, det_dir = _setup_dirs(tmp_path)
        boxes = ("10,20,100,80", "500,500,100,80")
        (gt_dir / "seq1.txt").write_text(
            "".join(f"{frame},1,{boxes[0]},1,1\n{frame},2,{boxes[1]},1,{other_class}\n" for frame in (1, 2))
        )
        (det_dir / "seq1.txt").write_text("".join(f"{frame},-1,{box},0.9,1\n" for frame in (1, 2) for box in boxes))

        tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=1, seed=0, class_config=class_config)
        tuner.run()

        assert tuner.study is not None
        assert tuner.study.best_value == pytest.approx(expected_mota)


class TestTunerGroundTruthLayout:
    """Tuner accepts ground truth in the `{seq}/gt/gt.txt` layout."""

    @pytest.mark.parametrize("template", ["{seq}/gt/gt.txt", "{seq}.txt"])
    @pytest.mark.parametrize("name", ["train/seq1", "train\\seq1", "./seq1"])
    def test_seqmap_accepts_nested_names(self, tmp_path: Path, template: str, name: str) -> None:
        """A sequence map entry with a folder is tuned as in evaluation, and no input file changes."""
        gt_file = tmp_path / "gt" / template.format(seq=name)
        det_file = tmp_path / "det" / f"{name}.txt"
        for file in (gt_file, det_file):
            file.parent.mkdir(parents=True)
            file.write_text(_MOT_LINE + "2,-1,10,20,100,80,0.9,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(f"{name}\n")
        inputs = {path: path.read_bytes() for path in tmp_path.rglob("*.txt")}

        tuner = Tuner("bytetrack", tmp_path / "gt", tmp_path / "det", seqmap=seqmap, n_trials=1, seed=0)
        tuner.run()

        assert tuner.study is not None
        assert tuner.study.best_value == pytest.approx(0.5)
        assert {path: path.read_bytes() for path in tmp_path.rglob("*.txt")} == inputs

    def test_runs_trial_with_seqmap_in_mot_ground_truth_root(self, tmp_path: Path) -> None:
        """A root-level sequence map does not prevent tuning on nested ground truth."""
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        (det_dir / "seq1.txt").write_text(_MOT_LINE + "2,-1,10,20,100,80,0.9,1\n")
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / "seq1" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        seqmap = gt_dir / "seqmap.txt"
        seqmap.write_text("name\nseq1\n")

        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap, n_trials=1, seed=0)
        tuner.run()

        assert tuner.study is not None
        assert len(tuner.study.trials) == 1
        assert tuner.study.best_value == pytest.approx(0.5)

    def test_runs_trial_with_seqmap_named_like_a_sequence_in_ground_truth_root(self, tmp_path: Path) -> None:
        """A sequence map named ``{seq}.txt`` in the ground-truth root is not scored as that sequence's ground truth."""
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        (det_dir / "seq1.txt").write_text(_MOT_LINE + "2,-1,10,20,100,80,0.9,1\n")
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / "seq1" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        seqmap = gt_dir / "seq1.txt"
        seqmap.write_text("name\nseq1\n")

        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap, n_trials=1, seed=0)
        tuner.run()

        assert tuner.study is not None
        assert len(tuner.study.trials) == 1
        assert tuner.study.best_value == pytest.approx(0.5)

    @pytest.mark.parametrize(
        "replacement",
        [
            pytest.param("seq1\n", id="removed-sequence"),
            pytest.param("seq1\nseq2\nseq3\n", id="added-sequence"),
        ],
    )
    def test_trials_score_the_initial_seqmap_selection(self, tmp_path: Path, replacement: str) -> None:
        """Editing the map after construction cannot change the subset scored by the study."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq1.txt").write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        (gt_dir / "seq2.txt").write_text("1,1,500,500,100,80,1,1\n2,1,500,500,100,80,1,1\n")
        (gt_dir / "seq3.txt").write_bytes((gt_dir / "seq1.txt").read_bytes())
        detections = _MOT_LINE + "2,-1,10,20,100,80,0.9,1\n"
        (det_dir / "seq1.txt").write_text(detections)
        (det_dir / "seq2.txt").write_text(detections)
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text("seq1\nseq2\n")
        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap, n_trials=1, seed=0)

        seqmap.write_text(replacement)
        tuner.run()

        assert tuner.study is not None
        assert tuner.study.best_value == pytest.approx(0.0)

    def test_resaving_a_colliding_seqmap_keeps_nested_ground_truth(self, tmp_path: Path) -> None:
        """An atomic save of identical map bytes leaves the selected ground-truth file intact."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (det_dir / "seq1.txt").write_text(_MOT_LINE + "2,-1,10,20,100,80,0.9,1\n")
        gt_file = gt_dir / "seq1" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        seqmap = gt_dir / "seq1.txt"
        seqmap.write_text("name\nseq1\n")
        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap, n_trials=1, seed=0)
        replacement = gt_dir / "map.tmp"
        replacement.write_bytes(seqmap.read_bytes())

        replacement.replace(seqmap)
        tuner.run()

        assert tuner.study is not None
        assert tuner.study.best_value == pytest.approx(0.5)

    def test_runs_trial_with_locale_encoded_seqmap(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A CP1252 comment does not prevent tuning an otherwise ASCII sequence selection."""
        monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=False: "cp1252")
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq1.txt").write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        (det_dir / "seq1.txt").write_text(_MOT_LINE + "2,-1,10,20,100,80,0.9,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_bytes("# café\nseq1\n".encode("cp1252"))

        tuner = Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap, n_trials=1, seed=0)
        tuner.run()

        assert tuner.study is not None
        assert tuner.study.best_value == pytest.approx(0.5)

    def test_reports_seqmap_as_missing_ground_truth(self, tmp_path: Path) -> None:
        """A sequence map that is the only ``{seq}.txt`` candidate is reported missing instead of parsed later."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        seqmap = gt_dir / "seq1.txt"
        seqmap.write_text("seq1\n")

        with pytest.raises(FileNotFoundError, match=r"Missing ground-truth files for selected sequences: .*seq1\.txt"):
            Tuner("bytetrack", gt_dir, det_dir, seqmap=seqmap)

    def test_accepts_mot_layout_ground_truth(self, tmp_path: Path) -> None:
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        (det_dir / "seq1.txt").write_text(_MOT_LINE)
        gt_dir = tmp_path / "gt"
        (gt_dir / "seq1" / "gt").mkdir(parents=True)
        (gt_dir / "seq1" / "gt" / "gt.txt").write_text(_MOT_LINE)

        tuner = Tuner("bytetrack", gt_dir, det_dir)

        assert tuner._sequences == ["seq1"]

    def test_reports_missing_ground_truth_at_mot_layout_path(self, tmp_path: Path) -> None:
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        (det_dir / "seq1.txt").write_text(_MOT_LINE)
        (det_dir / "seq2.txt").write_text(_MOT_LINE)
        gt_dir = tmp_path / "gt"
        (gt_dir / "seq1" / "gt").mkdir(parents=True)
        (gt_dir / "seq1" / "gt" / "gt.txt").write_text(_MOT_LINE)

        with pytest.raises(FileNotFoundError, match=r"seq2.*gt\.txt"):
            Tuner("bytetrack", gt_dir, det_dir)


class TestTunerSeed:
    def test_create_optuna_study_uses_seeded_sampler(self) -> None:
        with patch.object(optuna, "create_study", wraps=optuna.create_study) as mock_create:
            study = _create_optuna_study(optuna, "bytetrack", 42)
        sampler = mock_create.call_args.kwargs["sampler"]
        assert isinstance(sampler, optuna.samplers.TPESampler)
        assert isinstance(study.sampler, optuna.samplers.TPESampler)

    def test_create_optuna_study_without_seed_uses_default_sampler(self) -> None:
        with patch.object(optuna, "create_study", wraps=optuna.create_study) as mock_create:
            study = _create_optuna_study(optuna, "bytetrack", None)
        assert "sampler" not in mock_create.call_args.kwargs
        assert study.sampler is not None

    def test_tuner_passes_seed_to_study(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        mock_study = MagicMock()
        with (
            patch("trackers.tune.tuner._create_optuna_study", return_value=mock_study) as mock_create,
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
        ):
            tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=1, seed=7, enqueue_defaults=False)
            tuner.run()
        mock_create.assert_called_once_with(tuner._optuna, "bytetrack", 7)

    def test_same_seed_reproduces_sampled_trials(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        trial_params_runs: list[list[dict]] = []

        for _ in range(2):
            with (
                patch(
                    "trackers.tune.tuner._evaluate_sequences",
                    return_value=_make_benchmark_result(),
                ),
                patch("trackers.tune.tuner._run_tracker_on_detections"),
            ):
                tuner = Tuner(
                    "bytetrack",
                    gt_dir,
                    det_dir,
                    n_trials=4,
                    seed=42,
                    enqueue_defaults=False,
                )
                tuner.run()
            assert tuner.study is not None
            trial_params_runs.append([dict(t.params) for t in tuner.study.trials])

        assert trial_params_runs[0] == trial_params_runs[1]


class TestTunerRun:
    @pytest.mark.parametrize(
        "objective,expected",
        [("aSsA", 0.5), ("idr", 0.5), ("CLR_Pr", 1.0)],
    )
    def test_scalar_objective_selects_metric_family(self, tmp_path: Path, objective: str, expected: float) -> None:
        """ByteTrack confirms only the second box, giving half recall and perfect precision."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (gt_dir / "seq1.txt").write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        (det_dir / "seq1.txt").write_text(_MOT_LINE + "2,-1,10,20,100,80,0.9,1\n")
        tuner = Tuner("bytetrack", gt_dir, det_dir, objective=objective, n_trials=1, seed=0)

        tuner.run()

        assert tuner.study is not None
        assert tuner.study.best_value == pytest.approx(expected)

    def test_run_enqueues_defaults_as_first_trial(self, tmp_path: Path) -> None:
        assert ByteTrackTracker.search_space is not None
        expected_defaults = _default_trial_params(ByteTrackTracker, ByteTrackTracker.search_space)
        gt_dir, det_dir = _setup_dirs(tmp_path)

        with (
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
        ):
            tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=2)
            tuner.run()

        assert tuner.study is not None
        assert dict(tuner.study.trials[0].params) == expected_defaults
        assert len(tuner.study.trials) == 2

    def test_run_baseline_enqueue_excludes_fixed_params(self, tmp_path: Path) -> None:
        """Baseline enqueue only includes tunable search_space keys, not fixed_params."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        enqueue_mock = patch.object(optuna.Study, "enqueue_trial")

        with (
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
            enqueue_mock as mock_enqueue,
        ):
            tuner = Tuner(
                "bytetrack",
                gt_dir,
                det_dir,
                n_trials=1,
                fixed_params={"frame_rate": 20.0, "lost_track_buffer": 42},
            )
            tuner.run()

        enqueued = mock_enqueue.call_args[0][0]
        assert "frame_rate" not in enqueued  # not in search_space
        assert "lost_track_buffer" not in enqueued  # fixed → excluded from sampling
        assert enqueued["track_activation_threshold"] == 0.7

    @pytest.mark.parametrize(
        ("name", "spec", "is_allowed"),
        [
            pytest.param(
                "lost_track_buffer",
                {"type": "randint", "range": [100, 200]},
                lambda value: value in range(100, 201),
                id="randint",
            ),
            pytest.param(
                "lost_track_buffer",
                {"type": "randint", "range": [100.0, 200.0]},
                lambda value: value in range(100, 201),
                id="randint-whole-floats",
            ),
            pytest.param(
                "track_activation_threshold",
                {"type": "uniform", "range": [0.1, 0.2]},
                lambda value: 0.1 <= value <= 0.2,
                id="uniform",
            ),
            pytest.param(
                "lost_track_buffer",
                {"type": "choice", "options": [100, 200]},
                lambda value: value in (100, 200),
                id="choice",
            ),
            pytest.param(
                "track_activation_threshold",
                {"type": "randint", "range": [0, 1]},
                lambda value: value in (0, 1),
                id="fraction",
            ),
        ],
    )
    def test_default_outside_custom_range_is_not_tried(
        self, tmp_path: Path, name: str, spec: dict, is_allowed: Callable[[float], bool]
    ) -> None:
        """A default the requested range excludes is sampled instead, with a warning, and other defaults are kept."""
        assert ByteTrackTracker.search_space is not None
        defaults = _default_trial_params(ByteTrackTracker, ByteTrackTracker.search_space)
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=1, seed=0, search_space={name: spec})

        with pytest.warns(UserWarning, match=rf"default {defaults[name]} of '{name}'") as caught:
            best_params = tuner.run()

        assert not [str(warning.message) for warning in caught if "Fixed parameter" in str(warning.message)]
        assert is_allowed(best_params[name]), best_params[name]
        assert {key: value for key, value in best_params.items() if key != name} == {
            key: value for key, value in defaults.items() if key != name
        }

    @pytest.mark.parametrize(
        ("bounds", "cut"),
        [pytest.param([30.5, 31], [30, 31], id="fraction"), pytest.param(["3", "5"], [3, 5], id="text")],
    )
    def test_deprecated_randint_bounds_are_cut_as_before(
        self, tmp_path: Path, bounds: list[Any], cut: list[int]
    ) -> None:
        """Bounds that 2.7.2 cut to whole numbers still tune within the cut range, with a warning."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        search_space = {"lost_track_buffer": {"type": "randint", "range": bounds}}

        with pytest.warns(FutureWarning, match=r"'lost_track_buffer'.*from 2\.10\.0 this raises ValueError"):
            tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=2, seed=0, search_space=search_space)
        best = tuner.run()

        assert cut[0] <= best["lost_track_buffer"] <= cut[1]

    @pytest.mark.parametrize(
        ("tracker_id", "name", "bounds"),
        [
            pytest.param("bytetrack", "track_activation_threshold", (0.1, 0.9), id="default-inside"),
            pytest.param("bytetrack", "track_activation_threshold", (0.8, 0.9), id="default-outside"),
            pytest.param("botsort", "reid_config.appearance_threshold", (0.1, 0.3), id="nested"),
        ],
    )
    def test_uniform_bounds_written_as_text_tune_like_numbers(
        self, tmp_path: Path, tracker_id: str, name: str, bounds: tuple[float, float]
    ) -> None:
        """Optuna converts such bounds, so they give the same trials as the numbers."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        options: dict[str, Any] = {}
        if tracker_id == "botsort":
            options = {"images_dir": tmp_path, "fixed_params": _reid_fixed_params(_CountingEncoder())}

        def sampled(values: list[Any]) -> list[float]:
            space = {name: {"type": "uniform", "range": values}}
            with (
                patch("trackers.tune.tuner._evaluate_sequences", return_value=_make_benchmark_result()),
                patch("trackers.tune.tuner._run_tracker_on_detections"),
            ):
                tuner = Tuner(tracker_id, gt_dir, det_dir, n_trials=3, seed=0, search_space=space, **options)
                tuner.run()
            assert tuner.study is not None
            return [trial.params[name] for trial in tuner.study.trials]

        assert sampled([str(bound) for bound in bounds]) == sampled(list(bounds))

    @pytest.mark.parametrize(
        ("low", "fixed_params"),
        [pytest.param(30, None, id="default-on-the-edge"), pytest.param(100, {"lost_track_buffer": 30}, id="fixed")],
    )
    def test_usable_or_fixed_default_does_not_warn(self, tmp_path: Path, low: int, fixed_params: dict | None) -> None:
        """A default equal to the range limit is tried, and a fixed parameter is not checked against its range."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner(
            "bytetrack",
            gt_dir,
            det_dir,
            n_trials=1,
            seed=0,
            fixed_params=fixed_params,
            search_space={"lost_track_buffer": {"type": "randint", "range": [low, 200]}},
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            best_params = tuner.run()

        assert not [str(warning.message) for warning in caught if "lost_track_buffer" in str(warning.message)]
        assert best_params["lost_track_buffer"] == 30

    def test_run_without_enqueue_defaults_skips_default_trial(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)

        with (
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
        ):
            tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=1, enqueue_defaults=False)
            assert tuner._default_trial_params is None
            tuner.run()

        assert tuner.study is not None
        assert len(tuner.study.trials) == 1

    def test_run_returns_dict_with_search_space_keys(self, tmp_path: Path) -> None:
        from trackers import ByteTrackTracker

        assert ByteTrackTracker.search_space is not None
        expected_keys = set(ByteTrackTracker.search_space.keys())
        gt_dir, det_dir = _setup_dirs(tmp_path)

        with (
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
        ):
            tuner = Tuner("bytetrack", gt_dir, det_dir, n_trials=2)
            best = tuner.run()

        assert isinstance(best, dict)
        assert set(best.keys()) == expected_keys

    def test_run_calls_tracker_reset_per_sequence(self, tmp_path: Path) -> None:
        """Reset() must be called once per sequence per trial."""
        from trackers import SORTTracker

        reset_calls: list[int] = []
        gt_dir, det_dir = _setup_dirs(tmp_path)
        (det_dir / "seq2.txt").write_text(_MOT_LINE)  # two sequences → two resets
        (gt_dir / "seq2.txt").write_text(_MOT_LINE)

        original_reset = SORTTracker.reset

        def _counting_reset(self_tracker: SORTTracker) -> None:
            reset_calls.append(1)
            original_reset(self_tracker)

        with (
            patch(
                "trackers.tune.tuner._evaluate_sequences",
                return_value=_make_benchmark_result(),
            ),
            patch("trackers.tune.tuner._run_tracker_on_detections"),
            patch.object(SORTTracker, "reset", _counting_reset),
        ):
            tuner = Tuner("sort", gt_dir, det_dir, n_trials=1)
            tuner.run()

        assert len(reset_calls) == 2  # 1 trial * 2 sequences


class _CountingEncoder:
    """Encoder that counts the boxes it embeds and derives each row from its box."""

    def __init__(self) -> None:
        self.embedded = 0

    def extract_embeddings(self, detections: sv.Detections, frame: np.ndarray) -> np.ndarray:
        self.embedded += len(detections)
        return np.asarray(detections.xyxy, dtype=np.float32)[:, :2] + 1.0


def _reid_fixed_params(encoder: object) -> dict:
    return {"enable_cmc": False, "reid_model": encoder}


class TestTunerReIDSearchSpace:
    """ReID thresholds join BoT-SORT's search only when an encoder is passed."""

    def test_reid_thresholds_tuned_only_with_encoder(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        reid_keys = {"reid_config.appearance_threshold", "reid_config.proximity_threshold"}
        without = Tuner("botsort", gt_dir, det_dir, fixed_params={"enable_cmc": False})
        with_encoder = Tuner(
            "botsort", gt_dir, det_dir, images_dir=tmp_path, fixed_params=_reid_fixed_params(_CountingEncoder())
        )
        assert not reid_keys & set(without._tunable_search_space)
        assert reid_keys <= set(with_encoder._tunable_search_space)

    def test_raises_when_encoder_passed_without_images(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        with pytest.raises(ValueError, match="reid_model but images_dir"):
            Tuner("botsort", gt_dir, det_dir, fixed_params=_reid_fixed_params(_CountingEncoder()))

    def test_model_name_is_loaded_once_across_trials(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A model name in ``fixed_params`` is loaded once, and every trial reuses that encoder."""
        gt_dir, det_dir = _setup_dirs(tmp_path)
        frame_dir = tmp_path / "images" / "seq1" / "img1"
        frame_dir.mkdir(parents=True)
        cv2.imwrite(str(frame_dir / "000001.jpg"), np.zeros((200, 200, 3), dtype=np.uint8))
        loaded: list[str] = []
        encoder = _CountingEncoder()

        def load(source: str) -> object:
            loaded.append(source)
            return encoder

        monkeypatch.setattr(tuner_module, "_load_reid_encoder", load)
        with patch("trackers.tune.tuner._evaluate_sequences", return_value=_make_benchmark_result(hota=0.6)):
            tuner = Tuner(
                "botsort",
                gt_dir,
                det_dir,
                images_dir=tmp_path / "images",
                objective="HOTA",
                n_trials=3,
                seed=0,
                fixed_params=_reid_fixed_params("osnet_x1_0_mot17"),
            )
            best = tuner.run()
        assert tuner.study is not None
        assert len(tuner.study.trials) == 3
        assert loaded == ["osnet_x1_0_mot17"]
        assert best["reid_model"] is encoder

    def test_search_space_override_replaces_entry(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        narrow = {"type": "uniform", "range": [0.02, 0.15], "requires": "reid_model"}
        tuner = Tuner(
            "botsort",
            gt_dir,
            det_dir,
            images_dir=tmp_path,
            fixed_params=_reid_fixed_params(_CountingEncoder()),
            search_space={"reid_config.appearance_threshold": narrow},
        )
        assert tuner._tunable_search_space["reid_config.appearance_threshold"] == narrow

    def test_sampled_thresholds_build_reid_config(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        tuner = Tuner(
            "botsort", gt_dir, det_dir, images_dir=tmp_path, fixed_params=_reid_fixed_params(_CountingEncoder())
        )
        tracker = tuner._build_tracker(
            {"reid_config.appearance_threshold": 0.12, "reid_config.proximity_threshold": 0.8}
        )
        assert isinstance(tracker, BoTSORTTracker)
        assert tracker.reid_config.appearance_threshold == 0.12
        assert tracker.reid_config.proximity_threshold == 0.8
        assert tracker.reid_config.ema_alpha == 0.9

    def test_search_space_override_rejects_unknown_key(self, tmp_path: Path) -> None:
        gt_dir, det_dir = _setup_dirs(tmp_path)
        with pytest.raises(ValueError, match="not a parameter of __init__"):
            Tuner(
                "botsort",
                gt_dir,
                det_dir,
                fixed_params={"enable_cmc": False},
                search_space={"no_such_parameter": {"type": "uniform", "range": [0, 1]}},
            )

    def test_later_trials_reuse_embeddings_and_return_the_encoder(self, tmp_path: Path) -> None:

        gt_dir, det_dir = _setup_dirs(tmp_path)
        frame_dir = tmp_path / "images" / "seq1" / "img1"
        frame_dir.mkdir(parents=True)
        cv2.imwrite(str(frame_dir / "000001.jpg"), np.zeros((200, 200, 3), dtype=np.uint8))
        encoder = _CountingEncoder()
        with patch("trackers.tune.tuner._evaluate_sequences", return_value=_make_benchmark_result(hota=0.6)):
            tuner = Tuner(
                "botsort",
                gt_dir,
                det_dir,
                images_dir=tmp_path / "images",
                objective="HOTA",
                n_trials=3,
                seed=0,
                fixed_params=_reid_fixed_params(encoder),
                cache_embeddings=True,
            )
            best = tuner.run()
        assert tuner.study is not None
        assert len(tuner.study.trials) == 3
        assert encoder.embedded == 1
        assert best["reid_model"] is encoder

    def test_embeds_every_trial_without_the_cache(self, tmp_path: Path) -> None:

        gt_dir, det_dir = _setup_dirs(tmp_path)
        frame_dir = tmp_path / "images" / "seq1" / "img1"
        frame_dir.mkdir(parents=True)
        cv2.imwrite(str(frame_dir / "000001.jpg"), np.zeros((200, 200, 3), dtype=np.uint8))
        encoder = _CountingEncoder()
        with patch("trackers.tune.tuner._evaluate_sequences", return_value=_make_benchmark_result(hota=0.6)):
            tuner = Tuner(
                "botsort",
                gt_dir,
                det_dir,
                images_dir=tmp_path / "images",
                objective="HOTA",
                n_trials=3,
                seed=0,
                fixed_params=_reid_fixed_params(encoder),
            )
            tuner.run()
        assert encoder.embedded == 3


class TestCachedReIDEncoder:
    """Each box on a given frame reaches the encoder once."""

    @staticmethod
    def _detections(boxes: list[list[float]]) -> sv.Detections:
        return sv.Detections(xyxy=np.asarray(boxes, dtype=np.float32))

    def test_only_unseen_boxes_are_embedded(self) -> None:
        encoder = _CountingEncoder()
        cached = _CachedReIDEncoder(encoder)
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        cached.extract_embeddings(self._detections([[0, 0, 2, 2]]), frame)
        rows = cached.extract_embeddings(self._detections([[1, 1, 3, 3], [0, 0, 2, 2]]), frame)
        np.testing.assert_array_equal(rows, np.array([[2.0, 2.0], [1.0, 1.0]], dtype=np.float32))
        assert encoder.embedded == 2

    def test_same_box_on_another_frame_is_embedded_again(self) -> None:
        encoder = _CountingEncoder()
        cached = _CachedReIDEncoder(encoder)
        detections = self._detections([[0, 0, 2, 2]])
        cached.extract_embeddings(detections, np.zeros((4, 4, 3), dtype=np.uint8))
        cached.extract_embeddings(detections, np.ones((4, 4, 3), dtype=np.uint8))
        assert encoder.embedded == 2


class TestLoadMotSequenceFrame:
    def test_raises_when_frame_image_missing(self, tmp_path: Path) -> None:
        from trackers.tune.tuner import _load_mot_sequence_frame

        images_dir = tmp_path / "images"
        (images_dir / "seq_a" / "img1").mkdir(parents=True)

        with pytest.raises(FileNotFoundError, match=r"seq_a.*frame 1"):
            _load_mot_sequence_frame(images_dir, "seq_a", 1)

    def test_loads_frame_with_supported_extension(self, tmp_path: Path) -> None:

        from trackers.tune.tuner import _load_mot_sequence_frame

        images_dir = tmp_path / "images"
        frame_dir = images_dir / "seq_a" / "img1"
        frame_dir.mkdir(parents=True)
        image_path = frame_dir / "000001.jpg"
        cv2.imwrite(str(image_path), np.zeros((8, 8, 3), dtype=np.uint8))

        frame = _load_mot_sequence_frame(images_dir, "seq_a", 1)

        assert frame.shape == (8, 8, 3)

    def test_loads_eight_digit_dancetrack_frame(self, tmp_path: Path) -> None:

        from trackers.tune.tuner import _load_mot_sequence_frame

        images_dir = tmp_path / "images"
        frame_dir = images_dir / "dancetrack0001" / "img1"
        frame_dir.mkdir(parents=True)
        image_path = frame_dir / "00000001.jpg"
        cv2.imwrite(str(image_path), np.zeros((8, 8, 3), dtype=np.uint8))

        frame = _load_mot_sequence_frame(images_dir, "dancetrack0001", 1)

        assert frame.shape == (8, 8, 3)


class TestRunTrackerOnDetections:
    """End-to-end tests for the _run_tracker_on_detections helper."""

    def test_creates_valid_mot_output_file(self, tmp_path: Path) -> None:
        """Output file exists and each line is valid 10-column MOT format."""
        from trackers import ByteTrackTracker
        from trackers.tune.tuner import _run_tracker_on_detections

        # Leave frame 2 empty, then repeat the box so ByteTrack can confirm it.
        det_content = (
            "1,-1,10,20,100,80,0.90,-1,-1,-1\n"
            "1,-1,200,150,80,60,0.85,-1,-1,-1\n"
            "3,-1,15,25,100,80,0.88,-1,-1,-1\n"
            "4,-1,15,25,100,80,0.88,-1,-1,-1\n"
        )
        det_path = tmp_path / "seq.txt"
        pred_path = tmp_path / "pred.txt"
        det_path.write_text(det_content)

        tracker = ByteTrackTracker()
        _run_tracker_on_detections(tracker, det_path, pred_path)

        [row] = pred_path.read_text().splitlines()
        fields = row.split(",")
        assert len(fields) == 10
        assert fields[:2] == ["4", "0"]

    def test_empty_frames_do_not_crash(self, tmp_path: Path) -> None:
        """Frames with no detections are fed as sv.Detections.empty() without error."""
        from trackers import SORTTracker
        from trackers.tune.tuner import _run_tracker_on_detections

        # Only frame 1 has a detection; frames 2-5 are absent → empty detections
        det_path = tmp_path / "sparse.txt"
        pred_path = tmp_path / "pred.txt"
        det_path.write_text("5,-1,50,50,60,60,0.95,-1,-1,-1\n")

        tracker = SORTTracker()
        _run_tracker_on_detections(tracker, det_path, pred_path)

        assert pred_path.exists()

    def test_corrupt_frame_number_raises_before_tracking(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """A last frame above the limit is reported with its file, and no prediction file is written."""
        from trackers import SORTTracker
        from trackers.tune.tuner import _run_tracker_on_detections

        monkeypatch.setattr("trackers.io.mot._MAX_INFERRED_FRAMES", 5)
        det_path = tmp_path / "seq.txt"
        pred_path = tmp_path / "pred.txt"
        det_path.write_text("1,-1,10,20,100,80,0.90,-1,-1,-1\n6,-1,10,20,100,80,0.90,-1,-1,-1\n")

        with pytest.raises(ValueError, match=rf"Invalid frame number in {re.escape(str(det_path))}: 6"):
            _run_tracker_on_detections(SORTTracker(), det_path, pred_path)

        assert not pred_path.exists()

    def test_raises_when_images_dir_set_but_frame_missing(self, tmp_path: Path) -> None:
        from trackers import SORTTracker
        from trackers.tune.tuner import _run_tracker_on_detections

        det_path = tmp_path / "sparse.txt"
        pred_path = tmp_path / "pred.txt"
        det_path.write_text("1,-1,10,20,100,80,0.90,-1,-1,-1\n")
        images_dir = tmp_path / "images"
        (images_dir / "seq" / "img1").mkdir(parents=True)

        tracker = SORTTracker()
        with pytest.raises(FileNotFoundError, match=r"seq.*frame 1"):
            _run_tracker_on_detections(
                tracker,
                det_path,
                pred_path,
                images_dir=images_dir,
                seq_name="seq",
            )
