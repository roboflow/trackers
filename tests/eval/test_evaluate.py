# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import json
import locale
import re
import warnings
from pathlib import Path

import pytest

from trackers.cli.eval import eval_command
from trackers.eval import evaluate_mot_sequence, evaluate_mot_sequences
from trackers.eval.mot_classes import MOTClassConfig, MOTClassPreset


@pytest.fixture
def sample_mot_files(tmp_path: Path) -> tuple[Path, Path]:
    """Create sample GT and tracker MOT files for testing."""
    gt_content = "1,1,100,200,50,60,1,1\n1,2,150,250,40,50,1,1\n2,1,105,205,50,60,1,1\n"
    tracker_content = "1,10,102,202,50,60,0.9,1\n1,20,152,252,40,50,0.8,1\n2,10,107,207,50,60,0.9,1\n"

    gt_path = tmp_path / "gt.txt"
    tracker_path = tmp_path / "tracker.txt"
    gt_path.write_text(gt_content)
    tracker_path.write_text(tracker_content)

    return gt_path, tracker_path


class TestEvaluateMOTSequence:
    """MOT sequence evaluation: single-metric, multi-metric, and output formats."""

    @pytest.mark.parametrize(
        ("metric", "check_field", "other_metrics"),
        [
            ("HOTA", ("HOTA", "HOTA"), ["CLEAR", "Identity"]),
            ("Identity", ("Identity", "IDF1"), ["CLEAR", "HOTA"]),
            ("CLEAR", ("CLEAR", "MOTA"), ["HOTA", "Identity"]),
        ],
        ids=["hota_only", "identity_only", "clear_only"],
    )
    def test_single_metric(
        self,
        sample_mot_files: tuple[Path, Path],
        metric: str,
        check_field: tuple[str, str],
        other_metrics: list[str],
    ) -> None:
        """Single-metric evaluation returns only the requested metric."""
        gt_path, tracker_path = sample_mot_files
        result = evaluate_mot_sequence(gt_path=gt_path, tracker_path=tracker_path, metrics=[metric])
        attr_name, field_name = check_field
        computed = getattr(result, attr_name)
        assert computed is not None
        assert getattr(computed, field_name) is not None
        if metric == "HOTA":
            assert computed.DetA is not None
            assert computed.AssA is not None
        for other in other_metrics:
            assert getattr(result, other) is None

    def test_all_metrics(self, sample_mot_files: tuple[Path, Path]) -> None:
        """All three metric groups are present when all metrics requested."""
        gt_path, tracker_path = sample_mot_files

        result = evaluate_mot_sequence(
            gt_path=gt_path,
            tracker_path=tracker_path,
            metrics=["CLEAR", "HOTA", "Identity"],
        )

        assert result.CLEAR is not None
        assert result.HOTA is not None
        assert result.Identity is not None

    def test_table_hota_only(self, sample_mot_files: tuple[Path, Path]) -> None:
        """Table() shows HOTA and DetA; MOTA absent when only HOTA computed."""
        gt_path, tracker_path = sample_mot_files

        result = evaluate_mot_sequence(
            gt_path=gt_path,
            tracker_path=tracker_path,
            metrics=["HOTA"],
        )

        table_str = result.table()
        assert "HOTA" in table_str
        assert "DetA" in table_str
        assert "MOTA" not in table_str

    def test_json_hota_only(self, sample_mot_files: tuple[Path, Path]) -> None:
        """Json() includes HOTA fields when only HOTA computed."""
        gt_path, tracker_path = sample_mot_files

        result = evaluate_mot_sequence(
            gt_path=gt_path,
            tracker_path=tracker_path,
            metrics=["HOTA"],
        )

        json_str = result.json()
        assert "HOTA" in json_str
        assert "DetA" in json_str

    @pytest.mark.parametrize(
        ("gt_relpath", "expected_sequence"),
        [
            pytest.param("MOT17-02-FRCNN.txt", "MOT17-02-FRCNN", id="flat-layout"),
            pytest.param("MOT17-02-FRCNN/gt/gt.txt", "MOT17-02-FRCNN", id="mot-layout"),
            pytest.param("gt.txt", "gt", id="bare-gt-file-keeps-stem"),
            pytest.param("MOT17-02-FRCNN/gt.txt", "gt", id="gt-file-outside-gt-dir-keeps-stem"),
            pytest.param("data/sequence-A/gt.txt", "gt", id="unrelated-grandparent-is-ignored"),
        ],
    )
    def test_sequence_name_from_gt_path(self, tmp_path: Path, gt_relpath: str, expected_sequence: str) -> None:
        """A MOT-layout `<seq>/gt/gt.txt` file is named after `<seq>`; every other file keeps its stem."""
        gt_file = tmp_path / gt_relpath
        gt_file.parent.mkdir(parents=True, exist_ok=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_file = tmp_path / "tracker.txt"
        tracker_file.write_text("1,1,10,10,20,20,1,1\n")

        result = evaluate_mot_sequence(gt_file, tracker_file)

        assert result.sequence == expected_sequence

    @pytest.mark.parametrize(
        "gt_arg",
        [
            pytest.param("gt/gt.txt", id="relative-inside-sequence-dir"),
            pytest.param("./gt/gt.txt", id="dot-relative"),
            pytest.param("../MOT17-02-FRCNN/gt/gt.txt", id="parent-traversal"),
        ],
    )
    def test_relative_gt_path_is_named_after_its_sequence_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gt_arg: str
    ) -> None:
        """A relative `gt/gt.txt` resolves against the working directory, never to an empty or `..` name."""
        sequence_dir = tmp_path / "MOT17-02-FRCNN"
        (sequence_dir / "gt").mkdir(parents=True)
        (sequence_dir / "gt" / "gt.txt").write_text("1,1,10,10,20,20,1,1\n")
        tracker_file = tmp_path / "tracker.txt"
        tracker_file.write_text("1,1,10,10,20,20,1,1\n")
        monkeypatch.chdir(sequence_dir)

        result = evaluate_mot_sequence(gt_arg, tracker_file)

        assert result.sequence == "MOT17-02-FRCNN"

    def test_mot20_layout_sets_name_and_warns_about_class_config(self, tmp_path: Path) -> None:
        """The same name drives the MOT20 warning and the result, so a `MOT20-01/gt/gt.txt` file does both."""
        gt_file = tmp_path / "MOT20-01" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_file = tmp_path / "tracker.txt"
        tracker_file.write_text("1,1,10,10,20,20,1,1\n")

        with pytest.warns(UserWarning, match="MOT20-01"):
            result = evaluate_mot_sequence(gt_file, tracker_file)

        assert result.sequence == "MOT20-01"

    @pytest.mark.parametrize(
        ("gt_relpath", "class_config", "expect_warning"),
        [
            pytest.param("MOT20-01.txt", "mot17", True, id="mot20-flat-mot17-warns"),
            pytest.param("MOT20-01/gt/gt.txt", "mot17", True, id="mot20-mot-layout-mot17-warns"),
            pytest.param("MOT20-01.txt", "mot20", False, id="mot20-flat-mot20-silent"),
            pytest.param("MOT20-01/gt/gt.txt", "mot20", False, id="mot20-mot-layout-mot20-silent"),
            pytest.param("MOT20-01.txt", MOTClassConfig(), False, id="mot20-flat-explicit-config-silent"),
            pytest.param("MOT17-02-DPM.txt", "mot17", False, id="mot17-name-silent"),
            pytest.param("sequence1.txt", "mot17", False, id="generic-name-silent"),
        ],
    )
    def test_mot20_warning_depends_on_sequence_name_and_class_config(
        self,
        tmp_path: Path,
        gt_relpath: str,
        class_config: MOTClassPreset | MOTClassConfig,
        expect_warning: bool,
    ) -> None:
        """A MOT20-named sequence warns only when the MOT17 preset is in effect.

        Users scoring MOT20 sequences with the default preset silently mis-handle class 6 (non_mot_vehicle). The warning
        must fire for both flat and MOT-style (`<seq>/gt/gt.txt`) layouts, and stay silent for an explicit `mot20`
        preset, an explicit `MOTClassConfig`, and sequence names that are not MOT20.
        """
        gt_file = tmp_path / "gt" / gt_relpath
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_file = tmp_path / "tracker.txt"
        tracker_file.write_text("1,1,10,10,20,20,1,1\n")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            evaluate_mot_sequence(gt_file, tracker_file, class_config=class_config)

        mot20_warnings = [w for w in caught if issubclass(w.category, UserWarning) and "MOT20" in str(w.message)]
        assert bool(mot20_warnings) is expect_warning


class TestEvaluateUnusedClassColumn:
    """Ground truth with `-1` in the class column, as in MOT15, must not score as a sequence with no ground truth."""

    _ROWS = "1,1,100,200,50,80,1,-1,-1,-1\n1,2,300,150,60,90,1,-1,-1,-1\n2,1,105,198,50,80,1,-1,-1,-1\n"

    def _write_files(self, tmp_path: Path) -> tuple[Path, Path]:
        gt_file = tmp_path / "gt.txt"
        gt_file.write_text(self._ROWS)
        tracker_file = tmp_path / "tracker.txt"
        tracker_file.write_text(self._ROWS)
        return gt_file, tracker_file

    def test_default_config_raises_instead_of_scoring_zero(self, tmp_path: Path) -> None:
        """Identical predictions used to give TP=0, FN=0 and every prediction a false positive."""
        gt_file, tracker_file = self._write_files(tmp_path)

        with pytest.raises(ValueError, match=r"\[-1\].*class_config"):
            evaluate_mot_sequence(gt_file, tracker_file)

    def test_naming_the_class_scores_the_sequence(self, tmp_path: Path) -> None:
        """The configuration the error points to scores the same file."""
        gt_file, tracker_file = self._write_files(tmp_path)

        result = evaluate_mot_sequence(gt_file, tracker_file, class_config=MOTClassConfig(scored_classes=(-1,)))

        assert result.CLEAR is not None
        assert result.CLEAR.CLR_TP == 3
        assert result.CLEAR.MOTA == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "rows",
        [
            pytest.param(_ROWS, id="all-placeholder"),
            pytest.param(
                "1,1,100,200,50,80,1,1,1\n1,2,300,150,60,90,1,1,1\n2,1,105,198,50,80,1,1,1\n2,2,300,150,60,90,1,-1,-1\n",
                id="mixed-with-scored",
            ),
        ],
    )
    def test_config_the_error_suggests_scores_every_row(self, tmp_path: Path, rows: str) -> None:
        """Following the message must score all rows, not swap which rows are dropped."""
        gt_file = tmp_path / "gt.txt"
        gt_file.write_text(rows)
        tracker_file = tmp_path / "tracker.txt"
        tracker_file.write_text(rows)

        with pytest.raises(ValueError, match=r"--class_config '(\{.*\})'") as error:
            evaluate_mot_sequence(gt_file, tracker_file)
        suggested = re.search(r"--class_config '(\{.*\})'", str(error.value))
        assert suggested is not None

        result = evaluate_mot_sequence(
            gt_file, tracker_file, class_config=MOTClassConfig(**json.loads(suggested.group(1)))
        )

        assert result.CLEAR is not None
        assert result.CLEAR.CLR_TP == len(rows.splitlines())
        assert result.CLEAR.CLR_FP == 0
        assert result.CLEAR.MOTA == pytest.approx(1.0)

    def test_error_names_the_file_in_a_multi_sequence_run(self, tmp_path: Path) -> None:
        """One bad file aborts the whole run, so the error has to say which file it was."""
        gt_dir = tmp_path / "gt"
        tracker_dir = tmp_path / "tracker"
        gt_dir.mkdir()
        tracker_dir.mkdir()
        good_rows = "1,1,100,200,50,80,1,1,1\n"
        for name, rows in (("a", good_rows), ("b", self._ROWS), ("c", good_rows)):
            (gt_dir / f"{name}.txt").write_text(rows)
            (tracker_dir / f"{name}.txt").write_text(rows)

        with pytest.raises(ValueError, match=r"b\.txt has classes \[-1\]"):
            evaluate_mot_sequences(gt_dir, tracker_dir)


class TestEvaluateEmptyPredictions:
    """A tracker that output nothing scores zero instead of aborting the evaluation."""

    GT = "1,1,10,10,30,30,1,1,1\n1,2,60,10,30,30,1,1,1\n2,1,12,10,30,30,1,1,1\n"

    @pytest.mark.parametrize(
        "content",
        ["", "\n", "  \n\n", "﻿", "﻿\n"],
        ids=["empty", "newline", "blank-lines", "bom-only", "bom-newline"],
    )
    def test_sequence_with_no_predictions_scores_zero(self, tmp_path: Path, content: str) -> None:
        """Every ground-truth box is a miss, and every metric is zero.

        A UTF-8 byte order mark, as Excel and some Windows editors write, is not a row, so a file holding only the mark
        is a tracker that output nothing too.
        """
        gt_path = tmp_path / "gt.txt"
        tracker_path = tmp_path / "tracker.txt"
        gt_path.write_text(self.GT)
        tracker_path.write_text(content, encoding="utf-8")

        result = evaluate_mot_sequence(gt_path, tracker_path, metrics=["CLEAR", "HOTA", "Identity"])

        assert result.CLEAR is not None
        assert result.HOTA is not None
        assert result.Identity is not None
        assert result.CLEAR.CLR_TP == 0
        assert result.CLEAR.CLR_FP == 0
        assert result.CLEAR.CLR_FN == 3
        assert result.CLEAR.MOTA == 0
        assert result.HOTA.HOTA == 0
        assert result.Identity.IDF1 == 0

    def test_one_empty_sequence_does_not_abort_the_benchmark(self, tmp_path: Path) -> None:
        """The other sequences are still scored, and the misses reach the aggregate."""
        gt_dir = tmp_path / "gt"
        tracker_dir = tmp_path / "pred"
        tracker_dir.mkdir()
        for name, predictions in (("seq-a", self.GT.replace(",1,1,1\n", ",0.9,-1,-1,-1\n")), ("seq-b", "")):
            (gt_dir / name / "gt").mkdir(parents=True)
            (gt_dir / name / "gt" / "gt.txt").write_text(self.GT)
            (tracker_dir / f"{name}.txt").write_text(predictions)

        result = evaluate_mot_sequences(gt_dir, tracker_dir, metrics=["CLEAR"])

        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.CLR_TP == 3
        assert result.aggregate.CLEAR.CLR_FN == 3

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            pytest.param("", "MOT file is empty", id="empty"),
            pytest.param("﻿", "No valid data found", id="bom-only"),
        ],
    )
    def test_empty_ground_truth_stays_an_error(self, tmp_path: Path, content: str, message: str) -> None:
        """Only predictions may be empty: no ground truth means there is nothing to score."""
        gt_path = tmp_path / "gt.txt"
        tracker_path = tmp_path / "tracker.txt"
        gt_path.write_text(content, encoding="utf-8")
        tracker_path.write_text(self.GT)

        with pytest.raises(ValueError, match=message):
            evaluate_mot_sequence(gt_path, tracker_path)

    def test_missing_predictions_stay_an_error(self, tmp_path: Path) -> None:
        """A results file that doesn't exist isn't a tracker that output nothing."""
        gt_path = tmp_path / "gt.txt"
        gt_path.write_text(self.GT)

        with pytest.raises(FileNotFoundError):
            evaluate_mot_sequence(gt_path, tmp_path / "missing.txt")


@pytest.mark.parametrize(
    ("tracker_frames", "expected"),
    [
        pytest.param((1, 9), 9, id="tracker-ends-later"),
        pytest.param((1, 5), 7, id="ground-truth-ends-last"),
        pytest.param((), 7, id="no-predictions"),
    ],
)
def test_frame_count_includes_frames_without_rows(
    tmp_path: Path, tracker_frames: tuple[int, ...], expected: int
) -> None:
    """`CLR_Frames` counts every frame up to the last one, also those that neither file has a row for."""
    row = "{},1,10,10,30,30,1,1,1\n"
    (tmp_path / "gt.txt").write_text("".join(row.format(frame) for frame in (1, 7)))
    (tmp_path / "tracker.txt").write_text("".join(row.format(frame) for frame in tracker_frames))

    result = evaluate_mot_sequence(tmp_path / "gt.txt", tmp_path / "tracker.txt", metrics=["CLEAR"])

    assert result.CLEAR is not None
    assert result.CLEAR.CLR_Frames == expected


def test_ground_truth_without_a_scored_frame_reports_no_frames(tmp_path: Path) -> None:
    """Rows on frame -1 are not scored, so a file with nothing else gives a count of 0 and not of -1."""
    (tmp_path / "gt.txt").write_text("-1,1,10,10,30,30,1,1,1\n")
    (tmp_path / "tracker.txt").write_text("")

    result = evaluate_mot_sequence(tmp_path / "gt.txt", tmp_path / "tracker.txt", metrics=["CLEAR"])

    assert result.CLEAR is not None
    assert (result.CLEAR.CLR_Frames, result.CLEAR.CLR_FN) == (0, 0)


class TestEvaluateFrameLimit:
    """A corrupt frame number ends in an error instead of an evaluation that never finishes."""

    @pytest.mark.parametrize("corrupt", ["gt.txt", "tracker.txt"])
    def test_error_names_the_file_with_the_corrupt_frame(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], corrupt: str
    ) -> None:
        """`trackers eval` prints which file holds the frame number above the limit and returns 1."""
        # A small limit: if the check is lost, the test fails instead of building billions of frames.
        monkeypatch.setattr("trackers.io.mot._MAX_INFERRED_FRAMES", 5)
        row = "1,1,10,10,30,30,1,1,1\n"
        for name in ("gt.txt", "tracker.txt"):
            (tmp_path / name).write_text(row + (row.replace("1,", "6,", 1) if name == corrupt else ""))

        exit_code = eval_command(gt=tmp_path / "gt.txt", predictions=tmp_path / "tracker.txt")

        assert exit_code == 1
        error = capsys.readouterr().err
        assert f"Error: Invalid frame number in {tmp_path / corrupt}: 6, expected at most 5" in error


class TestEvaluateMOTSequencesClassConfig:
    """`class_config` passed to `evaluate_mot_sequences` must reach the per-sequence scoring."""

    @pytest.mark.parametrize(
        "gt_relpath",
        [
            pytest.param("sequence1.txt", id="flat-layout"),
            pytest.param("sequence1/gt/gt.txt", id="mot-layout"),
        ],
    )
    @pytest.mark.parametrize(
        ("class_config", "expected_mota"),
        [
            pytest.param("mot17", 0.0, id="mot17-class6-prediction-is-false-positive"),
            pytest.param("mot20", 1.0, id="mot20-class6-prediction-is-ignored"),
        ],
    )
    def test_class_config_changes_aggregate_mota(
        self,
        tmp_path: Path,
        gt_relpath: str,
        class_config: MOTClassPreset,
        expected_mota: float,
    ) -> None:
        """A prediction on a class-6 region is a false positive under mot17 but ignored under mot20.

        One scored pedestrian (class 1) is tracked correctly. A second prediction overlaps a class-6 ground-truth row:
        MOT17 scores it as a false positive (MOTA 0.0 with one GT), MOT20 treats class 6 as a distractor and removes it
        (MOTA 1.0). If the kwarg were dropped, both presets would give the same value.
        """
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / gt_relpath
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n1,2,200,200,20,20,1,6\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / "sequence1.txt").write_text("1,1,10,10,20,20,0.9,1\n1,2,200,200,20,20,0.9,1\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, metrics=["CLEAR"], class_config=class_config)

        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(expected_mota)


class TestEvaluateMOTSequencesNaming:
    """`evaluate_mot_sequences` names each result after the sequence it was discovered under."""

    @pytest.mark.parametrize(
        "gt_template",
        [
            pytest.param("{seq}.txt", id="flat-layout"),
            pytest.param("{seq}/gt/gt.txt", id="mot-layout"),
        ],
    )
    def test_each_result_carries_its_sequence_name(self, tmp_path: Path, gt_template: str) -> None:
        """Every `result.sequences[name].sequence` equals its key, with no per-result rename step left to drift."""
        gt_dir = tmp_path / "gt"
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        for name in ("sequence1", "sequence2"):
            gt_file = gt_dir / gt_template.format(seq=name)
            gt_file.parent.mkdir(parents=True, exist_ok=True)
            gt_file.write_text("1,1,10,10,20,20,1,1\n")
            (tracker_dir / f"{name}.txt").write_text("1,1,10,10,20,20,0.9,1\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir)

        assert {name: seq_result.sequence for name, seq_result in result.sequences.items()} == {
            "sequence1": "sequence1",
            "sequence2": "sequence2",
        }


class TestEvaluateMOTSequencesDiscovery:
    """Sequence discovery must ignore hidden entries in both supported layouts."""

    @pytest.mark.parametrize(
        ("gt_template", "sequence", "seqmap_name"),
        [
            pytest.param("{seq}/gt/gt.txt", "sequence1", "seqmap.txt", id="mot"),
            pytest.param("{seq}/gt/gt.txt", "sequence1", "sequence1.txt", id="map-name-matches-sequence"),
            pytest.param("{seq}.txt", "sequence1", "seqmap.txt", id="flat"),
            pytest.param("{seq}.txt", ".sequence1", "seqmap.txt", id="explicit-hidden-flat"),
            pytest.param("{seq}.txt", "sequence..1", "seqmap.txt", id="dots-inside-name"),
        ],
    )
    def test_seqmap_inside_ground_truth_directory(
        self, tmp_path: Path, gt_template: str, sequence: str, seqmap_name: str
    ) -> None:
        """An explicit map can live beside either supported ground-truth layout."""
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / gt_template.format(seq=sequence)
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / f"{sequence}.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = gt_dir / seqmap_name
        seqmap.write_text(f"name\n{sequence}\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

        assert list(result.sequences) == [sequence]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "seqmap_text",
        [
            pytest.param("name\nsequence1\n", id="with-header"),
            pytest.param("sequence1\n", id="without-header"),
        ],
    )
    def test_seqmap_byte_order_mark_is_not_part_of_the_first_entry(self, tmp_path: Path, seqmap_text: str) -> None:
        """A UTF-8 byte order mark, as Excel and some Windows editors write, does not rename the map's first entry.

        Read as text, the mark would turn the `name` header into a sequence of its own, or the first sequence into one
        whose ground truth cannot be found.
        """
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / "sequence1" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / "sequence1.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(seqmap_text, encoding="utf-8-sig")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

        assert list(result.sequences) == ["sequence1"]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "sequence",
        [pytest.param("café", id="invalid-utf8"), pytest.param("Ø§", id="also-valid-utf8")],
    )
    def test_reads_locale_encoded_seqmap(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sequence: str) -> None:
        """Accept legacy code-page sequence names without requiring the host to use that code page."""
        monkeypatch.setattr(locale, "getpreferredencoding", lambda do_setlocale=False: "cp1252")
        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (gt_dir / f"{sequence}.txt").write_text("1,1,10,10,20,20,1,1\n")
        (tracker_dir / f"{sequence}.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_bytes(f"name\n{sequence}\n".encode("cp1252"))

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

        assert list(result.sequences) == [sequence]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("flat_sequences", "expected_mota"),
        [
            pytest.param(("unselected",), 1.0, id="unrelated-flat-file"),
            pytest.param(("sequence1",), 1.0, id="partial-flat-layout"),
            pytest.param(("sequence1", "sequence2"), -1.0, id="complete-flat-layout-takes-precedence"),
        ],
    )
    def test_seqmap_prefers_complete_layout(
        self, tmp_path: Path, flat_sequences: tuple[str, ...], expected_mota: float
    ) -> None:
        """Choose a layout with every selected sequence and preserve flat precedence when both do."""
        gt_dir = tmp_path / "gt"
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        for sequence in ("sequence1", "sequence2"):
            gt_file = gt_dir / sequence / "gt" / "gt.txt"
            gt_file.parent.mkdir(parents=True)
            gt_file.write_text("1,1,10,10,20,20,1,1\n")
            (tracker_dir / f"{sequence}.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        for sequence in flat_sequences:
            (gt_dir / f"{sequence}.txt").write_text("1,1,100,100,20,20,1,1\n")
        seqmap = tmp_path / "sequence1.txt"
        seqmap.write_text("name\nsequence1\nsequence2\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

        assert list(result.sequences) == ["sequence1", "sequence2"]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(expected_mota)

    def test_seqmap_keeps_layout_when_neither_is_complete(self, tmp_path: Path) -> None:
        """An incomplete alternate layout cannot replace the discovered layout."""
        gt_dir = tmp_path / "gt"
        mot_file = gt_dir / "sequence2" / "gt" / "gt.txt"
        mot_file.parent.mkdir(parents=True)
        mot_file.write_text("1,1,10,10,20,20,1,1\n")
        (gt_dir / "sequence1.txt").write_text("1,1,10,10,20,20,1,1\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        for sequence in ("sequence1", "sequence2"):
            (tracker_dir / f"{sequence}.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = gt_dir / "seqmap.txt"
        seqmap.write_text("name\nsequence1\nsequence2\n")

        with pytest.raises(FileNotFoundError, match=r"Ground truth file not found: .*sequence2\.txt"):
            evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

    @pytest.mark.parametrize("entry", ["train/../sequence1", "a/b/../../sequence1"])
    def test_seqmap_name_that_stays_inside_is_deprecated(self, tmp_path: Path, entry: str) -> None:
        """A `..` that stays in the folders selects the sequence under the listed name, as in 2.7.2, and warns."""
        for folder in (tmp_path / "gt", tmp_path / "trackers"):
            (folder / "train").mkdir(parents=True)
            (folder / "a" / "b").mkdir(parents=True)
            (folder / "sequence1.txt").write_text("1,1,10,10,20,20,1,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(f"{entry}\n")

        with pytest.warns(FutureWarning, match=r"'\.\.' in a sequence name .* raises ValueError from 2\.10\.0"):
            result = evaluate_mot_sequences(tmp_path / "gt", tmp_path / "trackers", seqmap=seqmap)

        assert list(result.sequences) == [entry]

    @pytest.mark.parametrize("template", ["{seq}/gt/gt.txt", "{seq}.txt"], ids=["mot-layout", "flat-layout"])
    def test_seqmap_accepts_nested_names(self, tmp_path: Path, template: str) -> None:
        """A seqmap entry with a folder still selects that sequence below `gt_dir` and `tracker_dir`."""
        name = "train/sequence1"
        gt_file = tmp_path / "gt" / template.format(seq=name)
        tracker_file = tmp_path / "trackers" / f"{name}.txt"
        for file in (gt_file, tracker_file):
            file.parent.mkdir(parents=True)
            file.write_text("1,1,10,10,20,20,1,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(f"{name}\n")

        result = evaluate_mot_sequences(tmp_path / "gt", tmp_path / "trackers", seqmap=seqmap)

        assert list(result.sequences) == [name]

    @pytest.mark.parametrize("template", ["{seq}/gt/gt.txt", "{seq}.txt"], ids=["mot-layout", "flat-layout"])
    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("{root}/other/sequence1", id="absolute"),
            pytest.param("../other/sequence1", id="parent"),
            pytest.param("train/../../other/sequence1", id="parent-inside"),
            pytest.param("a\\b/../../sequence1", id="parent-behind-backslash"),
            pytest.param("train/..", id="folder-itself"),
            pytest.param("x/.. /../sequence1", id="parent-after-trailing-space-part"),
            pytest.param("..\\other\\sequence1", id="windows-parent"),
            pytest.param(".. /other/sequence1", id="windows-parent-trailing-space"),
            pytest.param("C:\\other\\sequence1", id="windows-absolute"),
        ],
    )
    def test_seqmap_name_outside_the_folders_is_rejected(self, tmp_path: Path, template: str, entry: str) -> None:
        """A seqmap entry that can lead out of `gt_dir` and `tracker_dir` is an error, also when the files exist."""
        gt_dir, tracker_dir = tmp_path / "gt", tmp_path / "trackers"
        for folder in (gt_dir / "train", tracker_dir / "train"):
            folder.mkdir(parents=True)
        for file in (
            gt_dir / template.format(seq="sequence1"),
            tmp_path / "other" / template.format(seq="sequence1"),
            tmp_path / "other" / "sequence1.txt",
        ):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("1,1,10,10,20,20,1,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text(entry.format(root=tmp_path.as_posix()) + "\n")

        with pytest.raises(ValueError, match=r"seqmap\.txt lists .* lead out of the data folders"):
            evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

    def test_sequence_present_in_both_layouts_uses_the_flat_file(self, tmp_path: Path) -> None:
        """A nested copy of a flat sequence hides nothing, so the flat file is scored as before."""
        gt_dir, tracker_dir = self._write_mixed_layouts(tmp_path)
        (gt_dir / "sequence2.txt").write_text("1,1,10,10,20,20,1,1\n")
        # The tracker file matches the flat copy only, so the score tells which copy was read.
        (gt_dir / "sequence2" / "gt" / "gt.txt").write_text("1,1,500,500,20,20,1,1\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir)

        assert sorted(result.sequences) == ["sequence1", "sequence2"]
        clear = result.sequences["sequence2"].CLEAR
        assert clear is not None
        assert clear.MOTA == pytest.approx(1.0)

    def test_mixed_layouts_raise_instead_of_skipping_sequences(self, tmp_path: Path) -> None:
        """A `gt_dir` with a flat and a nested sequence is an error that names both, not a score for one of them."""
        gt_dir, tracker_dir = self._write_mixed_layouts(tmp_path)

        with pytest.raises(ValueError, match=r"sequence1\.txt.*sequence2/gt/gt\.txt"):
            evaluate_mot_sequences(gt_dir, tracker_dir)

    @pytest.mark.parametrize("kind", ["folder", "broken-link"])
    def test_nested_entry_that_is_no_file_does_not_count_as_a_layout(self, tmp_path: Path, kind: str) -> None:
        """A `gt/gt.txt` that is a folder or a broken link holds no ground truth, so the flat files are scored."""
        gt_dir, tracker_dir = self._write_mixed_layouts(tmp_path)
        nested_file = gt_dir / "sequence2" / "gt" / "gt.txt"
        nested_file.unlink()
        if kind == "folder":
            nested_file.mkdir()
        else:
            try:
                nested_file.symlink_to(tmp_path / "missing.txt")
            except OSError:
                pytest.skip("symbolic links are not available")

        assert list(evaluate_mot_sequences(gt_dir, tracker_dir).sequences) == ["sequence1"]

    @pytest.mark.parametrize("sequence", ["sequence1", "sequence2"])
    def test_seqmap_selects_one_of_two_mixed_layouts(self, tmp_path: Path, sequence: str) -> None:
        """A `seqmap` whose sequences share one layout still scores them when `gt_dir` also holds the other."""
        gt_dir, tracker_dir = self._write_mixed_layouts(tmp_path)
        seqmap = gt_dir / "seqmap.txt"
        seqmap.write_text(f"{sequence}\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

        assert list(result.sequences) == [sequence]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(1.0)

    @staticmethod
    def _write_mixed_layouts(tmp_path: Path) -> tuple[Path, Path]:
        """Write `sequence1.txt` beside `sequence2/gt/gt.txt`, with perfect predictions for both."""
        gt_dir = tmp_path / "gt"
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        nested_file = gt_dir / "sequence2" / "gt" / "gt.txt"
        nested_file.parent.mkdir(parents=True)
        for gt_file in (gt_dir / "sequence1.txt", nested_file):
            gt_file.write_text("1,1,10,10,20,20,1,1\n")
        for sequence in ("sequence1", "sequence2"):
            (tracker_dir / f"{sequence}.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        return gt_dir, tracker_dir

    def test_seqmap_is_not_used_as_ground_truth(self, tmp_path: Path) -> None:
        """A map matching a selected sequence name does not supply that sequence's GT."""
        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / "seqmap.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = gt_dir / "seqmap.txt"
        seqmap.write_text("name\nseqmap\n")

        with pytest.raises(FileNotFoundError, match=r"Ground truth file not found: .*seqmap\.txt"):
            evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

    def test_seqmap_alias_is_not_a_flat_ground_truth_file(self, tmp_path: Path) -> None:
        """A hard link to the map cannot select the flat layout for a MOT sequence."""
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / "sequence1" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / "sequence1.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text("name\nsequence1\n")
        try:
            (gt_dir / "sequence1.txt").hardlink_to(seqmap)
        except OSError as exc:
            pytest.skip(f"Hard links are unavailable: {exc}")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap)

        assert list(result.sequences) == ["sequence1"]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(1.0)

    @pytest.mark.parametrize(
        ("gt_relpath", "hidden_relpath", "hidden_sequence"),
        [
            pytest.param("sequence1.txt", ".hidden.txt", ".hidden", id="flat-layout"),
            pytest.param("sequence1/gt/gt.txt", ".sequence1-backup/gt/gt.txt", ".sequence1-backup", id="mot-layout"),
            pytest.param("sequence1.txt", ".sequence2/gt/gt.txt", ".sequence2", id="hidden-mot-beside-flat"),
        ],
    )
    def test_hidden_entries_are_not_treated_as_sequences(
        self,
        tmp_path: Path,
        gt_relpath: str,
        hidden_relpath: str,
        hidden_sequence: str,
    ) -> None:
        """A hidden ground-truth entry is skipped instead of being evaluated as a sequence.

        Backup and sync tools can leave hidden copies next to the sequences (`.sequence1-backup/gt/gt.txt`). Such a copy
        is not a sequence to evaluate. The hidden entry gets its own prediction file here, so the test pins discovery
        itself rather than an evaluator that merely skips sequences without predictions.
        """
        gt_dir = tmp_path / "gt"
        for relpath in (gt_relpath, hidden_relpath):
            gt_file = gt_dir / relpath
            gt_file.parent.mkdir(parents=True, exist_ok=True)
            gt_file.write_text("1,1,10,10,20,20,1,1\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / "sequence1.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        (tracker_dir / f"{hidden_sequence}.txt").write_text("1,1,10,10,20,20,0.9,1\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, metrics=["CLEAR"])

        assert list(result.sequences) == ["sequence1"]

    def test_hidden_root_file_does_not_switch_mot_layout_to_flat(self, tmp_path: Path) -> None:
        """A hidden `.txt` file at the root of a MOT-layout `gt_dir` leaves the layout detected as MOT.

        Format detection used to count hidden root files, so `.notes.txt` next to `sequence1/gt/gt.txt` selected the
        flat layout, whose discovery skips hidden files and then found no sequence at all (`ValueError`).
        """
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / "sequence1" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        (gt_dir / ".notes.txt").write_text("scratch\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / "sequence1.txt").write_text("1,1,10,10,20,20,0.9,1\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, metrics=["CLEAR"])

        assert list(result.sequences) == ["sequence1"]

    @pytest.mark.parametrize("hidden_flat_backup", [False, True])
    def test_seqmap_selects_hidden_mot_sequence(self, tmp_path: Path, hidden_flat_backup: bool) -> None:
        """A `seqmap` still evaluates a MOT-layout sequence directory whose name starts with `.`.

        Discovery skips hidden directories, so the seqmap is the documented way to include one. Layout detection must
        keep seeing such a directory as MOT; otherwise a `gt_dir` holding only hidden sequences is read as flat and the
        seqmap entry resolves to a missing `.5.txt`.
        """
        gt_dir = tmp_path / "gt"
        gt_file = gt_dir / ".5" / "gt" / "gt.txt"
        gt_file.parent.mkdir(parents=True)
        gt_file.write_text("1,1,10,10,20,20,1,1\n")
        if hidden_flat_backup:
            (gt_dir / ".5.txt").write_text("1,1,100,100,20,20,1,1\n")
        tracker_dir = tmp_path / "trackers"
        tracker_dir.mkdir()
        (tracker_dir / ".5.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        seqmap = tmp_path / "seqmap.txt"
        seqmap.write_text("name\n.5\n")

        result = evaluate_mot_sequences(gt_dir, tracker_dir, seqmap=seqmap, metrics=["CLEAR"])

        assert list(result.sequences) == [".5"]
        assert result.aggregate.CLEAR is not None
        assert result.aggregate.CLEAR.MOTA == pytest.approx(1.0)


class TestTableColumns:
    """Tables warn about unavailable columns while preserving computed output."""

    @pytest.fixture
    def benchmark_dirs(self, tmp_path: Path) -> tuple[Path, Path]:
        """Create flat-layout GT and tracker directories holding one perfectly tracked sequence."""
        gt_dir = tmp_path / "gt"
        tracker_dir = tmp_path / "trackers"
        gt_dir.mkdir()
        tracker_dir.mkdir()
        (gt_dir / "sequence1.txt").write_text("1,1,10,10,20,20,1,1\n")
        (tracker_dir / "sequence1.txt").write_text("1,1,10,10,20,20,0.9,1\n")
        return gt_dir, tracker_dir

    @pytest.mark.parametrize(
        ("columns", "missing"),
        [
            pytest.param(["MOTA", "HOTA"], "HOTA", id="uncomputed-family"),
            pytest.param(["MOTA", "IDSw"], "IDSw", id="misspelled"),
            pytest.param(["MOTA", "HOTA", "IDSw"], "HOTA, IDSw", id="multiple-invalid"),
        ],
    )
    def test_sequence_table_warns_and_keeps_valid_columns(
        self, sample_mot_files: tuple[Path, Path], columns: list[str], missing: str
    ) -> None:
        """Unavailable columns are named together while computed values remain visible."""
        result = evaluate_mot_sequence(*sample_mot_files, metrics=["CLEAR"])

        with pytest.warns(UserWarning, match=missing):
            rows = result.table(columns=columns).splitlines()

        assert rows[0].split() == ["Sequence", "MOTA"]
        assert rows[-1].split()[-1] == "100.000"

    def test_benchmark_table_falls_back_when_all_columns_are_invalid(self, benchmark_dirs: tuple[Path, Path]) -> None:
        """An entirely invalid selection falls back to the available default columns."""
        result = evaluate_mot_sequences(*benchmark_dirs, metrics=["CLEAR"])

        with pytest.warns(UserWarning, match="IDSw"):
            table = result.table(columns=["IDSw"])

        assert table == result.table()

    def test_table_keeps_real_values_for_computed_columns(self, benchmark_dirs: tuple[Path, Path]) -> None:
        """Columns from every requested family still render, including a genuine score."""
        result = evaluate_mot_sequences(*benchmark_dirs, metrics=["CLEAR", "HOTA", "Identity"])

        rows = result.table(columns=["MOTA", "HOTA", "IDF1", "IDSW"]).splitlines()

        assert rows[-1].split() == ["COMBINED", "100.000", "100.000", "100.000", "0"]

    @pytest.mark.parametrize("benchmark", [False, True])
    def test_cli_saves_results_when_a_column_is_unavailable(
        self,
        sample_mot_files: tuple[Path, Path],
        benchmark_dirs: tuple[Path, Path],
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        benchmark: bool,
    ) -> None:
        """Both CLI modes warn, render valid metrics, and save the computed JSON."""
        output = tmp_path / "results.json"
        gt_path, tracker_path = sample_mot_files
        gt_dir, tracker_dir = benchmark_dirs
        with pytest.warns(UserWarning, match="HOTA"):
            exit_code = eval_command(
                gt=None if benchmark else gt_path,
                predictions=None if benchmark else tracker_path,
                gt_dir=gt_dir if benchmark else None,
                predictions_dir=tracker_dir if benchmark else None,
                columns=["MOTA", "HOTA"],
                output=output,
            )

        captured = capsys.readouterr()
        assert exit_code == 0
        assert "MOTA" in captured.out
        assert "HOTA" not in captured.out
        assert output.exists()
