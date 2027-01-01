# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""CLI-level tests for trackers/cli/tune.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from trackers.cli.__main__ import main
from trackers.cli.track import ReIDModelConfig
from trackers.cli.tune import TrackerSelection, tune_command
from trackers.reid.config import ReIDConfig


class TestTune:
    def test_returns_1_on_invalid_tracker(self, tmp_path: Path) -> None:
        """Invalid tracker ID causes tune_command() to return exit code 1."""
        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        result = tune_command(TrackerSelection(name="nonexistent_tracker_xyz"), gt_dir, det_dir)
        assert result == 1

    def test_returns_1_on_missing_files(self, tmp_path: Path) -> None:
        """FileNotFoundError from Tuner (missing sequence files) returns exit code 1."""
        gt_dir = tmp_path / "gt"
        gt_dir.mkdir()
        det_dir = tmp_path / "det"
        det_dir.mkdir()
        # bytetrack is registered; empty det_dir → FileNotFoundError via Tuner
        result = tune_command(TrackerSelection(name="bytetrack"), gt_dir, det_dir)
        assert result == 1

    def test_returns_1_on_import_error(self, tmp_path: Path) -> None:
        """ImportError (e.g. optuna not installed) causes tune_command() to return 1."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        with patch(
            "trackers.tune.Tuner",
            side_effect=ImportError("optuna is required"),
        ):
            result = tune_command(TrackerSelection(name="bytetrack"), gt_dir, det_dir)
        assert result == 1

    def test_returns_0_on_success(self, tmp_path: Path) -> None:
        """tune_command() returns 0 when Tuner.run() completes without error."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        mock_tuner = MagicMock()
        mock_tuner.run.return_value = {"high_thresh": 0.6}
        mock_tuner.study = None
        with patch("trackers.tune.Tuner", return_value=mock_tuner):
            result = tune_command(TrackerSelection(name="bytetrack"), gt_dir, det_dir)
        assert result == 0

    def test_writes_json_output_on_success(self, tmp_path: Path) -> None:
        """Best parameters are written to the output JSON file on success."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        output_path = tmp_path / "out" / "params.json"
        best = {"high_thresh": 0.6, "match_thresh": 0.8}
        mock_tuner = MagicMock()
        mock_tuner.run.return_value = best
        mock_tuner.study = None
        with patch("trackers.tune.Tuner", return_value=mock_tuner):
            result = tune_command(TrackerSelection(name="bytetrack"), gt_dir, det_dir, output=output_path)
        assert result == 0
        assert output_path.exists()
        assert json.loads(output_path.read_text()) == best

    def test_returns_1_on_oserror_writing_output(self, tmp_path: Path) -> None:
        """OSError while writing output file returns exit code 1."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        output_path = tmp_path / "params.json"
        mock_tuner = MagicMock()
        mock_tuner.run.return_value = {"high_thresh": 0.6}
        mock_tuner.study = None
        with (
            patch("trackers.tune.Tuner", return_value=mock_tuner),
            patch.object(Path, "write_text", side_effect=OSError("permission denied")),
        ):
            result = tune_command(TrackerSelection(name="bytetrack"), gt_dir, det_dir, output=output_path)
        assert result == 1

    def test_returns_1_on_tuner_run_exception(self, tmp_path: Path) -> None:
        """Exception from tuner.run() causes tune_command() to return exit code 1."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        mock_tuner = MagicMock()
        mock_tuner.run.side_effect = RuntimeError("optimization failed")
        with patch("trackers.tune.Tuner", return_value=mock_tuner):
            result = tune_command(TrackerSelection(name="bytetrack"), gt_dir, det_dir)
        assert result == 1


class TestTuneOutputThatIsInput:
    """``--output`` cannot replace a file that the same run reads."""

    @staticmethod
    def _write_inputs(root: Path) -> None:
        """Write one sequence with ground truth in the nested MOT layout, and a map that selects it."""
        (root / "gt" / "seq1" / "gt").mkdir(parents=True)
        (root / "det").mkdir()
        (root / "gt" / "seq1" / "gt" / "gt.txt").write_text("1,1,10,20,100,80,1,1\n2,1,10,20,100,80,1,1\n")
        (root / "det" / "seq1.txt").write_text("1,-1,10,20,100,80,0.9\n2,-1,10,20,100,80,0.9\n")
        (root / "map.txt").write_text("name\nseq1\n")
        (root / "images" / "seq1" / "img1").mkdir(parents=True)
        (root / "images" / "seq1" / "img1" / "000001.jpg").write_text("frame")

    @pytest.mark.parametrize(
        ("output", "linked_to", "kind"),
        [
            pytest.param("det/seq1.txt", None, "detection", id="detection"),
            pytest.param("gt/seq1/gt/gt.txt", None, "ground-truth", id="ground-truth"),
            pytest.param("map.txt", None, "seqmap", id="seqmap"),
            pytest.param("images/seq1/img1/000001.jpg", None, "frame", id="frame"),
            pytest.param("det/../det/seq1.txt", None, "detection", id="other-spelling"),
            pytest.param("best.json", "det/seq1.txt", "detection", id="hard-link"),
        ],
    )
    def test_is_rejected_before_trials(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        output: str,
        linked_to: str | None,
        kind: str,
    ) -> None:
        """The command exits 1 without running a trial, and the input keeps its content."""
        pytest.importorskip("optuna")
        self._write_inputs(tmp_path)
        if linked_to is not None:
            try:
                (tmp_path / output).hardlink_to(tmp_path / linked_to)
            except OSError as exc:
                pytest.skip(f"Links are unavailable: {exc}")
        before = (tmp_path / output).read_text()

        with patch("trackers.tune.Tuner.run", autospec=True, return_value={}) as run:
            exit_code = tune_command(
                TrackerSelection(name="bytetrack"),
                tmp_path / "gt",
                tmp_path / "det",
                seqmap=tmp_path / "map.txt",
                images_dir=tmp_path / "images",
                output=tmp_path / output,
            )

        assert exit_code == 1
        assert capsys.readouterr().err.startswith(f"Error: --output is a {kind} file of this run: ")
        assert (tmp_path / output).read_text() == before
        run.assert_not_called()

    @pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="Only checked for Unix users without root access")
    @pytest.mark.parametrize("mode", [0o111, 0o311], ids=["0111", "0311"])
    @pytest.mark.parametrize(
        ("output", "is_frame"),
        [
            pytest.param("best.json", False, id="new-file"),
            pytest.param("det/earlier.json", False, id="existing-file"),
            pytest.param("images/seq1/img1/000001.jpg", True, id="frame"),
            pytest.param("alias.json", True, id="hard-link-to-later-frame"),
        ],
    )
    def test_frames_folder_without_list_permission(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], output: str, is_frame: bool, mode: int
    ) -> None:
        """Frames are read by their names, so such a folder tunes as before and its frames stay protected."""
        pytest.importorskip("optuna")
        self._write_inputs(tmp_path)
        (tmp_path / "det" / "earlier.json").write_text("{}")
        frames = tmp_path / "images" / "seq1" / "img1"
        (frames / "000002.jpg").write_text("frame")
        (tmp_path / "alias.json").hardlink_to(frames / "000002.jpg")

        frames.chmod(mode)
        try:
            with patch("trackers.tune.Tuner.run", autospec=True, return_value={"high_conf_det_threshold": 0.6}):
                exit_code = tune_command(
                    TrackerSelection(name="bytetrack"),
                    tmp_path / "gt",
                    tmp_path / "det",
                    images_dir=tmp_path / "images",
                    output=tmp_path / output,
                )
        finally:
            frames.chmod(0o700)

        error = capsys.readouterr().err
        if is_frame:
            assert exit_code == 1
            assert error.startswith("Error: --output is a frame file of this run: ")
            assert (tmp_path / output).read_text() == "frame"
        else:
            assert (exit_code, error) == (0, "")
            assert json.loads((tmp_path / output).read_text()) == {"high_conf_det_threshold": 0.6}

    def test_new_file_in_detections_folder_is_accepted(self, tmp_path: Path) -> None:
        """Only the files of the run are protected, not the folders that hold them."""
        pytest.importorskip("optuna")
        self._write_inputs(tmp_path)
        output = tmp_path / "det" / "best.json"

        with patch("trackers.tune.Tuner.run", autospec=True, return_value={"high_conf_det_threshold": 0.6}):
            exit_code = tune_command(
                TrackerSelection(name="bytetrack"), tmp_path / "gt", tmp_path / "det", output=output
            )

        assert exit_code == 0
        assert json.loads(output.read_text()) == {"high_conf_det_threshold": 0.6}


class TestTuneClassConfig:
    """``trackers tune --class_config`` accepts the same values as ``trackers eval`` and scores the trials with them."""

    @pytest.mark.parametrize(
        ("value", "other_class"),
        [
            pytest.param("mot20", 6, id="preset"),
            pytest.param('{"distractor_classes": [6]}', 6, id="inline-json"),
            pytest.param('{"distractor_classes": [0]}', 0, id="inline-json-class-below-one"),
        ],
    )
    def test_option_reaches_the_score(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        value: str,
        other_class: int,
    ) -> None:
        """A tracked object of another class does not lower MOTA when the option names that class as a distractor.

        Class 0 also passes the check before the trials only when that check uses the option.
        """
        pytest.importorskip("optuna")
        for directory in ("gt", "det"):
            (tmp_path / directory).mkdir()
        (tmp_path / "gt" / "seq1.txt").write_text(
            f"1,1,10,20,100,80,1,1\n1,2,500,500,100,80,1,{other_class}\n"
            f"2,1,10,20,100,80,1,1\n2,2,500,500,100,80,1,{other_class}\n"
        )
        (tmp_path / "det" / "seq1.txt").write_text(
            "1,-1,10,20,100,80,0.9\n1,-1,500,500,100,80,0.9\n2,-1,10,20,100,80,0.9\n2,-1,500,500,100,80,0.9\n"
        )
        options = ["--gt_dir", str(tmp_path / "gt"), "--detections_dir", str(tmp_path / "det")]
        options += ["--objective", "MOTA", "--n_trials", "1", "--class_config", value]
        monkeypatch.setattr("sys.argv", ["trackers", "tune", "--tracker", "bytetrack", *options])

        with pytest.warns(UserWarning, match="beta"):
            exit_code = main()

        assert exit_code == 0
        assert "Best MOTA: 0.5000" in capsys.readouterr().out


class TestTuneReID:
    """``--reid`` options load one encoder and hand it to the tuner."""

    def test_encoder_and_search_space_reach_the_tuner_and_encoder_is_left_out_of_output(self, tmp_path: Path) -> None:
        encoder = object()
        space = {"reid_config.appearance_threshold": {"type": "uniform", "range": [0.02, 0.15]}}
        output_path = tmp_path / "best.json"
        mock_tuner = MagicMock()
        mock_tuner.run.return_value = {"reid_config": ReIDConfig(appearance_threshold=0.2), "reid_model": encoder}
        mock_tuner.study = None
        with (
            patch("trackers.cli.tune._load_reid_model", return_value=encoder),
            patch("trackers.tune.Tuner", return_value=mock_tuner) as tuner_class,
        ):
            result = tune_command(
                TrackerSelection(name="botsort"),
                tmp_path,
                tmp_path,
                reid=ReIDModelConfig(model="fastreid_mot17_sbs50"),
                search_space=space,
                fixed_defaults=["lost_track_buffer"],
                output=output_path,
            )
        assert result == 0
        assert tuner_class.call_args.kwargs["fixed_params"]["reid_model"] is encoder
        assert tuner_class.call_args.kwargs["fixed_defaults"] == ["lost_track_buffer"]
        assert tuner_class.call_args.kwargs["search_space"] == space
        assert json.loads(output_path.read_text()) == {
            "reid_config": {
                "ema_alpha": 0.9,
                "appearance_threshold": 0.2,
                "proximity_threshold": 0.5,
                "fusion": "botsort",
                "appearance_weight": 0.75,
                "adaptive_weight_cap": 0.5,
            }
        }

    def test_returns_1_when_encoder_fails_to_load(self, tmp_path: Path) -> None:
        with patch("trackers.cli.tune._load_reid_model", side_effect=ValueError("Failed to load ReID model: x")):
            result = tune_command(
                TrackerSelection(name="botsort"), tmp_path, tmp_path, reid=ReIDModelConfig(model="missing")
            )
        assert result == 1


class TestCliInvocation:
    """tune_command() is wired into the jsonargparse CLI with the expected args."""

    @staticmethod
    def _invoke(args: list[str], spy: list[dict]) -> object:
        """Run jsonargparse.CLI() with a recording spy for `tune_command`.

        The spy mirrors the real signature so jsonargparse can introspect it.
        """
        from jsonargparse import CLI

        from trackers.cli.tune import tune_command as real_tune

        def spy_tune(
            tracker: str,
            gt_dir: Path,
            detections_dir: Path,
            objective: str = "HOTA",
            n_trials: int = 100,
            metrics: list[str] | None = None,
            threshold: float = 0.5,
            seqmap: Path | None = None,
            fixed_params: dict | None = None,
            fixed_defaults: list[str] | None = None,
            images_dir: Path | None = None,
            enqueue_defaults: bool = True,
            seed: int | None = None,
            output: Path | None = None,
        ) -> int:
            spy.append(
                dict(
                    tracker=tracker,
                    gt_dir=gt_dir,
                    detections_dir=detections_dir,
                    objective=objective,
                    n_trials=n_trials,
                    metrics=metrics,
                    threshold=threshold,
                    seqmap=seqmap,
                    fixed_params=fixed_params,
                    fixed_defaults=fixed_defaults,
                    images_dir=images_dir,
                    enqueue_defaults=enqueue_defaults,
                    seed=seed,
                    output=output,
                )
            )
            return 0

        # Copy the docstring so jsonargparse's introspection matches the real function.
        spy_tune.__doc__ = real_tune.__doc__
        return CLI({"tune": spy_tune}, as_positional=False, args=args)

    def test_cli_dispatch_to_tune(self, tmp_path: Path) -> None:
        """jsonargparse.CLI() parses the tune subcommand and forwards args."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        spy: list[dict] = []
        result = self._invoke(
            [
                "tune",
                "--tracker",
                "sort",
                "--gt_dir",
                str(gt_dir),
                "--detections_dir",
                str(det_dir),
                "--objective",
                "MOTA",
                "--n_trials",
                "50",
                "--fixed_defaults",
                '["lost_track_buffer"]',
            ],
            spy,
        )
        assert result == 0
        assert len(spy) == 1
        assert spy[0]["tracker"] == "sort"
        assert spy[0]["gt_dir"] == gt_dir
        assert spy[0]["detections_dir"] == det_dir
        assert spy[0]["objective"] == "MOTA"
        assert spy[0]["n_trials"] == 50
        assert spy[0]["fixed_defaults"] == ["lost_track_buffer"]

    @pytest.mark.parametrize(
        "flag,arg_value,attr,expected",
        [
            ("--objective", "HOTA", "objective", "HOTA"),
            ("--n_trials", "100", "n_trials", 100),
            ("--threshold", "0.5", "threshold", 0.5),
        ],
    )
    def test_cli_defaults(
        self,
        tmp_path: Path,
        flag: str,
        arg_value: str,
        attr: str,
        expected: object,
    ) -> None:
        """Optional flags carry their declared defaults when invoked via CLI."""
        gt_dir = tmp_path / "gt"
        det_dir = tmp_path / "det"
        spy: list[dict] = []
        self._invoke(
            [
                "tune",
                "--tracker",
                "sort",
                "--gt_dir",
                str(gt_dir),
                "--detections_dir",
                str(det_dir),
                flag,
                arg_value,
            ],
            spy,
        )
        assert spy[0][attr] == expected
