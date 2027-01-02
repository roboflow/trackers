#!/usr/bin/env python
# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""``trackers tune`` subcommand — Optuna hyperparameter optimisation."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from trackers.cli.track import DEFAULT_REID_MODEL, ReIDModelConfig, _load_reid_model, _reid_requested

# jsonargparse resolves ``tune_command``'s annotations when it builds the parser, as in ``trackers.cli.eval``.
from trackers.eval.mot_classes import MOTClassConfig, MOTClassPreset
from trackers.io.paths import _is_image_in_folder, _is_same_file
from trackers.reid.config import ReIDConfig


@dataclass
class TrackerSelection:
    """Tracking algorithm selection for ``tune``.

    A minimal, one-field counterpart to
    :class:`trackers.cli.track.TrackerOptions` — tune has no per-parameter CLI
    surface (that is what ``fixed_params`` and ``search_space`` are for), so
    only the algorithm selector needs a nested group.

    Attributes:
        name: Tracker ID to tune (e.g. ``bytetrack``, ``sort``, ``ocsort``).
            Discoverable via ``BaseTracker._registered_trackers()``.
            ``--tracker <id>`` is the shorthand spelling of
            ``--tracker.name <id>``, matching ``trackers track``.
    """

    name: str


def tune_command(
    tracker: TrackerSelection,
    gt_dir: Path,
    detections_dir: Path,
    objective: str = "HOTA",
    n_trials: int = 100,
    metrics: list[str] | None = None,
    threshold: float = 0.5,
    seqmap: Path | None = None,
    fixed_params: dict | None = None,
    images_dir: Path | None = None,
    enqueue_defaults: bool = True,
    seed: int | None = None,
    output: Path | None = None,
    reid: ReIDModelConfig | None = None,
    search_space: dict | None = None,
    fixed_defaults: list[str] | None = None,
    class_config: MOTClassPreset | MOTClassConfig = "mot17",
) -> int:
    """Tune tracker hyperparameters using Optuna.

    Args:
        tracker: Tracking algorithm selection.
        gt_dir: Directory of ground-truth MOT files, as ``{seq}.txt`` or ``{seq}/gt/gt.txt``.
        detections_dir: Directory of pre-computed detection files in MOT flat
            format (one ``{seq}.txt`` per sequence).
        objective: Scalar metric to maximise, e.g. ``MOTA``, ``HOTA``,
            ``AssA`` or ``IDF1``. Case-insensitive.
        n_trials: Number of Optuna trials to run.
        metrics: Metric families to compute. Options: ``CLEAR``, ``HOTA``,
            ``Identity``. Default: ``["CLEAR"]``. The family required by
            ``objective`` is added automatically if missing.
        threshold: IoU threshold for CLEAR and Identity matching.
        seqmap: Sequence map file listing sequences to evaluate.
        fixed_params: Tracker ``__init__`` kwargs held constant across all
            trials (e.g. ``{"enable_cmc": False}``).
        fixed_defaults: Tracker ``__init__`` parameter names held at their
            constructor defaults across all trials (e.g. ``["lost_track_buffer"]``).
        images_dir: MOT-style image root for frame-based features such as CMC.
            Frames are read from ``{images_dir}/{sequence}/img1/``.
        enqueue_defaults: When ``True`` (default), the first trial evaluates
            the tracker's default parameters before Optuna sampling begins.
        seed: Random seed for Optuna's TPE sampler for reproducible runs.
        output: Output JSON file for best parameters.
        reid: ReID encoder to tune with, for trackers that accept one (BoT-SORT). Same options as ``trackers track``:
            ``model``, ``device``, and ``architecture`` for bare weight files; on the command line,
            ``--reid.model fastreid_mot17_sbs50``. The encoder is loaded once and held fixed, and
            ``reid_config.appearance_threshold`` and ``reid_config.proximity_threshold`` are added to the search.
            Requires ``images_dir``. Default: no encoder.
        search_space: Entries that replace or add to the tracker's search
            space for this run, e.g. a narrower ``reid_config.appearance_threshold``
            range for an encoder whose useful distances are small.
        class_config: MOT class preset ("mot17", "mot20") or custom config.
            Defaults to "mot17".

    Returns:
        Exit code: ``0`` on success, ``1`` on error.
    """
    if metrics is None:
        metrics = ["CLEAR"]

    reid_enabled = False
    if reid is not None:
        try:
            reid_enabled = _reid_requested(reid)
            if reid_enabled:
                fixed_params = {**(fixed_params or {}), "reid_model": _load_reid_model(reid)}
        except (ValueError, ImportError) as e:
            print(str(e), file=sys.stderr)
            return 1

    from trackers.tune import Tuner

    try:
        tuner = Tuner(
            tracker_id=tracker.name,
            gt_dir=gt_dir,
            detections_dir=detections_dir,
            metrics=metrics,
            objective=objective,
            n_trials=n_trials,
            threshold=threshold,
            seqmap=seqmap,
            fixed_params=fixed_params,
            fixed_defaults=fixed_defaults,
            images_dir=images_dir,
            enqueue_defaults=enqueue_defaults,
            seed=seed,
            search_space=search_space,
            class_config=class_config,
        )
    except (ValueError, ImportError, FileNotFoundError) as e:
        print(str(e), file=sys.stderr)
        return 1

    if output:
        try:
            _reject_output_that_is_input(output, detections_dir, tuner._ground_truth, seqmap, images_dir)
        except (OSError, ValueError) as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    try:
        best_params = tuner.run()
    except Exception as e:
        print(f"Error during tuning: {e}", file=sys.stderr)
        return 1

    # The encoder is an object, not a JSON value, so the saved parameters are the tracker's own.
    best_params.pop("reid_model", None)
    print(f"\nBest parameters for {tracker.name}:")
    for name, value in best_params.items():
        print(f"  {name}: {value}")
    if reid_enabled and reid is not None:
        print(f"  reid model: {reid.model or DEFAULT_REID_MODEL}")
    if tuner.study is not None:
        print(f"\nBest {objective}: {tuner.study.best_value:.4f}")

    if output:
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            serializable = {k: asdict(v) if isinstance(v, ReIDConfig) else v for k, v in best_params.items()}
            output.write_text(json.dumps(serializable, indent=2))
        except OSError as e:
            print(f"Error writing output: {e}", file=sys.stderr)
            return 1
        print(f"\nResults saved to: {output}")

    return 0


def _reject_output_that_is_input(
    output: Path,
    detections_dir: Path,
    ground_truth: list[tuple[str, Path]],
    seqmap: Path | None,
    images_dir: Path | None,
) -> None:
    """Check that the output file would not replace a file that the same run reads.

    Args:
        output: Output JSON file.
        detections_dir: Directory of the detection files.
        ground_truth: Name and ground-truth file of every tuned sequence.
        seqmap: Sequence map file, if any.
        images_dir: Image root with the frames of every sequence, if any.

    Raises:
        ValueError: If the output leads to a detection, ground-truth, sequence map or frame file, also through links.
        OSError: If the paths cannot be inspected.
    """
    inputs = [("seqmap", seqmap)] if seqmap is not None else []
    for name, ground_truth_path in ground_truth:
        inputs += [("detection", detections_dir / f"{name}.txt"), ("ground-truth", ground_truth_path)]
    for kind, path in inputs:
        if _is_same_file(output, path):
            raise ValueError(f"--output is a {kind} file of this run: '{path}'. Use another output path.")
    if images_dir is None:
        return
    for name, _ in ground_truth:
        frames = images_dir / name / "img1"
        if frames.is_dir() and _is_image_in_folder(output, frames, by_mot_name=True):
            raise ValueError(f"--output is a frame file of this run: '{output}'. Use another output path.")
