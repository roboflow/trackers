# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import locale
import logging
import os
import warnings
from codecs import BOM_UTF8
from collections.abc import Iterable
from contextlib import suppress
from io import StringIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal

from trackers.eval.clear import aggregate_clear_metrics, compute_clear_metrics
from trackers.eval.hota import aggregate_hota_metrics, compute_hota_metrics
from trackers.eval.identity import aggregate_identity_metrics, compute_identity_metrics
from trackers.eval.mot_classes import (
    MOT_CLASS_PRESETS,
    MOTClassConfig,
    MOTClassPreset,
    resolve_mot_class_config,
)
from trackers.eval.results import (
    BenchmarkResult,
    CLEARMetrics,
    HOTAMetrics,
    IdentityMetrics,
    SequenceResult,
)
from trackers.io.mot import _MOT_READ_ENCODING, _MOTFrameData, _prepare_mot_sequence, load_mot_file

logger = logging.getLogger(__name__)

SUPPORTED_METRICS = ["CLEAR", "HOTA", "Identity"]

#: Sequence-name prefix of the MOT20 benchmark, whose ground truth needs the `mot20` class preset.
_MOT20_SEQUENCE_PREFIX = "MOT20-"


def _load_predictions(path: str | Path) -> dict[int, _MOTFrameData]:
    """Load a tracker's MOT results, reading a file with no rows as a tracker that output nothing.

    `trackers track` writes such a file for a video with no tracks, and it is a valid result that scores zero.
    A ground-truth file with no rows stays an error in `load_mot_file`.

    Args:
        path: Path to the tracker's MOT format text file.

    Returns:
        Dictionary mapping frame numbers to the tracker's detections, empty if the file has no rows.
    """
    path = Path(path)
    if path.exists():
        # Decode as `load_mot_file` does, so a file holding only a byte order mark counts as having no rows.
        with open(path, encoding=_MOT_READ_ENCODING) as f:
            if not any(line.strip() for line in f):
                return {}
    return load_mot_file(path)


def evaluate_mot_sequence(
    gt_path: str | Path,
    tracker_path: str | Path,
    metrics: list[str] | None = None,
    threshold: float = 0.5,
    class_config: MOTClassPreset | MOTClassConfig = "mot17",
) -> SequenceResult:
    """Evaluate a single multi-object tracking result against ground truth. Computes
    standard multi-object tracking metrics (CLEAR MOT, HOTA, Identity) for one sequence
    by matching predicted tracks to ground-truth tracks using per-frame IoU
    (Intersection over Union).

    !!! tip "TrackEval parity"

        This evaluation code is intentionally designed to match the core matching logic
        and metric calculations of
        [TrackEval](https://github.com/JonathonLuiten/TrackEval).

    Args:
        gt_path: Path to the ground-truth MOT file.
        tracker_path: Path to the tracker MOT file.
        metrics: Metric families to compute. Supported values are
            `["CLEAR", "HOTA", "Identity"]`. Defaults to `["CLEAR"]`.
        threshold: IoU threshold for `CLEAR` and `Identity` matching. Defaults
            to `0.5`. `HOTA` evaluates across multiple thresholds internally.
        class_config: MOT class preset ("mot17", "mot20") or custom `MOTClassConfig`.
            Defaults to "mot17".

    Returns:
        `SequenceResult` with `CLEAR`, `HOTA`, and/or `Identity` populated based
            on `metrics`. Its `sequence` is named after `<seq>` for the MOT layout `<seq>/gt/gt.txt`,
            otherwise after the ground-truth file stem.

    Raises:
        FileNotFoundError: If `gt_path` or `tracker_path` does not exist.
        ValueError: If an unsupported metric family is requested, if `class_config` is neither a supported
            preset name nor a `MOTClassConfig`, if a ground-truth row not marked ignored has a class below 1
            that `class_config` does not name, or if a file is invalid, for example because a box value is not
            finite or a frame number is above 50 million.

    Examples:
        >>> from trackers.eval import evaluate_mot_sequence  # doctest: +SKIP
        >>>
        >>> result = evaluate_mot_sequence(  # doctest: +SKIP
        ...     gt_path="data/MOT17-02/gt/gt.txt",
        ...     tracker_path="data/trackers/MOT17-02.txt",
        ...     metrics=["CLEAR", "HOTA", "Identity"],
        ... )
        >>>
        >>> result.CLEAR.MOTA  # doctest: +SKIP
        0.756
        >>>
        >>> result.table(columns=["MOTA", "HOTA", "IDF1", "IDSW"])  # doctest: +SKIP
        Sequence    MOTA    HOTA    IDF1  IDSW
        --------------------------------------
        MOT17-02  75.600  62.300  72.100    42
    """
    validated_metrics = _validate_metrics(metrics)
    resolved_class_config = resolve_mot_class_config(class_config)

    gt_path = Path(gt_path)
    tracker_path = Path(tracker_path)

    seq_name = _sequence_name_from_gt_path(gt_path)
    _warn_if_mot20_sequences_use_mot17_config([seq_name], resolved_class_config)

    return _evaluate_mot_sequence_resolved(
        gt_path=gt_path,
        tracker_path=tracker_path,
        sequence=seq_name,
        metrics=validated_metrics,
        threshold=threshold,
        class_config=resolved_class_config,
    )


def _sequence_name_from_gt_path(gt_path: Path) -> str:
    """Name the sequence that a ground-truth file belongs to.

    MOT layout stores ground truth as `<seq>/gt/gt.txt`, so those files are named after `<seq>`. Any other file,
    including a flat `<name>.txt` or a bare `gt.txt`, keeps its file stem. The path is normalized lexically, so a
    relative `gt/gt.txt` or `../gt/gt.txt` resolves against the working directory without following symlinks.

    Args:
        gt_path: Path to the ground-truth MOT file.

    Returns:
        The sequence directory name for `<seq>/gt/gt.txt`, otherwise the file stem.
    """
    normalized = Path(os.path.abspath(gt_path))
    if normalized.name == "gt.txt" and normalized.parent.name == "gt" and normalized.parent.parent.name:
        return normalized.parent.parent.name
    return gt_path.stem


def _evaluate_mot_sequence_resolved(
    gt_path: Path,
    tracker_path: Path,
    sequence: str,
    metrics: list[str],
    threshold: float,
    class_config: MOTClassConfig,
) -> SequenceResult:
    """Compute the requested metrics for one sequence from already-validated inputs.

    Shared by `evaluate_mot_sequence` and `evaluate_mot_sequences`, which validate `metrics`, resolve `class_config`
    and emit the MOT20 warning themselves, so this worker never warns.

    Args:
        gt_path: Path to the ground-truth MOT file.
        tracker_path: Path to the tracker MOT file.
        sequence: Sequence name to report in the result.
        metrics: Validated metric families to compute.
        threshold: IoU threshold for `CLEAR` and `Identity` matching.
        class_config: Resolved MOT class configuration.

    Returns:
        `SequenceResult` named `sequence`.

    Raises:
        FileNotFoundError: If `gt_path` or `tracker_path` does not exist.
    """
    # Load data
    gt_data = load_mot_file(gt_path)
    tracker_data = _load_predictions(tracker_path)

    # Prepare sequence (compute IoU, remap IDs)
    seq_data = _prepare_mot_sequence(
        gt_data, tracker_data, class_config=class_config, ground_truth_path=gt_path, tracker_path=tracker_path
    )

    # Compute metrics
    clear_metrics: CLEARMetrics | None = None
    hota_metrics: HOTAMetrics | None = None
    identity_metrics: IdentityMetrics | None = None

    if "CLEAR" in metrics:
        clear_metrics_dict = compute_clear_metrics(
            seq_data.gt_ids,
            seq_data.tracker_ids,
            seq_data.similarity_scores,
            threshold=threshold,
        )
        clear_metrics_dict["CLR_Frames"] = seq_data.num_frames  # the lists leave out frames without rows
        clear_metrics = CLEARMetrics.from_dict(clear_metrics_dict)

    if "HOTA" in metrics:
        hota_dict = compute_hota_metrics(
            seq_data.gt_ids,
            seq_data.tracker_ids,
            seq_data.similarity_scores,
        )
        hota_metrics = HOTAMetrics.from_dict(hota_dict)

    if "Identity" in metrics:
        identity_dict = compute_identity_metrics(
            seq_data.gt_ids,
            seq_data.tracker_ids,
            seq_data.similarity_scores,
            threshold=threshold,
        )
        identity_metrics = IdentityMetrics.from_dict(identity_dict)

    # Build result
    return SequenceResult(
        sequence=sequence,
        CLEAR=clear_metrics,
        HOTA=hota_metrics,
        Identity=identity_metrics,
    )


def evaluate_mot_sequences(
    gt_dir: str | Path,
    tracker_dir: str | Path,
    seqmap: str | Path | None = None,
    metrics: list[str] | None = None,
    threshold: float = 0.5,
    class_config: MOTClassPreset | MOTClassConfig = "mot17",
) -> BenchmarkResult:
    """Evaluate multiple multi-object tracking results against ground truth. Computes
    standard multi-object tracking metrics (CLEAR MOT, HOTA, Identity) across one or
    more sequences by matching predicted tracks to ground-truth tracks using
    per-frame IoU (Intersection over Union). Returns both per-sequence and aggregated
    (combined) results.

    !!! tip "TrackEval parity"

        This evaluation code is intentionally designed to match the core matching logic
        and metric calculations of
        [TrackEval](https://github.com/JonathonLuiten/TrackEval).

    !!! tip "Supported dataset layouts"

        Both `gt_dir` and `tracker_dir` should point directly at the parent directory
        of the sequences. The evaluator auto-detects which layout you're using.

        === "MOT layout"

            ```
            gt_dir/
            ├── MOT17-02-FRCNN/
            │   └── gt/gt.txt
            ├── MOT17-04-FRCNN/
            │   └── gt/gt.txt
            └── MOT17-05-FRCNN/
                └── gt/gt.txt

            tracker_dir/
            ├── MOT17-02-FRCNN.txt
            ├── MOT17-04-FRCNN.txt
            └── MOT17-05-FRCNN.txt
            ```

        === "Flat layout"

            ```
            gt_dir/
            ├── MOT17-02.txt
            ├── MOT17-04.txt
            ├── MOT17-05.txt
            └── ...

            tracker_dir/
            ├── MOT17-02.txt
            ├── MOT17-04.txt
            ├── MOT17-05.txt
            └── ...
            ```

    Args:
        gt_dir: Directory containing ground-truth data. Should be the direct
            parent of the sequence folders (MOT layout) or sequence files
            (flat layout).
        tracker_dir: Directory containing tracker prediction files (`{seq}.txt`).
        seqmap: Optional sequence map. If provided, only those sequences are
            evaluated, and their ground-truth files guide layout detection.
        metrics: Metric families to compute. Supported values are
            `["CLEAR", "HOTA", "Identity"]`. Defaults to `["CLEAR"]`.
        threshold: IoU threshold for `CLEAR` and `Identity`. Defaults to `0.5`.
        class_config: MOT class preset ("mot17", "mot20") or custom `MOTClassConfig`.
            Defaults to "mot17".

    Returns:
        `BenchmarkResult` with per-sequence results and a `COMBINED` aggregate.

    Raises:
        FileNotFoundError: If `gt_dir` or `tracker_dir` does not exist.
        ValueError: If no sequences are found, if no `seqmap` is given and `gt_dir` has flat files next to a
            nested sequence without a flat file of the same name, because that sequence would be skipped,
            if a `seqmap` entry names no file (one that leads out of the folders is deprecated and only warns),
            if an unsupported metric family is requested, if `class_config`
            is neither a supported preset name nor a `MOTClassConfig`, if a ground-truth row not marked ignored
            has a class below 1 that `class_config` does not name, or if a file is invalid, for example because a
            box value is not finite or a frame number is above 50 million.

    Examples:
        Auto-detect layout and evaluate all sequences:

        >>> from trackers.eval import evaluate_mot_sequences  # doctest: +SKIP
        >>>
        >>> result = evaluate_mot_sequences(  # doctest: +SKIP
        ...     gt_dir="data/gt/",
        ...     tracker_dir="data/trackers/",
        ...     metrics=["CLEAR", "HOTA", "Identity"],
        ... )
        >>>
        >>> result.table(columns=["MOTA", "HOTA", "IDF1", "IDSW"])  # doctest: +SKIP
        Sequence     MOTA    HOTA    IDF1  IDSW
        ---------------------------------------
        sequence1  74.800  60.900  71.200    37
        sequence2  76.100  63.200  72.500    45
        ---------------------------------------
        COMBINED   75.450  62.050  71.850    82
    """
    validated_metrics = _validate_metrics(metrics)
    resolved_class_config = resolve_mot_class_config(class_config)

    gt_dir = Path(gt_dir)
    tracker_dir = Path(tracker_dir)

    if not gt_dir.exists():
        raise FileNotFoundError(f"Ground truth directory not found: {gt_dir}")
    if not tracker_dir.exists():
        raise FileNotFoundError(f"Tracker directory not found: {tracker_dir}")

    seqmap_stat = None
    if seqmap is None:
        _reject_mixed_layouts(gt_dir)
        data_format = _detect_format(gt_dir)
        sequences = _discover_sequences(gt_dir, data_format)
    else:
        sequences = _parse_seqmap(seqmap)
        seqmap_stat = Path(seqmap).stat()
        data_format = _detect_format(gt_dir, sequences=sequences, seqmap_stat=seqmap_stat)
    logger.info("Detected format: %s", data_format)

    if not sequences:
        raise ValueError(f"No sequences found in {gt_dir}")

    _warn_if_mot20_sequences_use_mot17_config(sequences, resolved_class_config)
    return _evaluate_sequences(
        [(name, _get_ground_truth_path(gt_dir, name, data_format)) for name in sequences],
        tracker_dir,
        validated_metrics,
        threshold,
        resolved_class_config,
        seqmap_stat=seqmap_stat,
    )


def _evaluate_sequences(
    ground_truth: list[tuple[str, Path]],
    tracker_dir: Path,
    metrics: list[str],
    threshold: float,
    class_config: MOTClassConfig,
    *,
    seqmap_stat: os.stat_result | None = None,
) -> BenchmarkResult:
    """Score explicit sequence and ground-truth pairs and combine their metrics."""
    logger.info("Evaluating %d sequences...", len(ground_truth))

    # Evaluate each sequence
    sequence_results: dict[str, SequenceResult] = {}

    for seq_name, gt_path in ground_truth:
        tracker_path = tracker_dir / f"{seq_name}.txt"

        if not gt_path.exists() or _is_seqmap_file(gt_path, seqmap_stat):
            raise FileNotFoundError(f"Ground truth file not found: {gt_path}")
        if not tracker_path.exists():
            raise FileNotFoundError(f"Tracker file not found: {tracker_path}")

        sequence_results[seq_name] = _evaluate_mot_sequence_resolved(
            gt_path=gt_path,
            tracker_path=tracker_path,
            sequence=seq_name,
            metrics=metrics,
            threshold=threshold,
            class_config=class_config,
        )

    # Compute aggregate metrics
    aggregate = _aggregate_metrics(sequence_results, metrics)

    return BenchmarkResult(
        sequences=sequence_results,
        aggregate=aggregate,
    )


def _validate_metrics(metrics: list[str] | None) -> list[str]:
    """Apply the default metric family and reject unsupported ones before any file is read.

    Args:
        metrics: Requested metric families, or `None` for the default `["CLEAR"]`.

    Returns:
        The requested metric families, or `["CLEAR"]` when none were given.

    Raises:
        ValueError: If a requested metric family is not in `SUPPORTED_METRICS`.
    """
    if metrics is None:
        return ["CLEAR"]
    for metric in metrics:
        if metric not in SUPPORTED_METRICS:
            raise ValueError(f"Unsupported metric: {metric}. Supported metrics: {SUPPORTED_METRICS}")
    return metrics


def _warn_if_mot20_sequences_use_mot17_config(sequence_names: Iterable[str], class_config: MOTClassConfig) -> None:
    """Emit one warning when MOT20 sequences are about to be scored with the MOT17 class preset.

    Only the built-in `mot17` preset object triggers the warning (however the preset name was spelled); an explicit
    `MOTClassConfig` is treated as a deliberate choice and stays silent. All matching sequences are named in a single
    warning, so evaluating a whole benchmark warns once rather than once per sequence.

    Args:
        sequence_names: Names of the sequences about to be evaluated.
        class_config: Resolved MOT class configuration.
    """
    if class_config is not MOT_CLASS_PRESETS["mot17"]:
        return
    mot20_names = [name for name in sequence_names if name.startswith(_MOT20_SEQUENCE_PREFIX)]
    if not mot20_names:
        return
    quoted_names = ", ".join(f"'{name}'" for name in mot20_names)
    subject = f"Sequence {quoted_names} matches" if len(mot20_names) == 1 else f"Sequences {quoted_names} match"
    warnings.warn(
        f"{subject} MOT20 pattern, but MOT17 class configuration is selected. "
        "To treat non_mot_vehicle (class 6) as a distractor, pass class_config='mot20' in Python or "
        "'--class_config mot20' to 'trackers eval' or 'trackers tune'.",
        UserWarning,
        # 1 = this helper, 2 = the public evaluator, 3 = the user's call site.
        stacklevel=3,
    )


def _is_seqmap_file(path: Path, seqmap_stat: os.stat_result | None) -> bool:
    """Check whether a candidate names the explicit sequence map.

    Args:
        path: Candidate path, which may be a link to the sequence map.
        seqmap_stat: File identity of the explicit sequence map, if provided.

    Returns:
        Whether the path refers to the sequence map.
    """
    if seqmap_stat is not None:
        with suppress(OSError):
            return os.path.samestat(path.stat(), seqmap_stat)
    return False


def _detect_format(
    gt_dir: Path, sequences: list[str] | None = None, *, seqmap_stat: os.stat_result | None = None
) -> Literal["flat", "mot"]:
    """Auto-detect directory format.

    Args:
        gt_dir: Ground truth directory (direct parent of sequences).
        sequences: Sequence names selected by an explicit map, when provided.
        seqmap_stat: File identity of the sequence map to exclude from detection.

    Returns:
        The usual directory layout, unless only the other layout contains
        every selected sequence.
    """
    # Check for flat format (*.txt files directly in gt_dir). Hidden files are skipped as
    # `_discover_sequences` skips them, so a stray `.notes.txt` cannot select the flat layout.
    flat_files = (path for path in gt_dir.glob("*.txt") if not path.name.startswith("."))
    data_format: Literal["flat", "mot"] = "flat"
    # Hidden MOT directories still count because a seqmap can select them.
    if not any(not _is_seqmap_file(path, seqmap_stat) for path in flat_files) and any(
        not _is_seqmap_file(path, seqmap_stat) for path in gt_dir.glob("*/gt/gt.txt")
    ):
        data_format = "mot"

    if not sequences:
        return data_format

    preferred_files = (_get_ground_truth_path(gt_dir, name, data_format) for name in sequences)
    with suppress(OSError):
        if all(path.is_file() and not _is_seqmap_file(path, seqmap_stat) for path in preferred_files):
            return data_format

    alternate: Literal["flat", "mot"] = "mot" if data_format == "flat" else "flat"
    alternate_files = (_get_ground_truth_path(gt_dir, name, alternate) for name in sequences)
    with suppress(OSError):
        if all(path.is_file() and not _is_seqmap_file(path, seqmap_stat) for path in alternate_files):
            return alternate
    return data_format


def _reject_mixed_layouts(gt_dir: Path) -> None:
    """Stop before scoring only the flat sequences of a directory that also holds nested ones.

    Args:
        gt_dir: Ground truth directory (direct parent of sequences).

    Raises:
        ValueError: If a nested sequence has no flat file of the same name, so it would be skipped.
    """
    flat_sequences = _discover_sequences(gt_dir, "flat")
    skipped_sequences = sorted(set(_discover_sequences(gt_dir, "mot")) - set(flat_sequences))
    if flat_sequences and skipped_sequences:
        raise ValueError(
            f"Ground truth directory {gt_dir} mixes two layouts: '{flat_sequences[0]}.txt' (flat) and "
            f"'{skipped_sequences[0]}/gt/gt.txt' (MOT). Keep one layout, or pass a seqmap that lists sequences of one "
            f"layout. If '{flat_sequences[0]}.txt' is itself the sequence map, pass it as seqmap."
        )


def _discover_sequences(
    gt_dir: Path,
    data_format: Literal["flat", "mot"],
) -> list[str]:
    """Discover sequence names from directory structure.

    Args:
        gt_dir: Ground truth directory (direct parent of sequences).
        data_format: Directory format.

    Returns:
        List of sequence names. Hidden entries (names starting with `.`, e.g. a
            `.MOT17-02-backup` copy) are skipped in both layouts.
    """
    if data_format == "flat":
        return sorted(p.stem for p in gt_dir.glob("*.txt") if not p.name.startswith("."))
    else:
        # MOT format: gt_dir/{seq}/gt/gt.txt — the sequence name is the grandparent directory,
        # so the hidden-entry check has to look at that name rather than at `p.name`, which is
        # always "gt.txt".
        return sorted(
            p.parent.parent.name for p in gt_dir.glob("*/gt/gt.txt") if not p.parent.parent.name.startswith(".")
        )


def _get_ground_truth_path(gt_dir: Path, seq_name: str, data_format: Literal["flat", "mot"]) -> Path:
    """Get the ground-truth file path for a sequence.

    Args:
        gt_dir: Ground truth directory (direct parent of sequences).
        seq_name: Sequence name.
        data_format: Directory format.

    Returns:
        Ground-truth file path for the given layout.
    """
    if data_format == "flat":
        return gt_dir / f"{seq_name}.txt"
    return gt_dir / seq_name / "gt" / "gt.txt"


def _read_seqmap_text(seqmap_path: Path) -> str:
    """Decode a seqmap using its UTF-8 BOM or the runtime's text encoding."""
    data = seqmap_path.read_bytes()
    if data.startswith(BOM_UTF8):
        return data.decode(_MOT_READ_ENCODING)
    # Unmarked bytes can be valid in both encodings, so preserve the runtime's original interpretation first.
    try:
        return data.decode(locale.getpreferredencoding(False))
    except UnicodeDecodeError:
        return data.decode("utf-8")


def _parents_stay_inside(name: str) -> bool:
    """Return whether every `..` in `name` stays below the data folder, and the name still ends below it.

    Both path rules are checked, because a backslash is a separator only on Windows.
    """
    for flavour in (PurePosixPath, PureWindowsPath):
        depth = 0
        for part in flavour(name).parts:
            depth += -1 if part == ".." else 1
            if depth < 0:
                return False
        if not depth:
            return False
    return True


def _reject_escaping_sequence_names(names: list[str], seqmap_path: str | Path, *, deprecate: bool = False) -> None:
    """Reject sequence map names that can lead out of the data folders.

    The names become parts of the paths that are read and, by the tuner, also written.

    Windows rules apply on every platform, so a map is accepted or rejected the same way everywhere. A `..` that
    stays inside the folders, as in `x/../S1`, is deprecated: it is accepted unchanged, with a `FutureWarning`.

    Args:
        names: Sequence names read from the map.
        seqmap_path: Sequence map file, named in the error.
        deprecate: Accept a name that leads out of the folders, with a `FutureWarning`. Only for callers that just
            read the files, never for the tuner.

    Raises:
        ValueError: If a name is absolute, has a drive or a part of only dots and spaces, or names no file, as `.` does.
            A `..` part counts only when it leads out of the folders.
    """
    for name in names:
        # Windows rules split at both slashes. A drive is checked in every part, because joining one resets the path.
        # Windows also ignores spaces and dots at the end of a part, so `.. ` can lead to the parent folder like `..`.
        path = PureWindowsPath(name)
        inner = ".." in path.parts and _parents_stay_inside(name)
        parts = [part for part in path.parts if not (inner and part == "..")]
        if not parts or path.root or any(not part.rstrip(" .") or PureWindowsPath(part).drive for part in parts):
            if deprecate and parts and parts[-1].rstrip(" ."):
                warnings.warn(
                    f"Sequence map {seqmap_path} lists {name!r}, which leads out of the data folders. This is "
                    "deprecated since 2.7.3 and raises ValueError from 2.10.0.",
                    FutureWarning,
                    stacklevel=4,
                )
                continue
            raise ValueError(
                f"Sequence map {seqmap_path} lists {name!r}, which can lead out of the data folders. Use sequence "
                "names relative to them, without a leading slash, drive letters or '..'."
            )
        if inner:
            warnings.warn(
                f"Sequence map {seqmap_path} lists {name!r}. '..' in a sequence name is deprecated since 2.7.3 and "
                "raises ValueError from 2.10.0.",
                FutureWarning,
                stacklevel=4,
            )


def _parse_seqmap(seqmap_path: str | Path) -> list[str]:
    """Parse a sequence map file to get list of sequence names."""
    seqmap_path = Path(seqmap_path)
    if not seqmap_path.exists():
        raise FileNotFoundError(f"Sequence map file not found: {seqmap_path}")

    sequences = []
    with StringIO(_read_seqmap_text(seqmap_path), newline=None) as lines:
        for line in lines:
            line = line.strip()
            # Skip empty lines, comments, and header
            if not line or line.startswith("#") or line.lower() == "name":
                continue
            sequences.append(line)

    _reject_escaping_sequence_names(sequences, seqmap_path, deprecate=True)
    return sequences


def _aggregate_metrics(
    sequence_results: dict[str, SequenceResult],
    metrics: list[str],
) -> SequenceResult:
    """Aggregate metrics across sequences."""
    clear_agg: CLEARMetrics | None = None
    hota_agg: HOTAMetrics | None = None
    identity_agg: IdentityMetrics | None = None

    if "CLEAR" in metrics:
        clear_seq_metrics = [seq.CLEAR.to_dict() for seq in sequence_results.values() if seq.CLEAR is not None]
        if clear_seq_metrics:
            clear_agg = CLEARMetrics.from_dict(aggregate_clear_metrics(clear_seq_metrics))

    if "HOTA" in metrics:
        hota_seq_metrics = [
            seq.HOTA.to_dict(include_arrays=True, arrays_as_list=False)
            for seq in sequence_results.values()
            if seq.HOTA is not None
        ]
        if hota_seq_metrics:
            hota_agg = HOTAMetrics.from_dict(aggregate_hota_metrics(hota_seq_metrics))

    if "Identity" in metrics:
        identity_seq_metrics = [seq.Identity.to_dict() for seq in sequence_results.values() if seq.Identity is not None]
        if identity_seq_metrics:
            identity_agg = IdentityMetrics.from_dict(aggregate_identity_metrics(identity_seq_metrics))

    return SequenceResult(
        sequence="COMBINED",
        CLEAR=clear_agg,
        HOTA=hota_agg,
        Identity=identity_agg,
    )
