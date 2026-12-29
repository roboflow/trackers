# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import contextlib
import csv
import functools
import math
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
import supervision as sv
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from trackers.eval.box import box_iou
from trackers.eval.constants import EPS
from trackers.eval.mot_classes import MOTClassConfig, MOTClassPreset, resolve_mot_class_config

_DISTRACTOR_IOU_THRESHOLD = 0.5

#: Encoding for reading MOT Challenge text files: UTF-8 that skips a leading byte order mark, as written by Excel and
#: some Windows editors, so the mark is never read as part of the first row or name.
_MOT_READ_ENCODING = "utf-8-sig"

#: MOT columns that are cast to an integer, by index.
_INTEGER_FIELDS = {1: "id", 7: "class"}

#: MOT box columns, by index.
_BOX_FIELDS = {2: "bb_left", 3: "bb_top", 4: "bb_width", 5: "bb_height"}

#: Largest frame count taken from the frame numbers in a file. Evaluation and tracking visit every frame from 1 to
#: the last one, so a corrupt frame number would exhaust memory or never finish. 50 million frames are 2.4 days of
#: video at 240 FPS or 9.6 days at 60 FPS, and evaluating that many frames without rows takes about 3 GB of memory.
_MAX_INFERRED_FRAMES = 50_000_000


@dataclass
class _MOTFrameData:
    """Detection data for a single frame from a MOT format file.

    Attributes:
        ids: Track IDs for each detection. Shape `(N,)` where N is number
            of detections in this frame.
        boxes: Bounding boxes in xywh format (x, y, width, height).
            Shape `(N, 4)`.
        confidences: Detection confidence scores. Shape `(N,)`. For GT files,
            this indicates whether the detection should be considered (0=ignore).
        classes: Class IDs for each detection. Shape `(N,)`. In MOT Challenge,
            1=pedestrian, 2-13=other classes (distractors, vehicles, etc.).
    """

    ids: NDArray[np.intp]
    boxes: NDArray[np.float64]
    confidences: NDArray[np.float64]
    classes: NDArray[np.intp]


def _class_mask(classes: NDArray[np.intp], wanted: tuple[int, ...]) -> NDArray[np.bool_]:
    """Boolean mask of rows whose class is in ``wanted``; equivalent to ``np.isin``.

    Class tuples are tiny (a handful of IDs), so OR-ing per-class equality
    masks avoids the fixed per-call overhead of ``np.isin``, which dominates
    on the small per-frame arrays this runs on.

    Args:
        classes: Class IDs per row. Shape `(N,)`.
        wanted: Class IDs to select. May be empty.

    Returns:
        Boolean array of shape `(N,)`, all `False` when ``wanted`` is empty.
    """
    if not wanted:
        return np.zeros(classes.shape, dtype=bool)
    mask: NDArray[np.bool_] = functools.reduce(operator.or_, (classes == class_id for class_id in wanted))
    return mask


def _valid_ground_truth_mask(frame_data: _MOTFrameData, class_config: MOTClassConfig) -> NDArray[np.bool_]:
    """Boolean mask of ground-truth rows that are scored as ground truth.

    Mirrors TrackEval's ``gt_to_keep_mask``: a row counts as ground truth only
    when it is marked for consideration (``conf != 0``) and belongs to one of
    ``class_config.scored_classes`` (the pedestrian class, 1, in the built-in
    presets). Distractor-class and ignored rows are excluded so they are never
    counted as false negatives.

    Args:
        frame_data: Detections for a single ground-truth frame.
        class_config: Class configuration naming the scored ground-truth classes.

    Returns:
        Boolean array of shape `(N,)`, `True` for scored ground-truth rows.
    """
    return (frame_data.confidences != 0) & _class_mask(frame_data.classes, class_config.scored_classes)


def _distractor_ground_truth_mask(frame_data: _MOTFrameData, class_config: MOTClassConfig) -> NDArray[np.bool_]:
    """Boolean mask of ground-truth rows belonging to a distractor class.

    Mirrors TrackEval's ``distractor_classes`` for the built-in presets.
    Tracker detections that best-match one of these regions are removed by
    `_remove_distractor_matches`, so they are neither penalized as false
    positives nor rewarded as true positives.

    Args:
        frame_data: Detections for a single ground-truth frame.
        class_config: Class configuration naming the distractor classes.

    Returns:
        Boolean array of shape `(N,)`, `True` for distractor-class rows.
    """
    return _class_mask(frame_data.classes, class_config.distractor_classes)


def _mot_frame_to_detections(frame_data: _MOTFrameData) -> sv.Detections:
    return sv.Detections(
        xyxy=sv.xywh_to_xyxy(frame_data.boxes),
        confidence=frame_data.confidences,
        class_id=frame_data.classes.astype(int),
    )


@dataclass
class _MOTSequenceData:
    """Prepared sequence data ready for metric evaluation.

    This dataclass contains all data needed by CLEAR, HOTA, and Identity
    metrics. IDs are remapped to 0-indexed contiguous values because metrics
    use IDs as array indices for efficient accumulation.

    Attributes:
        gt_ids: Ground truth track IDs per frame, 0-indexed. Each element is
            an array of shape `(num_gt_in_frame,)`. Used by all metrics to
            track which GT objects are present.
        tracker_ids: Tracker track IDs per frame, 0-indexed. Each element is
            an array of shape `(num_tracker_in_frame,)`. Used by all metrics
            to track which predictions are present.
        similarity_scores: IoU similarity matrices per frame. Each element is
            shape `(num_gt_in_frame, num_tracker_in_frame)`. Used for matching
            GT to predictions and computing MOTP/LocA.
        num_frames: Total number of frames in the sequence. Used by Count
            metrics and for validation.
        num_gt_ids: Count of unique GT track IDs. Used to allocate accumulator
            arrays in HOTA/Identity metrics.
        num_tracker_ids: Count of unique tracker track IDs. Used to allocate
            accumulator arrays in HOTA/Identity metrics.
        num_gt_dets: Total GT detections across all frames. Used for MOTA
            denominator and early-exit conditions.
        num_tracker_dets: Total tracker detections across all frames. Used
            for FP counting and early-exit conditions.
        gt_id_mapping: Mapping from original GT IDs to 0-indexed values.
            Useful for debugging and tracing results back to source files.
        tracker_id_mapping: Mapping from original tracker IDs to 0-indexed
            values. Useful for debugging and tracing results back to source.
    """

    gt_ids: list[NDArray[np.intp]]
    tracker_ids: list[NDArray[np.intp]]
    similarity_scores: list[NDArray[np.float64]]
    num_frames: int
    num_gt_ids: int
    num_tracker_ids: int
    num_gt_dets: int
    num_tracker_dets: int
    gt_id_mapping: dict[int, int]
    tracker_id_mapping: dict[int, int]


def _check_values(frames: Iterable[int], arrays: list[NDArray[np.float64]], path: Path) -> None:
    """Check that every MOT id and class can be cast to an integer and every box is finite, for the whole file at once.

    The confidence is not checked: evaluation reads it only as zero or not zero, and only for ground truth, so a
    results file with a non-finite confidence is still scored correctly.

    Args:
        frames: Frame numbers, in the order of `arrays`.
        arrays: Parsed rows of each frame.
        path: Path to the MOT file, for the error message.

    Raises:
        ValueError: If a box value is not finite, or an id or class is not finite or does not fit
            `np.intp`, where the cast would return an arbitrary integer. Names the first such frame.
    """
    # `-low` is max + 1: unlike max itself, it is exact as a float on 64-bit platforms.
    low = float(np.iinfo(np.intp).min)

    def castable(values: NDArray[np.float64]) -> NDArray[np.bool_]:
        truncated = np.trunc(values)
        return (truncated >= low) & (truncated < -low)

    # `1:8:6` selects the id column and, if present, the class column (1 and 7).
    if not arrays or (
        castable(np.concatenate([data[:, 1:8:6] for data in arrays], axis=None)).all()
        and np.isfinite(np.concatenate([data[:, 2:6] for data in arrays])).all()
    ):
        return

    for frame, data in zip(frames, arrays):
        for column, field in sorted({**_INTEGER_FIELDS, **_BOX_FIELDS}.items()):
            values = data[:, column : column + 1]  # empty if the file has no such column
            is_integer = column in _INTEGER_FIELDS
            bad_values = values[~(castable(values) if is_integer else np.isfinite(values))]
            if bad_values.size:
                expected = "a finite number within the integer range" if is_integer else "a finite number"
                raise ValueError(
                    f"Invalid {field} in {path}, frame {frame}: {bad_values[0]}, expected {expected}"
                ) from None  # hides the error that made the loader look for this row


def _group_rows_by_frame(rows: Iterable[list[str]], frame_data: dict[int, list[list[str]]], path: Path) -> None:
    """Add every row of a MOT file to `frame_data` under its frame number.

    Args:
        rows: Text fields of each line, in file order.
        frame_data: Mapping to fill. If a row is invalid, it holds the rows before that one.
        path: Path to the MOT file, for the error message.

    Raises:
        ValueError: If a row has fewer than 6 columns or its frame is not a finite number.
    """
    for row in rows:
        if not row or (len(row) == 1 and row[0].strip() == ""):
            continue

        while row and row[-1] == "":
            row = row[:-1]

        if len(row) < 6:
            raise ValueError(f"Invalid MOT format in {path}: expected at least 6 columns, got {len(row)} in row: {row}")

        try:
            frame_value = float(row[0])
        except ValueError as e:
            raise ValueError(f"Invalid frame number in {path}: {row[0]}") from e
        if not math.isfinite(frame_value):
            raise ValueError(f"Invalid frame number in {path}: {row[0]}, expected a finite number")
        # Truncated like TrackEval's `int(float(row[time_col]))`, so both read the same frames.
        frame = int(frame_value)

        if frame not in frame_data:
            frame_data[frame] = []
        frame_data[frame].append(row)


def _parse_frames(frame_data: dict[int, list[list[str]]], path: Path) -> list[NDArray[np.float64]]:
    """Convert the rows of each frame to numbers and check their ids, boxes and classes.

    Args:
        frame_data: Text rows of each frame. Each list is emptied once its rows are converted.
        path: Path to the MOT file, for the error message.

    Returns:
        One array per frame, in the order of `frame_data`.

    Raises:
        ValueError: If a value is not a number, a box value is not finite, or an id or class cannot
            be cast to an integer.
    """
    arrays: list[NDArray[np.float64]] = []
    for frame, rows in frame_data.items():
        try:
            arrays.append(np.array(rows, dtype=np.float64))
        except ValueError as e:
            raise ValueError(f"Cannot convert data to float in {path}, frame {frame}") from e
        rows.clear()  # the text is no longer needed

    _check_values(frame_data, arrays, path)
    return arrays


def _raise_first_invalid_row(rows: Iterable[list[str]], path: Path) -> None:
    """Parse one row at a time, so that the error of the first invalid row in file order is raised.

    Only a file that already failed to load comes here: the loader converts and checks rows frame by frame, which
    can meet a later row first.

    Args:
        rows: Text fields of each line, in file order.
        path: Path to the MOT file, for the error message.

    Raises:
        ValueError: The error of the first row that is invalid on its own. Returns if no row is.
    """
    # The CSV reader cannot go on after its own error, and the caller reports that one.
    with contextlib.suppress(csv.Error):
        for row in rows:
            frame_data: dict[int, list[list[str]]] = {}
            _group_rows_by_frame([row], frame_data, path)
            _parse_frames(frame_data, path)


def load_mot_file(path: str | Path) -> dict[int, _MOTFrameData]:
    """Load a MOT Challenge format file.

    Parse a text file in the standard MOT format where each line represents
    one detection with comma-separated values:
    `<frame>, <id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, ...`

    Values are parsed as 64-bit floats, so ids and classes beyond ±2**53 may be rounded.

    Args:
        path: Path to the MOT format text file.

    Returns:
        Dictionary mapping frame numbers (1-based, as in the file) to
        `_MOTFrameData` containing all detections for that frame.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty or has invalid format, if a frame, id, box value or class
            is not finite, or if an id or class does not fit the integer range.

    Examples:
        >>> from trackers import load_mot_file  # doctest: +SKIP
        >>>
        >>> gt_data = load_mot_file("data/gt/MOT17-02/gt/gt.txt")  # doctest: +SKIP
        >>>
        >>> len(gt_data)  # doctest: +SKIP
        600
        >>>
        >>> len(gt_data[1].ids)  # doctest: +SKIP
        12
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"MOT file not found: {path}")

    frame_data: dict[int, list[list[str]]] = {}

    with open(path, encoding=_MOT_READ_ENCODING) as f:
        # Check if file is empty
        f.seek(0, 2)
        if f.tell() == 0:
            raise ValueError(f"MOT file is empty: {path}")
        f.seek(0)

        # Auto-detect CSV dialect
        sample = f.readline()
        f.seek(0)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",; \t")
            dialect.skipinitialspace = True
        except csv.Error:
            dialect = csv.excel
            dialect.skipinitialspace = True

        try:
            _group_rows_by_frame(csv.reader(f, dialect), frame_data, path)
            if not frame_data:
                raise ValueError(f"No valid data found in MOT file: {path}")
            arrays = _parse_frames(frame_data, path)
        except (ValueError, csv.Error) as e:
            f.seek(0)
            _raise_first_invalid_row(csv.reader(f, dialect), path)
            if isinstance(e, csv.Error):
                raise ValueError(f"Invalid MOT format in {path}: {e}") from e
            raise

    result: dict[int, _MOTFrameData] = {}
    for frame, data in zip(frame_data, arrays):
        ids = data[:, 1].astype(np.intp)
        boxes = data[:, 2:6]
        confidences = data[:, 6] if data.shape[1] > 6 else np.ones(len(data))
        classes = data[:, 7].astype(np.intp) if data.shape[1] > 7 else np.ones(len(data), dtype=np.intp)

        result[frame] = _MOTFrameData(
            ids=ids,
            boxes=boxes,
            confidences=confidences,
            classes=classes,
        )

    return result


def _last_frame(frame_data: Mapping[int, _MOTFrameData], source: str | Path) -> int:
    """Return the last frame number, for callers that visit every frame up to it.

    Args:
        frame_data: Data from `load_mot_file`, not empty.
        source: File the data came from, or a description of it, for the error message.

    Returns:
        The highest frame number in `frame_data`.

    Raises:
        ValueError: If the frame number is above `_MAX_INFERRED_FRAMES`, which no real video reaches.
    """
    last_frame = max(frame_data)
    if last_frame > _MAX_INFERRED_FRAMES:
        raise ValueError(f"Invalid frame number in {source}: {last_frame}, expected at most {_MAX_INFERRED_FRAMES}")
    return last_frame


def _resolve_num_frames(
    ground_truth_data: dict[int, _MOTFrameData],
    tracker_data: dict[int, _MOTFrameData],
    num_frames: int | None,
    ground_truth_path: Path | None = None,
    tracker_path: Path | None = None,
) -> int:
    """Determine the total frame count from data if not explicitly provided.

    Args:
        ground_truth_data: Ground truth data from `load_mot_file`.
        tracker_data: Tracker predictions from `load_mot_file`.
        num_frames: Frame count given by the caller, returned as is.
        ground_truth_path: File `ground_truth_data` came from, named in the error when given.
        tracker_path: File `tracker_data` came from, named in the error when given.

    Returns:
        `num_frames` if given, otherwise the last frame number in the data, or 0 without data.

    Raises:
        ValueError: If the count is taken from the data and is above `_MAX_INFERRED_FRAMES`.
    """
    if num_frames is not None:
        return num_frames
    sources = (
        (ground_truth_data, ground_truth_path or "ground truth data"),
        (tracker_data, tracker_path or "tracker data"),
    )
    return max((_last_frame(data, source) for data, source in sources if data), default=0)


def _build_id_mappings(
    ground_truth_data: dict[int, _MOTFrameData],
    tracker_data: dict[int, _MOTFrameData],
    num_frames: int,
    class_config: MOTClassConfig,
) -> tuple[dict[int, int], dict[int, int]]:
    """Collect valid IDs across all frames and build original-to-0-indexed maps.

    Args:
        ground_truth_data: Ground truth data from `load_mot_file`, keyed by frame.
        tracker_data: Tracker predictions from `load_mot_file`, keyed by frame.
        num_frames: Total number of frames to scan, starting at frame 1.
        class_config: Class configuration naming the scored ground-truth classes.

    Returns:
        Tuple of (ground_truth_id_map, tracker_id_map) where each maps original
        track IDs to contiguous 0-indexed values.
    """
    # Reference: trackeval/datasets/mot_challenge_2d_box.py:402-421
    unique_ground_truth_ids: set[int] = set()
    unique_tracker_ids: set[int] = set()

    for frame in range(1, num_frames + 1):
        if frame in ground_truth_data:
            valid_mask = _valid_ground_truth_mask(ground_truth_data[frame], class_config)
            unique_ground_truth_ids.update(ground_truth_data[frame].ids[valid_mask].tolist())
        if frame in tracker_data:
            confirmed_mask = tracker_data[frame].ids >= 0
            unique_tracker_ids.update(tracker_data[frame].ids[confirmed_mask].tolist())

    sorted_ground_truth_ids = sorted(unique_ground_truth_ids)
    sorted_tracker_ids = sorted(unique_tracker_ids)

    ground_truth_id_map = {original_id: index for index, original_id in enumerate(sorted_ground_truth_ids)}
    tracker_id_map = {original_id: index for index, original_id in enumerate(sorted_tracker_ids)}
    return ground_truth_id_map, tracker_id_map


def _extract_ground_truth_frame(
    ground_truth_data: dict[int, _MOTFrameData],
    frame: int,
    class_config: MOTClassConfig,
) -> tuple[NDArray[np.float64], NDArray[np.intp], NDArray[np.float64], NDArray[np.bool_]]:
    """Extract and split ground truth data for a single frame.

    Args:
        ground_truth_data: Ground truth data from `load_mot_file`, keyed by frame.
        frame: Frame number to extract.
        class_config: Class configuration naming the scored and distractor classes.

    Returns:
        Tuple of (valid_boxes, valid_ids, all_boxes, distractor_mask).
        For missing frames, returns empty arrays with correct shapes.
    """
    # Reference: trackeval/datasets/mot_challenge_2d_box.py:390-400
    if frame in ground_truth_data:
        frame_data = ground_truth_data[frame]
        valid_mask = _valid_ground_truth_mask(frame_data, class_config)
        return (
            frame_data.boxes[valid_mask],
            frame_data.ids[valid_mask],
            frame_data.boxes,
            _distractor_ground_truth_mask(frame_data, class_config),
        )

    empty_boxes = np.empty((0, 4), dtype=np.float64)
    empty_ids = np.array([], dtype=np.intp)
    empty_mask = np.array([], dtype=bool)
    return empty_boxes, empty_ids, empty_boxes, empty_mask


def _extract_tracker_frame(
    tracker_data: dict[int, _MOTFrameData],
    frame: int,
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Extract tracker detections for a single frame, keeping only confirmed tracks.

    Returns:
        Tuple of (boxes, ids) with unconfirmed tracks (id < 0) removed.
    """
    # Reference: trackeval/datasets/mot_challenge_2d_box.py:385-386
    if frame in tracker_data:
        frame_data = tracker_data[frame]
        confirmed_mask = frame_data.ids >= 0
        return frame_data.boxes[confirmed_mask], frame_data.ids[confirmed_mask]

    return np.empty((0, 4), dtype=np.float64), np.array([], dtype=np.intp)


def _remove_distractor_matches(
    all_ground_truth_boxes: NDArray[np.float64],
    distractor_mask: NDArray[np.bool_],
    tracker_boxes: NDArray[np.float64],
    tracker_ids: NDArray[np.intp],
) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
    """Remove tracker detections matched to distractor ground truth regions.

    Uses the Hungarian algorithm to match tracker detections against ALL ground
    truth boxes (including distractors). Tracker detections that best-match a
    distractor-class region are removed so they are neither penalized as FP nor
    rewarded as TP.

    Returns:
        Filtered (boxes, ids) with distractor-matched detections removed.
    """
    # Reference: trackeval/datasets/mot_challenge_2d_box.py:360-386
    if not distractor_mask.any() or len(tracker_ids) == 0:
        return tracker_boxes, tracker_ids

    distractor_iou_matrix = box_iou(all_ground_truth_boxes, tracker_boxes, box_format="xywh")
    distractor_iou_matrix[distractor_iou_matrix < _DISTRACTOR_IOU_THRESHOLD - EPS] = 0

    matched_gt_indices, matched_tracker_indices = linear_sum_assignment(-distractor_iou_matrix)

    actually_matched = distractor_iou_matrix[matched_gt_indices, matched_tracker_indices] > 0 + EPS
    matched_gt_indices = matched_gt_indices[actually_matched]
    matched_tracker_indices = matched_tracker_indices[actually_matched]

    matched_to_distractor = distractor_mask[matched_gt_indices]
    keep_mask = np.ones(len(tracker_ids), dtype=bool)
    keep_mask[matched_tracker_indices[matched_to_distractor]] = False

    return tracker_boxes[keep_mask], tracker_ids[keep_mask]


def _remap_ids(
    ids: NDArray[np.intp],
    id_map: dict[int, int],
) -> NDArray[np.intp]:
    """Remap original track IDs to 0-indexed contiguous values."""
    # Reference: trackeval/datasets/mot_challenge_2d_box.py:407-421
    if len(ids) == 0:
        return np.array([], dtype=np.intp)
    return np.array([id_map[int(original_id)] for original_id in ids], dtype=np.intp)


def _check_ground_truth_classes(
    ground_truth_data: dict[int, _MOTFrameData], class_config: MOTClassConfig, ground_truth_path: Path | None = None
) -> None:
    """Reject ground truth whose rows would be dropped because their class is not a real class ID.

    MOT Challenge classes start at 1, so a lower value means the column holds something else, such as the ``-1``
    placeholder in MOT15-style files. Such rows match no scored class and would otherwise vanish, leaving a sequence
    scored as if it had no ground truth. Rows marked ignored (``conf == 0``) are excluded from scored ground truth
    regardless of class.

    Args:
        ground_truth_data: Ground truth data from `load_mot_file`.
        class_config: Class configuration; classes it names are accepted.
        ground_truth_path: File the data came from, named in the error when given.

    Raises:
        ValueError: If a considered row has a class below 1 that ``class_config`` does not name.
    """
    classes_below_one: set[int] = set()
    for frame_data in ground_truth_data.values():
        classes_below_one.update(frame_data.classes[(frame_data.classes < 1) & (frame_data.confidences != 0)].tolist())
    unnamed_classes = sorted(classes_below_one.difference(class_config.scored_classes, class_config.distractor_classes))
    if unnamed_classes:
        # The suggestion keeps what the config already scores and its distractors: replacing them would drop the
        # class 1 rows of a mixed file, or the class 6 distractors of the mot20 preset, with no sign of it.
        scored_classes = (*class_config.scored_classes, *unnamed_classes)
        python_args = f"scored_classes={scored_classes}"
        cli_args = f'"scored_classes": {list(scored_classes)}'
        if class_config.distractor_classes != MOTClassConfig().distractor_classes:
            python_args += f", distractor_classes={class_config.distractor_classes}"
            cli_args += f', "distractor_classes": {list(class_config.distractor_classes)}'
        source = "Ground truth" if ground_truth_path is None else f"Ground truth in {ground_truth_path}"
        raise ValueError(
            f"{source} has classes {unnamed_classes} in column 8, which the class configuration does not name, so "
            "those rows would not be scored. Fix the file, or score them alongside the current scored classes: "
            f"class_config=MOTClassConfig({python_args}) in Python, or "
            f"--class_config '{{{cli_args}}}' with `trackers eval`."
        )


def _prepare_mot_sequence(
    ground_truth_data: dict[int, _MOTFrameData],
    tracker_data: dict[int, _MOTFrameData],
    num_frames: int | None = None,
    class_config: MOTClassPreset | MOTClassConfig = "mot17",
    ground_truth_path: Path | None = None,
    tracker_path: Path | None = None,
) -> _MOTSequenceData:
    """Prepare GT and tracker data for metric evaluation.

    Compute IoU similarity matrices between GT and tracker detections for each
    frame, and remap track IDs to 0-indexed contiguous values as required by
    CLEAR, HOTA, and Identity metrics.

    Args:
        ground_truth_data: Ground truth data from `load_mot_file`.
        tracker_data: Tracker predictions from `load_mot_file`.
        num_frames: Total number of frames in the sequence. If `None`,
            auto-detected from the maximum frame number in the data.
        class_config: MOT class preset name (`"mot17"`, the default, or `"mot20"`)
            or an explicit `MOTClassConfig`. Selects which ground-truth classes
            are scored and which act as distractors.
        ground_truth_path: File `ground_truth_data` came from, named in errors when given.
        tracker_path: File `tracker_data` came from, named in errors when given.

    Returns:
        `_MOTSequenceData` containing prepared data ready for metric evaluation.

    Raises:
        ValueError: If a ground-truth row not marked ignored has a class below 1 that `class_config` does not name,
            or if `num_frames` is `None` and the last frame in the data is above `_MAX_INFERRED_FRAMES`.
    """
    resolved_class_config = resolve_mot_class_config(class_config)
    _check_ground_truth_classes(ground_truth_data, resolved_class_config, ground_truth_path)
    num_frames = _resolve_num_frames(ground_truth_data, tracker_data, num_frames, ground_truth_path, tracker_path)
    ground_truth_id_map, tracker_id_map = _build_id_mappings(
        ground_truth_data, tracker_data, num_frames, resolved_class_config
    )

    per_frame_ground_truth_ids: list[NDArray[np.intp]] = []
    per_frame_tracker_ids: list[NDArray[np.intp]] = []
    per_frame_similarity: list[NDArray[np.float64]] = []
    total_ground_truth_detections = 0
    total_tracker_detections = 0
    # Shared by all frames without rows, so that a long gap costs three list entries per frame.
    no_ids = np.array([], dtype=np.intp)
    no_similarity = np.empty((0, 0), dtype=np.float64)

    for frame in range(1, num_frames + 1):
        if frame not in ground_truth_data and frame not in tracker_data:
            per_frame_ground_truth_ids.append(no_ids)
            per_frame_tracker_ids.append(no_ids)
            per_frame_similarity.append(no_similarity)
            continue

        ground_truth_boxes, ground_truth_ids, all_boxes, distractor_mask = _extract_ground_truth_frame(
            ground_truth_data, frame, resolved_class_config
        )
        tracker_boxes, tracker_ids = _extract_tracker_frame(tracker_data, frame)
        tracker_boxes, tracker_ids = _remove_distractor_matches(all_boxes, distractor_mask, tracker_boxes, tracker_ids)

        remapped_ground_truth_ids = _remap_ids(ground_truth_ids, ground_truth_id_map)
        remapped_tracker_ids = _remap_ids(tracker_ids, tracker_id_map)
        similarity = box_iou(ground_truth_boxes, tracker_boxes, box_format="xywh")

        per_frame_ground_truth_ids.append(remapped_ground_truth_ids)
        per_frame_tracker_ids.append(remapped_tracker_ids)
        per_frame_similarity.append(similarity)
        total_ground_truth_detections += len(remapped_ground_truth_ids)
        total_tracker_detections += len(remapped_tracker_ids)

    return _MOTSequenceData(
        gt_ids=per_frame_ground_truth_ids,
        tracker_ids=per_frame_tracker_ids,
        similarity_scores=per_frame_similarity,
        num_frames=num_frames,
        num_gt_ids=len(ground_truth_id_map),
        num_tracker_ids=len(tracker_id_map),
        num_gt_dets=total_ground_truth_detections,
        num_tracker_dets=total_tracker_detections,
        gt_id_mapping=ground_truth_id_map,
        tracker_id_mapping=tracker_id_map,
    )


class _MOTOutput:
    """Context manager for MOT format file writing."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._file: TextIO | None = None

    def write(self, frame_idx: int, detections: sv.Detections) -> None:
        """Write detections for a frame in MOT format."""
        if self._file is None or len(detections) == 0:
            return

        for i in range(len(detections)):
            x1, y1, x2, y2 = detections.xyxy[i]
            w, h = x2 - x1, y2 - y1

            track_id = int(detections.tracker_id[i]) if detections.tracker_id is not None else -1
            conf = float(detections.confidence[i]) if detections.confidence is not None else -1.0

            self._file.write(f"{frame_idx},{track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.4f},-1,-1,-1\n")

    def __enter__(self) -> _MOTOutput:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self.path, "w")
        return self

    def __exit__(self, *_: object) -> None:
        if self._file is not None:
            self._file.close()
