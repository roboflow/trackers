# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import csv
import re
import traceback
from pathlib import Path

import numpy as np
import pytest
import supervision as sv

from trackers.eval.mot_classes import MOTClassConfig
from trackers.io.mot import (
    _class_mask,
    _MOTFrameData,
    _MOTOutput,
    _prepare_mot_sequence,
    _resolve_num_frames,
    load_mot_file,
)


def _frame(
    ids: list[int],
    boxes: list[list[float]],
    confidences: list[float],
    classes: list[int],
) -> _MOTFrameData:
    """Build a single-frame `_MOTFrameData` with xywh boxes."""
    return _MOTFrameData(
        ids=np.array(ids, dtype=np.intp),
        boxes=np.array(boxes, dtype=np.float64),
        confidences=np.array(confidences, dtype=np.float64),
        classes=np.array(classes, dtype=np.intp),
    )


# one class-6 (non_mot_vehicle) GT box and one pedestrian tracker detection on the same region
_CLASS_6_GROUND_TRUTH = {1: _frame([1], [[0, 0, 10, 10]], [1.0], [6])}
_OVERLAPPING_TRACKER = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}


class TestMotDistractorPreprocessing:
    """GT preprocessing must follow TrackEval's class-based distractor handling.

    TrackEval (`mot_challenge_2d_box.py`) scores only the pedestrian class (1) and drops tracker detections that best-
    match a distractor-class region `{2, 7, 8, 12}`. These cases never appear in the single-class SportsMOT / DanceTrack
    integration fixtures, so they are covered here directly.
    """

    def test_distractor_class_excluded_and_matching_tracker_removed(self) -> None:
        """A distractor-class GT (conf==1) must not be scored as GT, and a tracker detection overlapping it must be
        removed rather than counted FP.

        A separate ignored pedestrian (conf==0) must also be dropped from GT.
        """
        ground_truth = {
            1: _frame(
                ids=[1, 2, 3],
                boxes=[[0, 0, 10, 10], [100, 100, 10, 10], [200, 200, 10, 10]],
                confidences=[1.0, 1.0, 0.0],
                classes=[1, 8, 1],  # pedestrian, distractor, ignored pedestrian
            )
        }
        tracker = {
            1: _frame(
                ids=[10, 20, 30],
                boxes=[[0, 0, 10, 10], [100, 100, 10, 10], [300, 300, 10, 10]],
                confidences=[1.0, 1.0, 1.0],
                classes=[1, 1, 1],
            )
        }

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        # Only the genuine pedestrian (id 1) is scored as ground truth; the
        # distractor (id 2) and the conf==0 pedestrian (id 3) are excluded.
        assert sequence.num_gt_dets == 1
        assert sequence.num_gt_ids == 1
        assert set(sequence.gt_id_mapping) == {1}

        # Tracker det 20 overlaps the distractor and is dropped from the scored
        # detections; the true positive (10) and the genuine false positive (30)
        # remain. (num_tracker_ids is unaffected: it is built before suppression,
        # and a never-matched id is metric-neutral.)
        assert sequence.num_tracker_dets == 2
        assert len(sequence.tracker_ids[0]) == 2

        # Verify the *correct* detection was suppressed: id20 matched the distractor
        # region and was removed; id10 (TP) and id30 (genuine FP) must survive.
        suppressed_mapped = sequence.tracker_id_mapping[20]
        surviving = set(sequence.tracker_ids[0].tolist())
        assert suppressed_mapped not in surviving
        assert sequence.tracker_id_mapping[10] in surviving
        assert sequence.tracker_id_mapping[30] in surviving

    @pytest.mark.parametrize(
        ("class_config", "distractor_class"),
        [
            pytest.param("mot17", 2, id="mot17-person_on_vehicle"),
            pytest.param("mot17", 7, id="mot17-static_person"),
            pytest.param("mot17", 8, id="mot17-distractor"),
            pytest.param("mot17", 12, id="mot17-reflection"),
            pytest.param("mot20", 2, id="mot20-person_on_vehicle"),
            pytest.param("mot20", 6, id="mot20-non_mot_vehicle"),
            pytest.param("mot20", 7, id="mot20-static_person"),
            pytest.param("mot20", 8, id="mot20-distractor"),
            pytest.param("mot20", 12, id="mot20-reflection"),
        ],
    )
    def test_all_distractor_classes_excluded(self, class_config: str, distractor_class: int) -> None:
        """Every distractor class of a preset is excluded from GT and suppresses an overlapping tracker detection.

        MOT20 adds class 6 to the MOT17 distractor set, so each preset is exercised over its own full class list; a
        preset that silently dropped or gained a class fails here instead of passing on the default alone.
        """
        ground_truth = {1: _frame([1], [[0, 0, 10, 10]], [1.0], [distractor_class])}
        tracker = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker, class_config=class_config)  # type: ignore[arg-type]

        assert sequence.num_gt_dets == 0
        assert sequence.num_tracker_dets == 0

    def test_mot20_distractor_status_follows_class_not_confidence(self) -> None:
        """A class-6 GT row marked ignored (conf=0) still suppresses an overlapping tracker detection under MOT20.

        The distractor mask is class-based, so the confidence flag decides only whether a row is scored, never whether
        it is a distractor.
        """
        ground_truth = {1: _frame([1], [[0, 0, 10, 10]], [0.0], [6])}
        tracker = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker, class_config="mot20")

        assert sequence.num_gt_dets == 0
        assert sequence.num_tracker_dets == 0

    @pytest.mark.parametrize(
        ("class_config", "expected_tracker_dets"),
        [
            pytest.param("mot17", 1, id="mot17-keeps-tracker-detection"),
            pytest.param("mot20", 0, id="mot20-suppresses-tracker-detection"),
        ],
    )
    def test_class_6_is_a_distractor_only_under_mot20(self, class_config: str, expected_tracker_dets: int) -> None:
        """A tracker detection over a class-6 GT row is kept under MOT17 and suppressed under MOT20."""
        sequence = _prepare_mot_sequence(_CLASS_6_GROUND_TRUTH, _OVERLAPPING_TRACKER, class_config=class_config)  # type: ignore[arg-type]

        assert sequence.num_gt_dets == 0
        assert sequence.num_tracker_dets == expected_tracker_dets

    def test_custom_class_config_overrides_presets(self) -> None:
        """A caller-supplied configuration controls class-6 handling directly."""
        class_config = MOTClassConfig(distractor_classes=(), scored_classes=(6,))

        sequence = _prepare_mot_sequence(_CLASS_6_GROUND_TRUTH, _OVERLAPPING_TRACKER, class_config=class_config)

        assert sequence.num_gt_dets == 1
        assert sequence.num_tracker_dets == 1

    def test_custom_scored_class_builds_id_mapping_from_that_class(self) -> None:
        """Scoring class 6 instead of pedestrians maps only the class-6 GT track to a 0-indexed ID."""
        ground_truth = {1: _frame([1, 2], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [6, 1])}
        tracker = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}
        class_config = MOTClassConfig(scored_classes=(6,))

        sequence = _prepare_mot_sequence(ground_truth, tracker, class_config=class_config)

        assert sequence.gt_id_mapping == {1: 0}
        assert sequence.num_gt_ids == 1
        assert [ids.tolist() for ids in sequence.gt_ids] == [[0]]

    def test_default_config_leaves_class_6_track_out_of_id_mapping(self) -> None:
        """Under the default config a class-6 GT track gets no ID and the remaining IDs stay contiguous."""
        ground_truth = {
            1: _frame([1, 2, 3], [[0, 0, 10, 10], [50, 50, 10, 10], [100, 100, 10, 10]], [1.0, 1.0, 1.0], [1, 6, 1])
        }
        tracker = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.gt_id_mapping == {1: 0, 3: 1}
        assert sequence.num_gt_ids == 2
        assert [ids.tolist() for ids in sequence.gt_ids] == [[0, 1]]

    def test_multiple_scored_classes_count_every_matching_row(self) -> None:
        """Scoring classes 1 and 6 together counts both rows and maps both GT tracks."""
        ground_truth = {1: _frame([1, 2], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 6])}
        tracker = {1: _frame([10, 20], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 1])}
        class_config = MOTClassConfig(scored_classes=(1, 6))

        sequence = _prepare_mot_sequence(ground_truth, tracker, class_config=class_config)

        assert sequence.num_gt_dets == 2
        assert sequence.num_gt_ids == 2
        assert sequence.gt_id_mapping == {1: 0, 2: 1}

    @pytest.mark.parametrize(
        "class_config",
        [
            pytest.param("mot17", id="mot17"),
            pytest.param("mot20", id="mot20"),
            pytest.param(MOTClassConfig(scored_classes=(6,)), id="custom-scored-class-6"),
        ],
    )
    def test_tracker_id_mapping_does_not_depend_on_class_config(self, class_config: str | MOTClassConfig) -> None:
        """Tracker IDs are mapped before distractor suppression, so the class config never changes the mapping."""
        ground_truth = {1: _frame([1, 2], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 6])}
        tracker = {1: _frame([10, 20], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker, class_config=class_config)  # type: ignore[arg-type]

        assert sequence.tracker_id_mapping == {10: 0, 20: 1}
        assert sequence.num_tracker_ids == 2

    def test_ignored_non_distractor_gt_does_not_suppress_tracker(self) -> None:
        """GT (conf=0, non-distractor class) is neither scored GT nor a distractor.

        A tracker detection overlapping it must be kept, not suppressed.  Before this PR the old `~valid_mask` would
        have included such rows in the distractor mask; the new class-based mask must NOT.
        """
        ground_truth = {
            1: _frame([1], [[0, 0, 10, 10]], [0.0], [5])  # conf=0, class=5 (vehicle)
        }
        tracker = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_gt_dets == 0  # conf=0 → not scored GT
        assert sequence.num_tracker_dets == 1  # class 5 is not a distractor → kept

    def test_all_distractor_frame_yields_zero_gt(self) -> None:
        """Frame where every GT row is a distractor class yields zero scored GT."""
        ground_truth = {1: _frame([1, 2], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [8, 2])}
        tracker = {1: _frame([10, 20], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_gt_dets == 0
        assert sequence.num_tracker_dets == 0  # both dets matched to distractors

    def test_empty_gt_frame_no_error(self) -> None:
        """Missing GT frame must produce no error and zero GT dets for that frame."""
        ground_truth: dict[int, _MOTFrameData] = {}
        tracker = {1: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker, num_frames=1)

        assert sequence.num_gt_dets == 0
        assert sequence.num_tracker_dets == 1
        assert sequence.num_frames == 1

    def test_multi_frame_sequence_accumulates_correctly(self) -> None:
        """Multi-frame sequences must accumulate GT/tracker dets across all frames."""
        ground_truth = {
            1: _frame([1], [[0, 0, 10, 10]], [1.0], [1]),
            # frame 2: one scored pedestrian + one ignored pedestrian (conf=0)
            2: _frame([1, 2], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 0.0], [1, 1]),
        }
        tracker = {
            1: _frame([10], [[0, 0, 10, 10]], [1.0], [1]),
            2: _frame([10, 20], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 1]),
        }

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_frames == 2
        assert sequence.num_gt_dets == 2  # 1 from frame 1, 1 from frame 2 (conf=0 excluded)
        assert sequence.num_tracker_dets == 3  # 1 + 2
        assert len(sequence.gt_ids) == 2
        assert len(sequence.tracker_ids) == 2

    def test_single_class_sequence_unaffected(self) -> None:
        """SportsMOT / DanceTrack-style data (all pedestrian, conf==1) must be passed through unchanged, so existing
        parity is preserved."""
        ground_truth = {
            1: _frame([1, 2], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 1]),
        }
        tracker = {
            1: _frame([10, 20], [[0, 0, 10, 10], [50, 50, 10, 10]], [1.0, 1.0], [1, 1]),
        }

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_gt_dets == 2
        assert sequence.num_tracker_dets == 2
        assert sequence.num_gt_ids == 2
        assert sequence.num_tracker_ids == 2


class TestUnnamedGroundTruthClasses:
    """A ground-truth class below 1 that the class config does not name must not silently empty the sequence."""

    _BOX = (0.0, 0.0, 10.0, 10.0)

    @pytest.mark.parametrize(
        ("classes", "named_in_message"),
        [
            pytest.param([-1, -1], r"\[-1\]", id="unused-column"),
            pytest.param([0, 0], r"\[0\]", id="zero-based"),
            pytest.param([1, -1], r"\[-1\]", id="mixed-with-scored"),
            pytest.param([0, -1], r"\[-1, 0\]", id="several-sorted"),
        ],
    )
    def test_unnamed_class_raises_and_names_it(self, classes: list[int], named_in_message: str) -> None:
        """The error lists the offending classes and the option that fixes them."""
        ground_truth = {1: _frame([1, 2], [list(self._BOX), [50, 50, 10, 10]], [1.0, 1.0], classes)}
        tracker = {1: _frame([10], [list(self._BOX)], [1.0], [-1])}

        with pytest.raises(ValueError, match=rf"{named_in_message}.*class_config"):
            _prepare_mot_sequence(ground_truth, tracker)

    @pytest.mark.parametrize(
        ("class_config", "python_args", "cli_args"),
        [
            pytest.param("mot17", "scored_classes=(1, -1))", '{"scored_classes": [1, -1]}', id="default-distractors"),
            pytest.param(
                "mot20",
                "scored_classes=(1, -1), distractor_classes=(2, 6, 7, 8, 12))",
                '{"scored_classes": [1, -1], "distractor_classes": [2, 6, 7, 8, 12]}',
                id="preset-distractors-kept",
            ),
        ],
    )
    def test_suggestion_keeps_the_rest_of_the_config(self, class_config: str, python_args: str, cli_args: str) -> None:
        """Following the message must not stop scoring class 1 rows or lose the preset's distractors."""
        ground_truth = {1: _frame([1, 2], [list(self._BOX), [50, 50, 10, 10]], [1.0, 1.0], [1, -1])}
        tracker = {1: _frame([10], [list(self._BOX)], [1.0], [-1])}

        with pytest.raises(ValueError) as error:
            _prepare_mot_sequence(ground_truth, tracker, class_config=class_config)  # type: ignore[arg-type]

        assert python_args in str(error.value)
        assert f"--class_config '{cli_args}'" in str(error.value)

    def test_classes_named_by_the_config_are_accepted(self) -> None:
        """Naming the class as scored is the way to evaluate a file with no class labels."""
        ground_truth = {1: _frame([1], [list(self._BOX)], [1.0], [-1])}
        tracker = {1: _frame([10], [list(self._BOX)], [1.0], [-1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker, class_config=MOTClassConfig(scored_classes=(-1,)))

        assert sequence.num_gt_dets == 1

    def test_ignored_rows_do_not_raise(self) -> None:
        """A row marked ignored (conf=0) is dropped whatever its class, so its class does not matter."""
        ground_truth = {1: _frame([1, 2], [list(self._BOX), [50, 50, 10, 10]], [1.0, 0.0], [1, -1])}
        tracker = {1: _frame([10], [list(self._BOX)], [1.0], [-1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_gt_dets == 1

    def test_positive_unnamed_class_is_still_only_left_unscored(self) -> None:
        """MOT Challenge classes above 1 that are neither scored nor distractors keep their existing treatment."""
        ground_truth = {1: _frame([1, 2], [list(self._BOX), [50, 50, 10, 10]], [1.0, 1.0], [1, 3])}
        tracker = {1: _frame([10], [list(self._BOX)], [1.0], [-1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_gt_dets == 1

    def test_tracker_classes_are_not_checked(self) -> None:
        """Tracker output carries -1 in the class column by design and must keep scoring."""
        ground_truth = {1: _frame([1], [list(self._BOX)], [1.0], [1])}
        tracker = {1: _frame([10], [list(self._BOX)], [1.0], [-1])}

        assert _prepare_mot_sequence(ground_truth, tracker).num_tracker_dets == 1


class TestInferredFrameCount:
    """A frame count taken from the data is limited, since tracking visits every frame up to it.

    Evaluation visits only the frames that have rows, but it reports the count and shares the limit. A regression must
    fail these tests, not run through billions of frames: tests that loop over frames use a small limit, and tests on
    the real limit only resolve the count.
    """

    def test_corrupt_frame_number_raises(self) -> None:
        """A frame number no video reaches is reported instead of being used as the frame count."""
        ground_truth = {1: _frame([1], [[0, 0, 10, 10]], [1.0], [1])}
        tracker = {900_000_000_000: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        with pytest.raises(ValueError, match="Invalid frame number in tracker data: 900000000000"):
            _resolve_num_frames(ground_truth, tracker, None)

    def test_days_of_high_frame_rate_video_are_accepted(self) -> None:
        """Two days at 240 FPS stay within the limit."""
        last_frame = 2 * 24 * 3600 * 240
        ground_truth = {last_frame: _frame([1], [[0, 0, 10, 10]], [1.0], [1])}

        assert _resolve_num_frames(ground_truth, {}, None) == last_frame

    @pytest.mark.parametrize(
        ("frames", "expected"),
        [
            pytest.param((-1,), 0, id="only-negative"),
            pytest.param((0,), 0, id="only-zero"),
            pytest.param((-1, 3), 3, id="negative-and-positive"),
        ],
    )
    def test_frames_before_the_first_give_no_negative_count(self, frames: tuple[int, ...], expected: int) -> None:
        """Frames are counted from 1, so rows with a lower frame number do not lower the count below 0."""
        ground_truth = {frame: _frame([1], [[0, 0, 10, 10]], [1.0], [1]) for frame in frames}

        assert _resolve_num_frames(ground_truth, {}, None) == expected

    def test_last_frame_at_the_limit_is_scored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The limit itself is allowed, and the frames without rows are counted but take no list entries."""
        monkeypatch.setattr("trackers.io.mot._MAX_INFERRED_FRAMES", 5)
        ground_truth = {frame: _frame([1], [[0, 0, 10, 10]], [1.0], [1]) for frame in (1, 5)}
        tracker = {5: _frame([10], [[0, 0, 10, 10]], [1.0], [1])}

        sequence = _prepare_mot_sequence(ground_truth, tracker)

        assert sequence.num_frames == 5
        assert [ids.tolist() for ids in sequence.gt_ids] == [[0], [0]]
        assert [ids.tolist() for ids in sequence.tracker_ids] == [[], [0]]
        assert [scores.shape for scores in sequence.similarity_scores] == [(1, 0), (1, 1)]
        assert {ids.dtype for ids in (*sequence.gt_ids, *sequence.tracker_ids)} == {np.dtype(np.intp)}

    def test_explicit_count_is_not_limited(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A count given by the caller is used as is, also when the data holds later frames."""
        monkeypatch.setattr("trackers.io.mot._MAX_INFERRED_FRAMES", 5)
        ground_truth = {frame: _frame([1], [[0, 0, 10, 10]], [1.0], [1]) for frame in (1, 7, 20)}

        sequence = _prepare_mot_sequence(ground_truth, {}, num_frames=8)

        assert sequence.num_frames == 8
        assert sequence.num_gt_dets == 2  # frame 20 is past the given count


class TestClassMask:
    """The `_class_mask` fast path must be byte-identical to `np.isin`."""

    @pytest.mark.parametrize(
        ("num_rows", "wanted"),
        [
            pytest.param(200, (1,), id="scored-single"),
            pytest.param(200, (2, 7, 8, 12), id="distractor-mot17"),
            pytest.param(200, (), id="empty-wanted"),
            pytest.param(0, (2, 7, 8, 12), id="empty-frame"),
            pytest.param(0, (), id="empty-frame-empty-wanted"),
        ],
    )
    def test_matches_np_isin(self, num_rows: int, wanted: tuple[int, ...]) -> None:
        """Mask equals `np.isin` in dtype, shape and bytes, including empty class tuples and empty frames."""
        classes = np.random.default_rng(0).integers(1, 13, size=num_rows).astype(np.intp)

        mask = _class_mask(classes, wanted)

        expected = np.isin(classes, wanted)
        assert mask.dtype == expected.dtype
        assert mask.shape == expected.shape
        assert mask.tobytes() == expected.tobytes()


class TestLoadMotFile:
    """`load_mot_file` parses MOT text regardless of how the file was saved."""

    @pytest.mark.parametrize(
        "encoding",
        [
            pytest.param("utf-8", id="plain"),
            pytest.param("utf-8-sig", id="utf8-bom"),
        ],
    )
    def test_byte_order_mark_does_not_change_parsed_rows(self, tmp_path: Path, encoding: str) -> None:
        """A UTF-8 byte order mark, as written by Excel and some Windows editors, is not read as part of the frame."""
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text("1,7,10,20,30,40,1,1,1\n2,7,12,20,30,40,1,1,1\n", encoding=encoding)

        frames = load_mot_file(mot_file)

        assert sorted(frames) == [1, 2]
        np.testing.assert_array_equal(frames[1].ids, [7])
        np.testing.assert_allclose(frames[1].boxes, [[10.0, 20.0, 30.0, 40.0]])

    @pytest.mark.parametrize(
        ("row", "field"),
        [
            pytest.param("inf,7,10,20,30,40,1,1,1", "frame", id="infinite-frame"),
            pytest.param("nan,7,10,20,30,40,1,1,1", "frame", id="nan-frame"),
            pytest.param("1,nan,10,20,30,40,1,1,1", "id", id="nan-id"),
            pytest.param("1,inf,10,20,30,40,1,1,1", "id", id="infinite-id"),
            pytest.param("1,1e30,10,20,30,40,1,1,1", "id", id="out-of-range-id"),
            pytest.param("1,7,10,20,30,40,1,nan,1", "class", id="nan-class"),
            pytest.param("1,7,10,20,30,40,1,-inf,1", "class", id="infinite-class"),
            pytest.param("1,7,nan,20,30,40,1,-1,-1,-1", "bb_left", id="nan-left"),
            pytest.param("1,7,10,inf,30,40,1,-1,-1,-1", "bb_top", id="infinite-top"),
            pytest.param("1,7,10,20,-inf,40", "bb_width", id="negative-infinite-width-without-later-columns"),
            pytest.param("1,7,10,20,30,nan,1,1,1", "bb_height", id="nan-height"),
        ],
    )
    def test_non_finite_value_raises(self, tmp_path: Path, row: str, field: str) -> None:
        """A non-finite frame, id, box value or class, or an out-of-range id, raises instead of being scored."""
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text(f"1,3,10,20,30,40,1,1,1\n{row}\n", encoding="utf-8")

        with pytest.raises(ValueError, match=rf"Invalid {field}.* in {re.escape(str(mot_file))}"):
            load_mot_file(mot_file)

    @pytest.mark.parametrize("field", ["id", "class"])
    def test_smallest_integer_is_kept(self, tmp_path: Path, field: str) -> None:
        """The smallest integer `np.intp` can hold is valid, although its absolute value does not fit."""
        smallest = np.iinfo(np.intp).min
        row = f"1,{smallest},10,20,30,40,1,1,1" if field == "id" else f"1,7,10,20,30,40,1,{smallest},1"
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text(f"{row}\n", encoding="utf-8")

        frame = load_mot_file(mot_file)[1]

        np.testing.assert_array_equal(frame.ids if field == "id" else frame.classes, [smallest])

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(int(np.iinfo(np.intp).max) + 1, id="above-largest"),
            # 2048 below: the next float64 under the smallest 64-bit integer.
            pytest.param(int(np.iinfo(np.intp).min) - 2048, id="below-smallest"),
        ],
    )
    def test_integer_just_out_of_range_raises(self, tmp_path: Path, value: int) -> None:
        """The first values past either end of the `np.intp` range raise."""
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text(f"1,{value},10,20,30,40,1,1,1\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid id"):
            load_mot_file(mot_file)

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            pytest.param(
                ["1,nan,10,20,30,40,1,1,1", "2,7,x,20,30,40,1,1,1"],
                "Invalid id in .*frame 1: nan",
                id="bad-id-before-bad-text",
            ),
            pytest.param(
                ["1,7,x,20,30,40,1,1,1", "2,nan,10,20,30,40,1,1,1"],
                "Cannot convert data to float in .*frame 1$",
                id="bad-text-before-bad-id",
            ),
            pytest.param(
                ["1,3,10,20,30,40,1,nan,1", "2,nan,10,20,30,40,1,1,1"],
                "Invalid class in .*frame 1: nan",
                id="bad-class-before-bad-id",
            ),
            pytest.param(
                ["1,3,10,20,30,40,1,inf,1", "1,nan,10,20,30,40,1,1,1"],
                "Invalid class in .*frame 1: inf",
                id="file-order-within-a-frame",
            ),
            pytest.param(
                ["2,3,10,20,30,40,1,1,1", "1,nan,10,20,30,40,1,1,1", "2,inf,10,20,30,40,1,1,1"],
                "Invalid id in .*frame 1: nan",
                id="file-order-across-interleaved-frames",
            ),
            pytest.param(
                ["1,nan,10,20,30,40,1,1,1", "1,3,10,20,30,40,1,1,1", "2,4,10,20,30,40,1,1,1"],
                "Invalid id in .*frame 1: nan",
                id="only-the-first-row-of-the-first-frame",
            ),
            pytest.param(
                ["1,3,10,20,30,40", "2,4,10,20,30,40,1,inf,1"],
                "Invalid class in .*frame 2: inf",
                id="class-only-in-a-later-frame",
            ),
            pytest.param(
                ["1,nan,10,20,30,40,1,1,1", "nan,3,10,20,30,40,1,1,1"],
                "Invalid id in .*frame 1: nan",
                id="bad-id-before-bad-frame",
            ),
            pytest.param(
                ["1,7,x,20,30,40,1,1,1", "x,3,10,20,30,40,1,1,1"],
                "Cannot convert data to float in .*frame 1$",
                id="bad-text-before-bad-frame",
            ),
            pytest.param(
                ["1,3,10,20,30,40,1,inf,1", "2,3,10,20"],
                "Invalid class in .*frame 1: inf",
                id="bad-class-before-short-row",
            ),
            pytest.param(
                ["1,nan,10,20,30,40,1,1,1", "1,2,x,20,30,40,1,1,1"],
                "Invalid id in .*frame 1: nan",
                id="bad-id-before-bad-text-in-one-frame",
            ),
            pytest.param(
                ["1,nan,10,20,30,40,1,1,1", "1,2," + "1" * 131073 + ",20,30,40,1,1,1"],
                "Invalid id in .*frame 1: nan",
                id="bad-id-before-oversized-field",
            ),
            pytest.param(
                ["1,3,10,20,30,40,1,1,1", "1,2," + "1" * 131073 + ",20,30,40,1,1,1"],
                "Invalid MOT format in .*field larger than field limit",
                id="oversized-field",
            ),
            pytest.param(
                ["2,3,10,20,30,40,1,1,1", "1,3,10,20,30,nan,1,1,1", "2,inf,10,20,30,40,1,1,1"],
                "Invalid bb_height in .*frame 1: nan",
                id="bad-box-before-bad-id-in-an-earlier-frame",
            ),
            pytest.param(
                ["1,3,10,-inf,nan,40,1,nan,1"],
                "Invalid bb_top in .*frame 1: -inf",
                id="column-order-within-a-row",
            ),
        ],
    )
    def test_first_invalid_frame_is_reported(self, tmp_path: Path, rows: list[str], message: str) -> None:
        """The first invalid row in file order is the one reported, whichever kind of problem it has."""
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

        with pytest.raises(ValueError, match=message):
            load_mot_file(mot_file)

    @pytest.mark.parametrize(
        ("row", "box", "confidence"),
        [
            pytest.param("1,7,10,20,30,40,-1,-1,-1,-1", [10, 20, 30, 40], -1, id="placeholders"),
            pytest.param("1,7,-1e30,20,1e30,0,1,1,1", [-1e30, 20, 1e30, 0], 1, id="huge-finite-box"),
            pytest.param("1,7,10,20,30,40,nan,1,1", [10, 20, 30, 40], np.nan, id="nan-confidence"),
            pytest.param("1,7,10,20,30,40,1,1,nan", [10, 20, 30, 40], 1, id="ignored-nan-visibility"),
        ],
    )
    def test_unchecked_values_are_accepted(self, tmp_path: Path, row: str, box: list[float], confidence: float) -> None:
        """Large finite boxes, a placeholder or non-finite confidence and an unused visibility column are no error.

        The box and the confidence load unchanged. The visibility column is not loaded at all.
        """
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text(f"{row}\n", encoding="utf-8")

        frame = load_mot_file(mot_file)[1]

        np.testing.assert_array_equal(frame.boxes, [box])
        np.testing.assert_array_equal(frame.confidences, [confidence])

    def test_later_conversion_error_is_not_shown(self, tmp_path: Path) -> None:
        """The traceback for an invalid id does not include a conversion error in a later frame."""
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text("1,nan,10,20,30,40,1,1,1\n2,7,x,20,30,40,1,1,1\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid id") as exc_info:
            load_mot_file(mot_file)

        assert "could not convert" not in "".join(traceback.format_exception(exc_info.value))

    def test_every_value_is_kept_for_interleaved_frames_of_different_widths(self, tmp_path: Path) -> None:
        """Every row and field survives when frames are interleaved, out of order and differ in column count."""
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text(
            "2,21,1,2,3,4,0.5,6,0.1\n1,11,5,6,7,8\n3,31,9,10,11,12,0.25\n2,22,13,14,15,16,0.75,7,0.2\n1,12,17,18,19,20\n",
            encoding="utf-8",
        )

        frames = load_mot_file(mot_file)

        assert list(frames) == [2, 1, 3]
        expected = {
            2: ([21, 22], [[1, 2, 3, 4], [13, 14, 15, 16]], [0.5, 0.75], [6, 7]),
            1: ([11, 12], [[5, 6, 7, 8], [17, 18, 19, 20]], [1, 1], [1, 1]),
            3: ([31], [[9, 10, 11, 12]], [0.25], [1]),
        }
        for frame, (ids, boxes, confidences, classes) in expected.items():
            np.testing.assert_array_equal(frames[frame].ids, ids)
            np.testing.assert_array_equal(frames[frame].boxes, boxes)
            np.testing.assert_array_equal(frames[frame].confidences, confidences)
            np.testing.assert_array_equal(frames[frame].classes, classes)

    def test_fractional_values_are_truncated_like_trackeval(self, tmp_path: Path) -> None:
        """Fractional frames, ids and classes are truncated as TrackEval reads them; the -1 detection id is kept."""
        mot_file = tmp_path / "det.txt"
        mot_file.write_text("1.000000,-1,10,20,30,40,0.9,1.0,1\n2.9,5.7,12,20,30,40,1,2.5,1\n", encoding="utf-8")

        frames = load_mot_file(mot_file)

        assert sorted(frames) == [1, 2]
        np.testing.assert_array_equal(frames[1].ids, [-1])
        np.testing.assert_array_equal(frames[2].ids, [5])
        np.testing.assert_array_equal(frames[2].classes, [2])

    @pytest.mark.parametrize("delimiter", [",", ";", "\t", " "])
    @pytest.mark.parametrize("leading_line", ["\n", "   \n", "\t\n"])
    def test_leading_blank_lines_do_not_break_delimiter_detection(
        self, tmp_path: Path, delimiter: str, leading_line: str
    ) -> None:
        """Blank or whitespace-only leading lines must not affect delimiter detection."""
        mot_file = tmp_path / "gt.txt"
        row = delimiter.join(["1", "7", "10", "20", "30", "40", "1", "1", "1"])
        mot_file.write_text(f"{leading_line}{row}\n", encoding="utf-8")

        frames = load_mot_file(mot_file)

        assert sorted(frames) == [1]
        np.testing.assert_array_equal(frames[1].ids, [7])

    def test_loading_file_does_not_mutate_csv_excel_dialect(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Loading an MOT file must not change the standard-library CSV dialect."""
        monkeypatch.setattr(csv.excel, "skipinitialspace", False, raising=False)
        mot_file = tmp_path / "gt.txt"
        mot_file.write_text("1,7,10,20,30,40,1,1,1\n", encoding="utf-8")

        load_mot_file(mot_file)

        assert csv.excel.skipinitialspace is False


@pytest.mark.parametrize(
    "tracker_id",
    [pytest.param(None, id="missing"), pytest.param(np.array([-2]), id="negative")],
)
def test_mot_output_without_a_track_id_is_empty(tmp_path: Path, tracker_id: np.ndarray | None) -> None:
    """A box without an assigned track ID must not create a prediction row."""
    detections = sv.Detections(xyxy=np.array([[0, 1, 2, 3]]), tracker_id=tracker_id)
    results = tmp_path / "results.txt"

    with _MOTOutput(results) as mot:
        mot.write(1, detections)

    assert results.read_bytes() == b""
