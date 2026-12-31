# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from trackers.eval.identity import (
    aggregate_identity_metrics,
    compute_identity_metrics,
)


class TestComputeIdentityMetrics:
    """Per-sequence Identity metric computation (IDTP, IDFN, IDFP, IDF1)."""

    @pytest.mark.parametrize(
        (
            "gt_ids",
            "tracker_ids",
            "similarity_scores",
            "expected",
        ),
        [
            # Empty GT and tracker
            (
                [np.array([])],
                [np.array([])],
                [np.zeros((0, 0))],
                {"IDTP": 0, "IDFN": 0, "IDFP": 0, "IDF1": 0.0},
            ),
            # No tracker detections - all FN
            (
                [np.array([0, 1]), np.array([0, 1])],
                [np.array([]), np.array([])],
                [np.zeros((2, 0)), np.zeros((2, 0))],
                {"IDTP": 0, "IDFN": 4, "IDFP": 0, "IDF1": 0.0, "IDR": 0.0},
            ),
            # No GT detections - all FP
            (
                [np.array([]), np.array([])],
                [np.array([10, 20]), np.array([10, 20])],
                [np.zeros((0, 2)), np.zeros((0, 2))],
                {"IDTP": 0, "IDFN": 0, "IDFP": 4, "IDF1": 0.0, "IDP": 0.0},
            ),
            # Perfect tracking - all detections matched with correct IDs
            (
                [np.array([0, 1]), np.array([0, 1])],
                [np.array([10, 20]), np.array([10, 20])],
                [
                    np.array([[0.8, 0.0], [0.0, 0.8]]),
                    np.array([[0.8, 0.0], [0.0, 0.8]]),
                ],
                {
                    "IDTP": 4,
                    "IDFN": 0,
                    "IDFP": 0,
                    "IDF1": 1.0,
                    "IDR": 1.0,
                    "IDP": 1.0,
                },
            ),
            # ID switch - GT 0 matched tracker 10 in frame 1, tracker 20 in frame 2
            (
                [np.array([0, 1]), np.array([0, 1])],
                [np.array([10, 20]), np.array([10, 20])],
                [
                    np.array([[0.8, 0.1], [0.1, 0.8]]),  # Normal matching
                    np.array([[0.1, 0.8], [0.8, 0.1]]),  # Swapped!
                ],
                # With ID switch, each GT can only match one tracker globally
                # So 2 IDTP per ID = 4 total, but need to split FN/FP
                {"IDTP_min": 2, "IDF1_min": 0.3},
            ),
            # Low IoU below threshold - no matches
            (
                [np.array([0])],
                [np.array([10])],
                [np.array([[0.3]])],  # Below default 0.5 threshold
                {"IDTP": 0, "IDFN": 1, "IDFP": 1, "IDF1": 0.0},
            ),
            # Multiple objects partial match
            (
                [np.array([0, 1, 2])],
                [np.array([10, 20])],  # Only 2 trackers for 3 GTs
                [np.array([[0.8, 0.0], [0.0, 0.8], [0.0, 0.0]])],
                {"IDTP": 2, "IDFN": 1, "IDFP": 0},
            ),
            # Extra tracker detections
            (
                [np.array([0])],
                [np.array([10, 20, 30])],  # 3 trackers for 1 GT
                [np.array([[0.8, 0.0, 0.0]])],
                {"IDTP": 1, "IDFN": 0, "IDFP": 2},
            ),
        ],
    )
    def test_scenarios(
        self,
        gt_ids: list[np.ndarray],
        tracker_ids: list[np.ndarray],
        similarity_scores: list[np.ndarray],
        expected: dict[str, Any],
    ) -> None:
        """Test Identity metrics computation for various scenarios."""
        result = compute_identity_metrics(gt_ids, tracker_ids, similarity_scores)

        for key, value in expected.items():
            if key.endswith("_min"):
                actual_key = key[:-4]
                assert result[actual_key] >= value, f"{actual_key} should be >= {value}, got {result[actual_key]}"
            elif key.endswith("_max"):
                actual_key = key[:-4]
                assert result[actual_key] <= value, f"{actual_key} should be <= {value}, got {result[actual_key]}"
            else:
                if isinstance(value, float):
                    assert result[key] == pytest.approx(value, abs=1e-6), (
                        f"{key} mismatch: expected {value}, got {result[key]}"
                    )
                else:
                    assert result[key] == value, f"{key} mismatch: expected {value}, got {result[key]}"

    @pytest.mark.parametrize(
        ("threshold", "expected_idtp"),
        [
            (0.5, 0),  # default threshold — no match
            (0.3, 1),  # lower threshold — should match
        ],
        ids=["threshold_0.5_no_match", "threshold_0.3_matches"],
    )
    def test_threshold_gate(
        self,
        threshold: float,
        expected_idtp: int,
    ) -> None:
        """IoU threshold controls whether a 0.4-similarity pair matches."""
        gt_ids = [np.array([0])]
        tracker_ids = [np.array([10])]
        similarity_scores = [np.array([[0.4]])]
        result = compute_identity_metrics(gt_ids, tracker_ids, similarity_scores, threshold=threshold)
        assert result["IDTP"] == expected_idtp

    def test_multi_frame_consistency(self) -> None:
        """Consistent tracking across frames yields perfect IDTP/IDFN/IDFP."""
        gt_ids = [np.array([0]), np.array([0]), np.array([0])]
        tracker_ids = [np.array([10]), np.array([10]), np.array([10])]
        similarity_scores = [
            np.array([[0.9]]),
            np.array([[0.85]]),
            np.array([[0.8]]),
        ]

        result = compute_identity_metrics(gt_ids, tracker_ids, similarity_scores)

        assert result["IDTP"] == 3
        assert result["IDFN"] == 0
        assert result["IDFP"] == 0
        assert result["IDF1"] == pytest.approx(1.0)

    def test_metrics_invariant_to_id_relabeling(self) -> None:
        """Identity metrics depend on associations, not integer ID values."""
        gt_ids = [
            np.array([0, 1, 2]),
            np.array([2, 0]),
            np.array([1, 2]),
        ]
        tracker_ids = [
            np.array([10, 11, 12]),
            np.array([12, 10]),
            np.array([11, 12]),
        ]
        similarity_scores = [
            np.array([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1], [0.0, 0.1, 0.7]]),
            np.array([[0.85, 0.0], [0.0, 0.75]]),
            np.array([[0.8, 0.1], [0.1, 0.7]]),
        ]
        baseline = compute_identity_metrics(gt_ids, tracker_ids, similarity_scores)

        gt_remap = {0: 1007, 1: 1003, 2: 1009}
        tracker_remap = {10: 5002, 11: 5008, 12: 5001}
        relabeled_gt = [np.array([gt_remap[id_] for id_ in frame], dtype=np.int32) for frame in gt_ids]
        relabeled_tracker = [np.array([tracker_remap[id_] for id_ in frame], dtype=np.int64) for frame in tracker_ids]

        assert compute_identity_metrics(relabeled_gt, relabeled_tracker, similarity_scores) == baseline

    def test_tracker_contiguous_fast_path_matches_relabeled_fallback(self) -> None:
        """Tracker-side zero-based-contiguous fast path matches the searchsorted fallback.

        Baseline tracker IDs are `[0, 1, 2]` (zero-based contiguous, so tracker_contiguous is True and IDs are used as
        raw indices). Relabeling those same IDs to non-contiguous values forces the searchsorted fallback. Identity
        metrics depend only on association structure, so both must agree — this is the differential oracle the fast path
        previously had zero coverage against.
        """
        gt_ids = [np.array([0, 1, 2]), np.array([0, 1])]
        tracker_ids_contiguous = [np.array([0, 1, 2]), np.array([0, 1])]
        similarity_scores = [
            np.array([[0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.7]]),
            np.array([[0.85, 0.0], [0.0, 0.75]]),
        ]

        baseline = compute_identity_metrics(gt_ids, tracker_ids_contiguous, similarity_scores)

        tracker_remap = {0: 5002, 1: 5008, 2: 5001}
        relabeled_tracker = [np.array([tracker_remap[i] for i in frame]) for frame in tracker_ids_contiguous]
        relabeled = compute_identity_metrics(gt_ids, relabeled_tracker, similarity_scores)

        assert relabeled == baseline

    def test_float_dtype_ids_fall_back_and_match_int_ids(self) -> None:
        """Float-dtype IDs take the searchsorted fallback and still match the int-ID result.

        `is_zero_based_contiguous` guards on `dtype.kind in "iu"`, so numerically zero-based- contiguous IDs stored as
        float64 must never be used as a fancy index — they should route to searchsorted and produce identical metrics to
        the equivalent int-dtype input.
        """
        gt_ids_int = [np.array([0, 1]), np.array([0, 1])]
        tracker_ids_int = [np.array([0, 1]), np.array([1, 0])]
        gt_ids_float = [ids.astype(np.float64) for ids in gt_ids_int]
        tracker_ids_float = [ids.astype(np.float64) for ids in tracker_ids_int]
        similarity_scores = [
            np.array([[0.9, 0.1], [0.1, 0.8]]),
            np.array([[0.1, 0.8], [0.8, 0.1]]),
        ]

        int_result = compute_identity_metrics(gt_ids_int, tracker_ids_int, similarity_scores)
        float_result = compute_identity_metrics(gt_ids_float, tracker_ids_float, similarity_scores)

        assert float_result == int_result

    def test_contiguity_gap_at_end_falls_back_correctly(self) -> None:
        """A gap at the top of the ID range fails only the last-element contiguity clause.

        `unique_ids = [0, 1, 3]` starts at 0 (passes clause 1) but ends at 3 != len - 1 = 2 (fails
        clause 2) — the MC/DC case the two-clause predicate must still route to the searchsorted
        fallback. Relabeling one GT id to introduce this gap must not change any metric, since
        Identity depends only on association structure.
        """
        gt_ids = [np.array([0, 1, 2]), np.array([0, 1, 2])]
        tracker_ids = [np.array([10, 20, 30]), np.array([10, 20, 30])]
        similarity_scores = [
            np.array([[0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, 0.7]]),
            np.array([[0.85, 0.0, 0.0], [0.0, 0.75, 0.0], [0.0, 0.0, 0.65]]),
        ]
        baseline = compute_identity_metrics(gt_ids, tracker_ids, similarity_scores)

        gt_ids_with_gap = [np.where(ids == 2, 3, ids) for ids in gt_ids]  # unique becomes [0, 1, 3]
        gapped = compute_identity_metrics(gt_ids_with_gap, tracker_ids, similarity_scores)

        assert gapped == baseline

    @pytest.mark.parametrize(
        ("side_order", "expected_idfn", "expected_idfp"),
        [
            pytest.param((0, 1), 3, 4, id="more-trackers"),
            pytest.param((1, 0), 4, 3, id="more-ground-truth-ids"),
        ],
    )
    def test_assignment_is_globally_optimal_with_unequal_id_counts(
        self, side_order: tuple[int, int], expected_idfn: int, expected_idfp: int
    ) -> None:
        """The best total wins over the best single pair, and the leftover ID counts as unmatched.

        ID pairs co-occur in `[[3, 2, 0], [2, 0, 0]]` frames. Taking the strongest pair first yields 3 matches, while
        the optimal assignment yields 2 + 2 = 4.
        """
        pairs = [(0, 0)] * 3 + [(0, 1)] * 2 + [(1, 0)] * 2
        few_ids = [np.array([few]) for few, _ in pairs] + [np.array([], dtype=int)]
        many_ids = [np.array([many]) for _, many in pairs] + [np.array([2])]
        id_streams = (few_ids, many_ids)
        gt_ids, tracker_ids = id_streams[side_order[0]], id_streams[side_order[1]]
        similarity_scores = [np.array([[0.9]])] * len(pairs)
        similarity_scores.append(np.zeros((len(gt_ids[-1]), len(tracker_ids[-1]))))

        result = compute_identity_metrics(gt_ids, tracker_ids, similarity_scores)

        assert result["IDTP"] == 4
        assert result["IDFN"] == expected_idfn
        assert result["IDFP"] == expected_idfp
        assert result["IDF1"] == pytest.approx(8 / 15)


class TestAggregateIdentityMetrics:
    """Multi-sequence aggregation of Identity metrics."""

    def test_empty(self) -> None:
        """Empty sequence list returns all-zero Identity metrics."""
        result = aggregate_identity_metrics([])

        assert result["IDTP"] == 0
        assert result["IDFN"] == 0
        assert result["IDFP"] == 0
        assert result["IDF1"] == 0.0

    def test_single_sequence(self) -> None:
        """Single-sequence aggregation preserves raw counts; recomputes IDF1."""
        seq_result = {
            "IDTP": 100,
            "IDFN": 10,
            "IDFP": 5,
            "IDF1": 0.93,
            "IDR": 0.91,
            "IDP": 0.95,
        }

        agg = aggregate_identity_metrics([seq_result])

        assert agg["IDTP"] == 100
        assert agg["IDFN"] == 10
        assert agg["IDFP"] == 5
        expected_idf1 = 100 / (100 + 0.5 * 5 + 0.5 * 10)
        assert agg["IDF1"] == pytest.approx(expected_idf1)

    def test_multiple_sequences(self) -> None:
        """Multi-sequence aggregation sums raw counts and recomputes IDF1."""
        seq1 = compute_identity_metrics(
            gt_ids=[np.array([0, 1])],
            tracker_ids=[np.array([10, 20])],
            similarity_scores=[np.array([[0.9, 0.0], [0.0, 0.9]])],
        )
        seq2 = compute_identity_metrics(
            gt_ids=[np.array([0])],
            tracker_ids=[np.array([10])],
            similarity_scores=[np.array([[0.9]])],
        )

        agg = aggregate_identity_metrics([seq1, seq2])

        expected_idtp = seq1["IDTP"] + seq2["IDTP"]
        expected_idfn = seq1["IDFN"] + seq2["IDFN"]
        expected_idfp = seq1["IDFP"] + seq2["IDFP"]

        assert agg["IDTP"] == expected_idtp
        assert agg["IDFN"] == expected_idfn
        assert agg["IDFP"] == expected_idfp

        expected_idf1 = expected_idtp / max(1.0, expected_idtp + 0.5 * expected_idfp + 0.5 * expected_idfn)
        assert agg["IDF1"] == pytest.approx(expected_idf1)
