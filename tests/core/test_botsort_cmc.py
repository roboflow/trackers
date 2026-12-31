# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Unit tests for CMC (Camera Motion Compensation) — all four methods."""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any, cast

import cv2
import numpy as np
import pytest
import supervision as sv

from trackers import BoTSORTTracker, McByteTracker
from trackers.core.botsort.tracklet import BoTSORTTracklet
from trackers.core.mcbyte.tracklet import McByteTracklet
from trackers.utils.cmc import CMC, CMCConfig
from trackers.utils.state_representations import (
    BaseStateEstimator,
    XCYCSRStateEstimator,
    XCYCWHStateEstimator,
    XYXYStateEstimator,
)

# All supported CMC methods.
ALL_METHODS = ["sparseOptFlow", "orb", "sift", "ecc"]


def _bgr_frame(h: int = 240, w: int = 320, seed: int = 0) -> np.ndarray:
    """Random-noise BGR frame with dense texture suitable for feature tracking."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


def _is_near_identity(affine_mtx: np.ndarray, atol: float = 1e-3) -> bool:
    return bool(np.allclose(affine_mtx, np.eye(2, 3, dtype=np.float32), atol=atol))


def _make_cmc(method: str, **kwargs: object) -> CMC:
    """Instantiate CMC, skipping the test if the method is unavailable in OpenCV."""
    try:
        return CMC(CMCConfig(method=method, **kwargs))  # type: ignore[arg-type]
    except (cv2.error, AttributeError) as exc:
        pytest.skip(f"CMC method {method!r} unavailable in this OpenCV build: {exc}")
    raise AssertionError("unreachable")


def _xyxy_tracklet(bbox: np.ndarray) -> BoTSORTTracklet:
    """Build a BoTSORTTracklet whose state is XYXYStateEstimator."""
    return BoTSORTTracklet(bbox, state_estimator_class=XYXYStateEstimator)


class TestCMCEstimateAcrossMethods:
    """CMC.estimate() contract — parametrised over every supported method.

    All tests instantiate CMC via `_make_cmc(method)` (skips when the method is unavailable in the local OpenCV build)
    and feed it `_bgr_frame(...)` noise frames; assertions cover the documented `estimate()` return contract: shape (2,
    3), dtype float32, identity on degenerate inputs, finite values on real inputs.
    """

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_output_is_2x3_float32(self, method: str) -> None:
        """Estimate() must always return a (2, 3) float32 matrix."""
        cmc = _make_cmc(method)
        frame1 = _bgr_frame(seed=0)
        frame2 = _bgr_frame(seed=1)

        for frame in (frame1, frame2):
            affine_mtx = cmc.estimate(frame)
            assert affine_mtx.shape == (2, 3), f"[{method}] Expected shape (2,3), got {affine_mtx.shape}"
            assert affine_mtx.dtype == np.float32, f"[{method}] Expected float32, got {affine_mtx.dtype}"

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_first_frame_returns_identity(self, method: str) -> None:
        """On the first frame there is no previous frame, so identity is returned."""
        cmc = _make_cmc(method)
        affine_mtx = cmc.estimate(_bgr_frame(seed=42))
        assert _is_near_identity(affine_mtx), f"[{method}] Expected identity on first frame:\n{affine_mtx}"

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_none_frame_returns_identity(self, method: str) -> None:
        """Passing None as frame_bgr must return identity without raising."""
        cmc = _make_cmc(method)
        affine_mtx = cmc.estimate(cast(np.ndarray, None))
        assert affine_mtx.shape == (2, 3)
        assert _is_near_identity(affine_mtx), f"[{method}] Expected identity for None frame:\n{affine_mtx}"

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_reset_returns_identity_on_next_call(self, method: str) -> None:
        """After reset(), the very next estimate() call returns identity."""
        cmc = _make_cmc(method)
        cmc.estimate(_bgr_frame(seed=0))  # initialise
        cmc.estimate(_bgr_frame(seed=1))  # second frame

        cmc.reset()
        assert not cmc._initialized, f"[{method}] CMC must be uninitialized after reset"

        affine_mtx = cmc.estimate(_bgr_frame(seed=2))
        assert _is_near_identity(affine_mtx), f"[{method}] Expected identity after reset:\n{affine_mtx}"

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_identical_frames_near_identity(self, method: str) -> None:
        """Two identical frames should produce near-zero translation."""
        cmc = _make_cmc(method)
        frame = _bgr_frame(seed=99)

        cmc.estimate(frame)  # first frame: stores state
        affine_mtx = cmc.estimate(frame)  # same frame again

        assert np.all(np.isfinite(affine_mtx)), f"[{method}] H must be finite for identical frames"
        assert abs(affine_mtx[0, 2]) < 3.0 and abs(affine_mtx[1, 2]) < 3.0, (
            f"[{method}] Expected near-zero translation for identical frames:\n{affine_mtx}"
        )

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_different_frames_returns_finite_h(self, method: str) -> None:
        """Two clearly different frames must return a finite (2,3) matrix."""
        cmc = _make_cmc(method, downscale=1)
        frame1 = _bgr_frame(seed=0)
        frame2 = _bgr_frame(seed=1234)  # completely different content

        cmc.estimate(frame1)
        affine_mtx = cmc.estimate(frame2)

        assert affine_mtx.shape == (2, 3), f"[{method}] Bad shape: {affine_mtx.shape}"
        assert np.all(np.isfinite(affine_mtx)), f"[{method}] H must contain only finite values"

    @pytest.mark.parametrize("method", ALL_METHODS)
    def test_downscale_produces_valid_output(self, method: str) -> None:
        """Downscale>1 must still return a finite (2,3) float32 transform."""
        cmc_ds1 = _make_cmc(method, downscale=1)
        cmc_ds2 = _make_cmc(method, downscale=2)

        frame1 = _bgr_frame(seed=0)
        frame2 = _bgr_frame(seed=1)

        cmc_ds1.estimate(frame1)
        affine_mtx_1 = cmc_ds1.estimate(frame2)

        cmc_ds2.estimate(frame1)
        affine_mtx_2 = cmc_ds2.estimate(frame2)

        assert affine_mtx_1.shape == (2, 3)
        assert affine_mtx_1.dtype == np.float32
        assert np.all(np.isfinite(affine_mtx_1))
        assert affine_mtx_2.shape == (2, 3)
        assert affine_mtx_2.dtype == np.float32
        assert np.all(np.isfinite(affine_mtx_2))


class TestCMCApplyBatch:
    """`CMC.apply_batch` against center-state tracklets.

    All tests build default `BoTSORTTracklet(bbox)` instances (center-state estimator) and verify the batch entry-point
    against the per-track `apply_cmc` contract (equivalence, multi-tracklet, no-op cases).
    """

    def test_matches_single(self) -> None:
        """Batch CMC must match per-track apply_cmc for a single track."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        affine_mtx = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32)

        single = BoTSORTTracklet(bbox)
        batched = BoTSORTTracklet(bbox)

        single.apply_cmc(affine_mtx)
        CMC.apply_batch(affine_mtx, [batched])

        np.testing.assert_allclose(
            single.state_estimator.kf.state,
            batched.state_estimator.kf.state,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            single.state_estimator.kf.state_covariance,
            batched.state_estimator.kf.state_covariance,
            atol=1e-6,
        )

    def test_multiple_tracklets(self) -> None:
        """Batch CMC applies the same transform to every tracklet."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        affine_mtx = np.array([[1.0, 0.0, 8.0], [0.0, 1.0, -2.0]], dtype=np.float32)

        singles = [BoTSORTTracklet(bbox) for _ in range(3)]
        batched = [BoTSORTTracklet(bbox) for _ in range(3)]

        for t in singles:
            t.apply_cmc(affine_mtx)
        CMC.apply_batch(affine_mtx, batched)

        for s, b in zip(singles, batched):
            np.testing.assert_allclose(s.state_estimator.kf.state, b.state_estimator.kf.state, atol=1e-6)

    def test_none_is_noop(self) -> None:
        """CMC.apply_batch with H=None must not change any tracklet state."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        tracklet = BoTSORTTracklet(bbox)
        state_before = tracklet.state_estimator.kf.state.copy()

        CMC.apply_batch(None, [tracklet])

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state, state_before)

    def test_empty_list_is_noop(self) -> None:
        """CMC.apply_batch with an empty list must not raise."""
        affine_mtx = np.eye(2, 3, dtype=np.float32)
        CMC.apply_batch(affine_mtx, [])  # must not raise

    def test_mixed_state_list_raises(self) -> None:
        """Heterogeneous state estimator types must raise TypeError immediately."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        affine_mtx = np.eye(2, 3, dtype=np.float32)

        xcycwh_track = BoTSORTTracklet(bbox)
        xyxy_track = _xyxy_tracklet(bbox)

        with pytest.raises(TypeError, match="homogeneous"):
            CMC.apply_batch(affine_mtx, [xcycwh_track, xyxy_track])


class TestCMCApplyToXYXY:
    """Direct unit tests on `CMC.warp_xyxy_corners(x1, y1, x2, y2, R, t=None)`.

    Each test passes raw 1-D NumPy arrays for the four corner channels and a 2x2 `R` (and optional 1-D `t`), then
    asserts on the four return arrays. No tracklet, no Kalman state — just the pure helper contract.
    """

    def test_identity_translation_only(self) -> None:
        """Identity R with non-zero t must shift all corners by t."""
        x1 = np.array([10.0])
        y1 = np.array([20.0])
        x2 = np.array([50.0])
        y2 = np.array([80.0])
        linear_mtx = np.eye(2)
        translation = np.array([5.0, -3.0])

        nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx, translation)

        np.testing.assert_allclose([nx1[0], ny1[0], nx2[0], ny2[0]], [15.0, 17.0, 55.0, 77.0])

    def test_translation_none_skips_offset(self) -> None:
        """When t=None, only the linear part R is applied (velocity contract)."""
        x1 = np.array([0.0])
        y1 = np.array([0.0])
        x2 = np.array([1.0])
        y2 = np.array([2.0])
        linear_mtx = np.eye(2)

        nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx, None)

        np.testing.assert_allclose([nx1[0], ny1[0], nx2[0], ny2[0]], [0.0, 0.0, 1.0, 2.0])

    def test_90deg_rotation_recovers_axis_aligned_box(self) -> None:
        """90° rotation of [0,0,2,4] gives axis-aligned enclosing [-4,0,0,2]."""
        x1 = np.array([0.0])
        y1 = np.array([0.0])
        x2 = np.array([2.0])
        y2 = np.array([4.0])
        linear_mtx = np.array([[0.0, -1.0], [1.0, 0.0]])  # +90° rotation

        nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx)

        # Original corners (0,0),(2,0),(2,4),(0,4) → rotated (0,0),(0,2),(-4,2),(-4,0)
        np.testing.assert_allclose([nx1[0], ny1[0], nx2[0], ny2[0]], [-4.0, 0.0, 0.0, 2.0])

    def test_reflection_y_axis_swaps_x_endpoints(self) -> None:
        """Reflection across y-axis: x→-x, output preserves min<max ordering."""
        x1 = np.array([10.0])
        y1 = np.array([20.0])
        x2 = np.array([50.0])
        y2 = np.array([80.0])
        linear_mtx = np.array([[-1.0, 0.0], [0.0, 1.0]])  # reflect across y-axis

        nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx)

        # Original x-range [10, 50] reflected → [-50, -10]; y unchanged
        assert nx1[0] < nx2[0], f"x ordering broken: {nx1[0]} >= {nx2[0]}"
        assert ny1[0] < ny2[0], f"y ordering broken: {ny1[0]} >= {ny2[0]}"
        np.testing.assert_allclose([nx1[0], ny1[0], nx2[0], ny2[0]], [-50.0, 20.0, -10.0, 80.0])

    def test_zero_size_box_yields_zero_size_output(self) -> None:
        """A degenerate (point) box stays a point under any affine transform."""
        x1 = np.array([5.0])
        y1 = np.array([5.0])
        x2 = np.array([5.0])
        y2 = np.array([5.0])
        linear_mtx = np.array([[0.0, -1.0], [1.0, 0.0]])
        translation = np.array([1.0, 2.0])

        nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx, translation)

        assert nx1[0] == nx2[0] and ny1[0] == ny2[0]

    def test_negative_coordinates_preserved(self) -> None:
        """Negative input coordinates must transform without sign-related artifacts."""
        x1 = np.array([-50.0])
        y1 = np.array([-30.0])
        x2 = np.array([-10.0])
        y2 = np.array([20.0])
        linear_mtx = np.eye(2)
        translation = np.array([100.0, 100.0])

        nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx, translation)

        np.testing.assert_allclose([nx1[0], ny1[0], nx2[0], ny2[0]], [50.0, 70.0, 90.0, 120.0])

    def test_batch_input_matches_per_element_loop(self) -> None:
        """Vectorised batch call must equal applying the helper per element."""
        x1 = np.array([0.0, 10.0, -5.0])
        y1 = np.array([0.0, 20.0, -2.0])
        x2 = np.array([2.0, 30.0, 5.0])
        y2 = np.array([4.0, 40.0, 7.0])
        linear_mtx = np.array([[0.0, -1.0], [1.0, 0.0]])
        translation = np.array([1.0, 2.0])

        bnx1, bny1, bnx2, bny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, linear_mtx, translation)
        expected = [
            CMC.warp_xyxy_corners(
                np.array([x1[i]]),
                np.array([y1[i]]),
                np.array([x2[i]]),
                np.array([y2[i]]),
                linear_mtx,
                translation,
            )
            for i in range(3)
        ]
        np.testing.assert_allclose(bnx1, [e[0][0] for e in expected])
        np.testing.assert_allclose(bny1, [e[1][0] for e in expected])
        np.testing.assert_allclose(bnx2, [e[2][0] for e in expected])
        np.testing.assert_allclose(bny2, [e[3][0] for e in expected])


class TestXYXYCovarianceUpdate:
    """Covariance (P) update contract for XYXY-state tracklets under CMC.

    All tests build an `_xyxy_tracklet([10, 20, 50, 80])`, snapshot `kf.state_covariance`, construct an H matrix from a
    chosen 2x2 R block, apply CMC (single via `tracklet.apply_cmc`, batch via `tracker.apply_cmc_batch`), then assert P
    either propagates as `A @ P @ A.T` relabelled with the corners the warp swaps (axis-aligned R) or is left untouched
    (cross-axis R). The axis-aligned cases install the dense `_dense_covariance(8)`, whose top/bottom terms differ: the
    default P is top/bottom symmetric, so it cannot tell a relabelled covariance from one left on the old indices.
    """

    @pytest.mark.parametrize(
        ("aligned_linear_mtx", "source"),
        [
            pytest.param(np.array([[1.0, 0.0], [0.0, 1.0]]), [0, 1, 2, 3, 4, 5, 6, 7], id="identity"),
            pytest.param(np.array([[1.0, 0.0], [0.0, -1.0]]), [0, 3, 2, 1, 4, 7, 6, 5], id="axis-flip"),
            pytest.param(np.array([[2.0, 0.0], [0.0, 0.5]]), [0, 1, 2, 3, 4, 5, 6, 7], id="axis-aligned-scale"),
        ],
    )
    def test_axis_aligned_updates_p(self, aligned_linear_mtx: np.ndarray, source: list[int]) -> None:
        """Axis-aligned R must propagate into P via A @ P @ A.T, relabelled with the corners the warp swaps.

        The y-flip turns the old bottom edge into the new top edge (``source`` lists the old state index each new slot
        reads), so the bottom-edge variances and cross terms must move to the top slots together with the state.
        """
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        affine_mtx = np.zeros((2, 3), dtype=np.float32)
        affine_mtx[:2, :2] = aligned_linear_mtx
        tracklet = _xyxy_tracklet(bbox)
        tracklet.state_estimator.kf.state_covariance = _dense_covariance(8)
        covariance_before = tracklet.state_estimator.kf.state_covariance.copy()

        tracklet.apply_cmc(affine_mtx)

        state_warp_mtx = np.eye(8, dtype=np.float64)
        state_warp_mtx[0:2, 0:2] = aligned_linear_mtx
        state_warp_mtx[2:4, 2:4] = aligned_linear_mtx
        state_warp_mtx[4:6, 4:6] = aligned_linear_mtx
        state_warp_mtx[6:8, 6:8] = aligned_linear_mtx
        expected_covariance = (state_warp_mtx @ covariance_before @ state_warp_mtx.T)[np.ix_(source, source)]
        np.testing.assert_allclose(tracklet.state_estimator.kf.state_covariance, expected_covariance, atol=1e-9)

    @pytest.mark.parametrize(
        "cross_linear_mtx",
        [
            np.array([[0.0, -1.0], [1.0, 0.0]]),  # 90° rotation
            np.array([[1.0, 0.5], [0.0, 1.0]]),  # x-shear
            np.array([[1.0, 0.0], [0.5, 1.0]]),  # y-shear
            np.array([[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]]),  # small rot
        ],
    )
    def test_cross_axis_freezes_p(self, cross_linear_mtx: np.ndarray) -> None:
        """Cross-axis R must leave P untouched (A=None branch)."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        affine_mtx = np.zeros((2, 3), dtype=np.float32)
        affine_mtx[:2, :2] = cross_linear_mtx
        tracklet = _xyxy_tracklet(bbox)
        covariance_before = tracklet.state_estimator.kf.state_covariance.copy()

        tracklet.apply_cmc(affine_mtx)

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state_covariance, covariance_before)

    @pytest.mark.parametrize(
        "cross_linear_mtx",
        [
            np.array([[0.0, -1.0], [1.0, 0.0]]),
            np.array([[1.0, 0.5], [0.0, 1.0]]),
        ],
    )
    def test_cross_axis_freezes_p_batch_path(self, cross_linear_mtx: np.ndarray) -> None:
        """Batch path must also freeze P when R has cross-axis terms."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        affine_mtx = np.zeros((2, 3), dtype=np.float32)
        affine_mtx[:2, :2] = cross_linear_mtx
        tracklet = _xyxy_tracklet(bbox)
        covariance_before = tracklet.state_estimator.kf.state_covariance.copy()

        CMC.apply_batch(affine_mtx, [tracklet])

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state_covariance, covariance_before)

    def test_axis_aligned_updates_p_batch_path(self) -> None:
        """Batch path must update P when R is axis-aligned, moving the flipped edges' terms with their corners.

        The y-flip swaps the top and bottom edges of the state, so the expected P is ``A @ P @ A.T`` with the
        ``y1``/``y2`` and ``vy1``/``vy2`` indices exchanged.
        """
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        linear_mtx = np.array([[1.0, 0.0], [0.0, -1.0]])
        affine_mtx = np.zeros((2, 3), dtype=np.float32)
        affine_mtx[:2, :2] = linear_mtx
        tracklet = _xyxy_tracklet(bbox)
        tracklet.state_estimator.kf.state_covariance = _dense_covariance(8)
        covariance_before = tracklet.state_estimator.kf.state_covariance.copy()

        CMC.apply_batch(affine_mtx, [tracklet])

        state_warp_mtx = np.eye(8, dtype=np.float64)
        state_warp_mtx[0:2, 0:2] = linear_mtx
        state_warp_mtx[2:4, 2:4] = linear_mtx
        state_warp_mtx[4:6, 4:6] = linear_mtx
        state_warp_mtx[6:8, 6:8] = linear_mtx
        y_swap = [0, 3, 2, 1, 4, 7, 6, 5]
        expected_covariance = (state_warp_mtx @ covariance_before @ state_warp_mtx.T)[np.ix_(y_swap, y_swap)]
        np.testing.assert_allclose(tracklet.state_estimator.kf.state_covariance, expected_covariance, atol=1e-9)


class TestXYXYAxisAlignedTolerance:
    """Boundary tests on the `atol=1e-6` axis-aligned classifier in CMC.

    Both tests build the same `_xyxy_tracklet` and an R whose cross-axis residual sits just below or just above 1e-6,
    then verify which branch (P-update vs P-freeze) `tracklet.apply_cmc(affine_mtx)` selected by inspecting the post-
    call `kf.state_covariance`.
    """

    def test_residual_below_atol_treated_as_axis_aligned(self) -> None:
        """Cross-axis residual below 1e-6 takes axis-aligned (P-update) branch."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        linear_mtx = np.array([[1.0, 5e-7], [5e-7, 1.0]])  # within atol=1e-6
        affine_mtx = np.zeros((2, 3), dtype=np.float32)
        affine_mtx[:2, :2] = linear_mtx
        tracklet = _xyxy_tracklet(bbox)
        covariance_before = tracklet.state_estimator.kf.state_covariance.copy()

        tracklet.apply_cmc(affine_mtx)

        # Branch was taken → P was multiplied by A, so it must differ slightly
        # from the original (or remain near-equal but not strictly identical).
        # Stronger contract: P matches A @ P_before @ A.T (not the freeze case).
        state_warp_mtx = np.eye(8, dtype=np.float64)
        state_warp_mtx[0:2, 0:2] = linear_mtx
        state_warp_mtx[2:4, 2:4] = linear_mtx
        state_warp_mtx[4:6, 4:6] = linear_mtx
        state_warp_mtx[6:8, 6:8] = linear_mtx
        expected_covariance = state_warp_mtx @ covariance_before @ state_warp_mtx.T
        np.testing.assert_allclose(tracklet.state_estimator.kf.state_covariance, expected_covariance, atol=1e-9)

    def test_residual_above_atol_treated_as_cross_axis(self) -> None:
        """Cross-axis residual above 1e-6 must take the freeze branch."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        linear_mtx = np.array([[1.0, 1e-3], [0.0, 1.0]])  # above atol=1e-6
        affine_mtx = np.zeros((2, 3), dtype=np.float32)
        affine_mtx[:2, :2] = linear_mtx
        tracklet = _xyxy_tracklet(bbox)
        covariance_before = tracklet.state_estimator.kf.state_covariance.copy()

        tracklet.apply_cmc(affine_mtx)

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state_covariance, covariance_before)


def _dense_covariance(dim: int) -> np.ndarray:
    """Fixed dense symmetric positive-definite matrix; no 2x2 block of it is invariant under rotation."""
    seed = (np.arange(dim * dim, dtype=np.float64).reshape(dim, dim) * 7.0 % 11.0 - 5.0) / 5.0 + np.eye(dim)
    return seed @ seed.T + np.eye(dim)


_CENTRE_ESTIMATORS = [
    pytest.param(XCYCWHStateEstimator, 8, id="xcycwh"),
    pytest.param(XCYCSRStateEstimator, 7, id="xcycsr"),
]


class TestCentreStateWarpOracle:
    """Hand-built oracle for how CMC warps centre-based (XCYCWH / XCYCSR) Kalman states.

    The centre and its velocity (state indices ``[0:2]`` and ``[4:6]``) are mapped by the 2x2 linear part of the
    transform and the centre additionally by the translation; size terms are untouched; the covariance becomes
    ``A P A.T`` with ``A = blockdiag(R at [0:2], R at [4:6], identity elsewhere)``. Expectations are written out by
    hand here and never produced by calling ``apply_cmc`` or any other warp entry point.
    """

    @pytest.mark.parametrize(("estimator_class", "dim"), _CENTRE_ESTIMATORS)
    @pytest.mark.parametrize(
        ("linear", "shift", "dtype"),
        [
            pytest.param(
                [[np.cos(np.pi / 6), -np.sin(np.pi / 6)], [np.sin(np.pi / 6), np.cos(np.pi / 6)]],
                [5.0, -3.0],
                np.float64,
                id="rotation-30deg",
            ),
            pytest.param([[0.0, -2.0], [2.0, 0.0]], [7.0, 4.0], np.float64, id="rotation-90deg-zoom-2"),
            pytest.param([[1.5, 0.3], [-0.2, 0.8]], [0.0, 1.0], np.float64, id="shear-and-anisotropic-scale"),
            pytest.param([[0.9, -0.1], [0.1, 0.9]], [-4.0, 2.5], np.float32, id="float32-similarity"),
        ],
    )
    def test_covariance_is_conjugated_by_block_rotation(
        self,
        estimator_class: type[BaseStateEstimator],
        dim: int,
        linear: list[list[float]],
        shift: list[float],
        dtype: type,
    ) -> None:
        """A rotation / scale / shear maps covariance P to A P A.T on the centre and velocity blocks only."""
        tracklet = BoTSORTTracklet(np.array([10.0, 20.0, 50.0, 80.0]), state_estimator_class=estimator_class)
        covariance = _dense_covariance(dim)
        tracklet.state_estimator.kf.state_covariance = covariance.copy()
        affine: np.ndarray = np.hstack([np.array(linear), np.array(shift)[:, np.newaxis]]).astype(dtype)
        rot = affine[:, :2].astype(np.float64)
        oracle = np.eye(dim)
        oracle[0:2, 0:2] = rot
        oracle[4:6, 4:6] = rot

        CMC.apply_batch(affine, [tracklet])

        np.testing.assert_allclose(
            tracklet.state_estimator.kf.state_covariance, oracle @ covariance @ oracle.T, rtol=1e-12
        )

    @pytest.mark.parametrize(("estimator_class", "dim"), _CENTRE_ESTIMATORS)
    def test_pure_translation_keeps_covariance_bit_identical(
        self, estimator_class: type[BaseStateEstimator], dim: int
    ) -> None:
        """A transform with an identity linear part moves the state but cannot change its uncertainty."""
        tracklet = BoTSORTTracklet(np.array([10.0, 20.0, 50.0, 80.0]), state_estimator_class=estimator_class)
        covariance = _dense_covariance(dim)
        tracklet.state_estimator.kf.state_covariance = covariance.copy()

        CMC.apply_batch(np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -9.0]]), [tracklet])

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state_covariance, covariance)

    @pytest.mark.parametrize(
        ("estimator_class", "state", "expected"),
        [
            pytest.param(
                XCYCWHStateEstimator,
                [10.0, 20.0, 4.0, 6.0, 1.0, 2.0, 0.1, 0.2],
                [-35.0, 27.0, 4.0, 6.0, -4.0, 2.0, 0.1, 0.2],
                id="xcycwh",
            ),
            pytest.param(
                XCYCSRStateEstimator,
                [10.0, 20.0, 24.0, 0.5, 1.0, 2.0, 0.3],
                [-35.0, 27.0, 24.0, 0.5, -4.0, 2.0, 0.3],
                id="xcycsr",
            ),
        ],
    )
    def test_state_under_rotation_and_zoom_matches_hand_computed_values(
        self, estimator_class: type[BaseStateEstimator], state: list[float], expected: list[float]
    ) -> None:
        """Rotation by 90 degrees with 2x zoom plus (5, 7): centre (10, 20) -> (-35, 27), velocity (1, 2) -> (-4, 2).

        The translation reaches the position only (never the velocity), and width / height / scale / ratio and their
        velocities keep their values.
        """
        tracklet = BoTSORTTracklet(np.array([10.0, 20.0, 50.0, 80.0]), state_estimator_class=estimator_class)
        tracklet.state_estimator.kf.state = np.array(state).reshape(-1, 1)
        affine = np.array([[0.0, -2.0, 5.0], [2.0, 0.0, 7.0]])

        CMC.apply_batch(affine, [tracklet])

        np.testing.assert_allclose(tracklet.state_estimator.kf.state.ravel(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "linear_mtx",
    [
        np.array([[0.0, -1.0], [1.0, 0.0]]),  # rotation
        np.array([[-1.0, 0.0], [0.0, 1.0]]),  # reflection
        np.array([[1.0, 0.5], [0.0, 1.0]]),  # shear
        np.array([[2.0, 0.0], [0.0, 0.5]]),  # axis-aligned scale
    ],
)
def test_xyxy_batch_matches_single_under_non_translation_R(linear_mtx: np.ndarray) -> None:
    """CMC.apply_batch and per-track apply_cmc must agree for any 2x2 R on XYXY state."""
    bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
    affine_mtx = np.array(
        [[linear_mtx[0, 0], linear_mtx[0, 1], 7.0], [linear_mtx[1, 0], linear_mtx[1, 1], -2.0]], dtype=np.float32
    )
    single = _xyxy_tracklet(bbox)
    batched = _xyxy_tracklet(bbox)

    single.apply_cmc(affine_mtx)
    CMC.apply_batch(affine_mtx, [batched])

    np.testing.assert_allclose(single.state_estimator.kf.state, batched.state_estimator.kf.state, atol=1e-9)
    np.testing.assert_allclose(
        single.state_estimator.kf.state_covariance, batched.state_estimator.kf.state_covariance, atol=1e-9
    )


def test_xyxy_apply_cmc_90deg_rotation_state_is_axis_aligned() -> None:
    """After 90° rotation, the post-CMC XYXY state must remain a valid box."""
    bbox = np.array([0.0, 0.0, 2.0, 4.0], dtype=np.float32)
    linear_mtx = np.array([[0.0, -1.0], [1.0, 0.0]])  # +90° rotation about origin
    affine_mtx = np.zeros((2, 3), dtype=np.float32)
    affine_mtx[:2, :2] = linear_mtx
    tracklet = _xyxy_tracklet(bbox)

    tracklet.apply_cmc(affine_mtx)

    state = tracklet.state_estimator.kf.state.reshape(-1)
    # Original corners (0,0),(2,0),(2,4),(0,4) rotate to (0,0),(0,2),(-4,2),(-4,0)
    # → enclosing box [-4, 0, 0, 2]
    np.testing.assert_allclose([state[0], state[1], state[2], state[3]], [-4.0, 0.0, 0.0, 2.0], atol=1e-9)
    assert state[0] < state[2], "x1 must remain < x2"
    assert state[1] < state[3], "y1 must remain < y2"


def test_xyxy_velocity_rotates_without_translation() -> None:
    """Velocity entries (state[4:8]) must transform via R only, not R+t."""
    bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
    tracklet = _xyxy_tracklet(bbox)
    # Inject a known non-zero velocity quad: vx1=1, vy1=0, vx2=0, vy2=1
    tracklet.state_estimator.kf.state[4, 0] = 1.0
    tracklet.state_estimator.kf.state[5, 0] = 0.0
    tracklet.state_estimator.kf.state[6, 0] = 0.0
    tracklet.state_estimator.kf.state[7, 0] = 1.0
    linear_mtx = np.array([[0.0, -1.0], [1.0, 0.0]])  # +90° rotation
    affine_mtx = np.zeros((2, 3), dtype=np.float32)
    affine_mtx[:2, :2] = linear_mtx
    affine_mtx[:2, 2] = np.array([100.0, 200.0])  # large t — must NOT bleed into velocity

    tracklet.apply_cmc(affine_mtx)

    # x' = -y and y' = x, so the new edges are x1' = -y2, y1' = x1, x2' = -y1, y2' = x2
    # → velocities [-vy2, vx1, -vy1, vx2] = [-1, 1, 0, 0] (no translation applied)
    velocity = tracklet.state_estimator.kf.state.reshape(-1)[4:8]
    np.testing.assert_allclose(velocity, [-1.0, 1.0, 0.0, 0.0], atol=1e-9)


class TestXYXYVelocityWarp:
    """XYXY velocities follow the corner that becomes each new edge; they have no ordering of their own."""

    SHRINKING = (5.0, 3.0, -5.0, -3.0)

    @pytest.mark.parametrize("translation", [(0.0, 0.0), (100.0, -40.0)], ids=["identity", "translation"])
    def test_identity_linear_part_keeps_shrinking_velocities(self, translation: tuple[float, float]) -> None:
        """A shrinking box has vx1 > vx2; a transform with no linear change must not swap them."""
        tracklet = _xyxy_tracklet(np.array([100.0, 100.0, 200.0, 200.0]))
        tracklet.state_estimator.kf.state[4:8, 0] = self.SHRINKING
        affine_mtx = np.eye(2, 3)
        affine_mtx[:, 2] = translation

        CMC.apply_batch(affine_mtx, [tracklet])

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state[4:8, 0], self.SHRINKING)

    def test_zero_size_box_keeps_velocities_under_identity(self) -> None:
        """Tied corners on a zero-size box must not map both edges onto one corner's velocity."""
        tracklet = _xyxy_tracklet(np.array([100.0, 100.0, 100.0, 100.0]))
        tracklet.state_estimator.kf.state[4:8, 0] = self.SHRINKING

        CMC.apply_batch(np.eye(2, 3), [tracklet])

        np.testing.assert_array_equal(tracklet.state_estimator.kf.state[4:8, 0], self.SHRINKING)

    @pytest.mark.parametrize(
        ("box", "velocity", "linear"),
        [
            pytest.param([0, 0, 0, 10], [-1, 0, 1, 0], [[-1, 0], [0, 1]], id="reflect-zero-width"),
            pytest.param([0, 0, 10, 0], [0, -1, 0, 1], [[1, 0], [0, -1]], id="reflect-zero-height"),
            pytest.param([0, 0, 10, 0], [0, -1, 0, 1], [[0, -1], [1, 0]], id="rotate-zero-height"),
        ],
    )
    def test_degenerate_expanding_box_follows_transformed_edges(
        self, box: list[int], velocity: list[int], linear: list[list[int]]
    ) -> None:
        """Tied position edges follow the transformed direction when a box expands."""
        box_array = np.array(box, dtype=float)
        rotation = np.array(linear, dtype=float)
        tracklet = _xyxy_tracklet(box_array)
        tracklet.state_estimator.kf.state[4:8, 0] = velocity

        CMC.apply_batch(np.column_stack((rotation, [0, 0])), [tracklet])

        state = tracklet.state_estimator.kf.state.reshape(-1)
        x1, y1, x2, y2 = box_array + velocity
        moved = CMC.warp_xyxy_corners(x1, y1, x2, y2, rotation)
        np.testing.assert_allclose(state[4:8], np.array(moved) - state[:4])

    @pytest.mark.parametrize(
        "linear",
        [
            [[0.0, -1.0], [1.0, 0.0]],
            [[-1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 0.5]],
            [[0.96, -0.28], [0.28, 0.96]],
            [[1.0, 0.2], [0.0, 1.0]],
        ],
        ids=["rot90", "reflect_x", "scale", "rot16", "shear"],
    )
    @pytest.mark.parametrize("velocity", [SHRINKING, (-5.0, -3.0, 5.0, 3.0), (1.0, 0.0, 0.0, 1.0)])
    def test_velocity_matches_motion_of_warped_box(
        self, linear: list[list[float]], velocity: tuple[float, float, float, float]
    ) -> None:
        """Warped velocity equals warp(box + v) - warp(box), so prediction agrees with warping the next box."""
        box = np.array([100.0, 40.0, 200.0, 240.0])
        affine_mtx = np.column_stack([np.array(linear), [30.0, -20.0]])
        tracklet = _xyxy_tracklet(box)
        tracklet.state_estimator.kf.state[4:8, 0] = velocity

        CMC.apply_batch(affine_mtx, [tracklet])

        state = tracklet.state_estimator.kf.state.reshape(-1)
        x1, y1, x2, y2 = box + np.array(velocity)
        warped_moved = CMC.warp_xyxy_corners(x1, y1, x2, y2, np.array(linear), np.array([30.0, -20.0]))
        np.testing.assert_allclose(state[4:8], np.array(warped_moved) - state[:4], atol=1e-9)

    def test_batch_rows_pick_their_own_corners(self) -> None:
        """Each tracklet in a batch reads its velocities from its own extreme corners.

        Upright boxes all pick the same corners for a given R, so the second box is inverted (x1 > x2, y1 > y2), which
        OC-SORT's state can reach, to make the rows differ.
        """
        boxes = [np.array([10.0, 20.0, 50.0, 80.0]), np.array([-100.0, 900.0, -300.0, 500.0])]
        velocities = [(1.0, 2.0, 3.0, 4.0), (-7.0, 6.0, -8.0, 5.0)]
        affine_mtx = np.array([[0.96, -0.28, 5.0], [0.28, 0.96, 7.0]])
        batched = [_xyxy_tracklet(box) for box in boxes]
        for tracklet, velocity in zip(batched, velocities, strict=True):
            tracklet.state_estimator.kf.state[4:8, 0] = velocity

        CMC.apply_batch(affine_mtx, batched)

        for tracklet, box, velocity in zip(batched, boxes, velocities, strict=True):
            single = _xyxy_tracklet(box)
            single.state_estimator.kf.state[4:8, 0] = velocity
            CMC.apply_batch(affine_mtx, [single])
            np.testing.assert_array_equal(tracklet.state_estimator.kf.state, single.state_estimator.kf.state)
        # Inverted row: low x from (x2, y1), low y from (x2, y2), high x from (x1, y2), high y from (x1, y1).
        np.testing.assert_allclose(batched[1].state_estimator.kf.state[4:8, 0], [-9.36, 2.56, -8.12, 3.8], atol=1e-9)

    def test_identity_cmc_prediction_matches_no_cmc_for_shrinking_box(self) -> None:
        """On a static camera, an identity transform must not change where a shrinking lost track is predicted."""

        def predict(transform: np.ndarray | None) -> np.ndarray:
            tracker = BoTSORTTracker(state_estimator_class=XYXYStateEstimator, minimum_consecutive_frames=1)
            for frame in range(20):
                low, high = 100.0 + frame * 6, 500.0 - frame * 6
                detections = sv.Detections(
                    xyxy=np.array([[low, low, high, high]]), confidence=np.array([0.9], dtype=np.float32)
                )
                tracker.update(detections, cmc_transform=transform)
            for _ in range(5):
                tracker.update(sv.Detections.empty(), cmc_transform=transform)
            return tracker.tracked_objects.xyxy[0]

        np.testing.assert_allclose(predict(np.eye(2, 3)), predict(None), atol=1e-3)


class TestCMCApplyBatchAdversarial:
    """Adversarial H inputs to CMC.apply_batch.

    Covers wrong-shape H (should raise) and non-finite H values (should propagate to state without raising).
    """

    def test_wrong_shape_h_raises(self) -> None:
        """H with (2,2) shape must raise when the translation column is accessed."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        track = BoTSORTTracklet(bbox)
        bad_affine_mtx = np.eye(2, 2, dtype=np.float32)

        with pytest.raises((IndexError, ValueError)):
            CMC.apply_batch(bad_affine_mtx, [track])

    @pytest.mark.parametrize(
        "fill_val",
        [float("nan"), float("inf"), float("-inf")],
        ids=["nan", "inf", "-inf"],
    )
    def test_non_finite_h_propagates_to_state(self, fill_val: float) -> None:
        """Non-finite H values must propagate into track state without raising."""
        bbox = np.array([10.0, 20.0, 50.0, 80.0], dtype=np.float32)
        track = BoTSORTTracklet(bbox)
        bad_affine_mtx = np.full((2, 3), fill_val, dtype=np.float32)

        CMC.apply_batch(bad_affine_mtx, [track])  # must not raise

        state = track.state_estimator.kf.state.reshape(-1)
        assert not np.all(np.isfinite(state)), "Non-finite H must propagate to track state"


@pytest.mark.parametrize(
    ("build", "method"),
    [
        pytest.param(BoTSORTTracker, "apply_cmc_batch", id="botsort-tracker"),
        pytest.param(McByteTracker, "apply_cmc_batch", id="mcbyte-tracker"),
        pytest.param(lambda: McByteTracklet(np.array([10.0, 20.0, 50.0, 80.0])), "apply_cmc", id="mcbyte-tracklet"),
    ],
)
def test_old_transform_keyword_warns_and_moves_tracks(build: Callable[[], Any], method: str) -> None:
    """The old `H=` keyword warns and applies the transform, as `affine_mtx=` does."""
    affine_mtx = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -3.0]], dtype=np.float32)
    target = build()
    tracklet: Any
    if isinstance(target, McByteTracklet):
        tracklet = target
    else:
        tracklet = BoTSORTTracklet(np.array([10.0, 20.0, 50.0, 80.0]))
        target.tracks = [tracklet]
    expected = copy.deepcopy(tracklet)
    CMC.apply_batch(affine_mtx, [expected])

    with pytest.warns(FutureWarning, match="affine_mtx"):
        getattr(target, method)(H=affine_mtx)

    np.testing.assert_array_equal(tracklet.state_estimator.kf.state, expected.state_estimator.kf.state)
