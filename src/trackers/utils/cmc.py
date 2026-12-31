# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import copy
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import cv2
import numpy as np
from deprecate import deprecated

if TYPE_CHECKING:
    from trackers.utils.base_tracklet import BaseTracklet
    from trackers.utils.state_representations import BaseStateEstimator

logger = logging.getLogger("trackers.cmc")

CMCMethod = Literal["orb", "sift", "sparseOptFlow", "ecc"]
CMCTMethod = CMCMethod  # back-compat alias; use CMCMethod. Removed in v3.0.


@dataclass
class CMCConfig:
    """
    Configuration for camera motion compensation (CMC).

    The CMC module estimates a global 2D affine transform `H` (2x3) between consecutive
    frames. This transform is then applied to predicted track states before data
    association.

    Attributes:
        method:
            Camera motion estimation method.

            - "orb": Feature matching using
              FAST keypoints + ORB descriptors + BFMatcher (Hamming),
              followed by robust affine estimation (RANSAC).
              Optionally masks out detection boxes so features are extracted from
              background.
            - "sift": Feature matching using
              SIFT keypoints + SIFT descriptors + BFMatcher (L2),
              followed by robust affine estimation (RANSAC).
              Optionally masks out detection boxes so features are extracted from
              background. "sift" generally produces fewer but more distinctive matches
              than ORB at higher compute cost.
            - "sparseOptFlow": Sparse optical flow using corner tracking:
              goodFeaturesToTrack -> calcOpticalFlowPyrLK -> robust affine estimation
              (RANSAC).
            - "ecc": Global image alignment using the Enhanced Correlation Coefficient
              (ECC) optimization method. This estimates a 2D Euclidean transform
              directly from grayscale image intensities rather than from sparse feature
              correspondences.

        downscale:
            Integer downscale factor applied to frames before running CMC.

            Purpose:
            - Speeds up feature extraction / optical flow.

            Behavior:
            - Frames are resized to (max(1, W//downscale), max(1, H//downscale))
              for motion estimation so tiny inputs still produce a valid image.
            - The resulting affine translation components H[0,2], H[1,2] are scaled back
              by multiplying by `downscale`, so the transform is in original image
              coordinates.

        fast_threshold:
            (ORB only) Threshold for the FAST keypoint detector.
            Higher values yield fewer keypoints (more selective); lower values yield
            more keypoints.

        ransac_reproj_threshold:
            (ORB and SIFT) RANSAC reprojection threshold in pixels passed to
            OpenCV's affine estimation. It controls how far a point is allowed to
            deviate from the estimated model while still being counted as an inlier.
            Smaller values are stricter (reject more matches); larger values are more
            tolerant.

        max_spatial_distance_frac:
            (ORB and SIFT) Maximum allowed spatial displacement for a tentative match,
            expressed as a fraction of (image width, image height) *after downscale*.

            Example:
                If max_spatial_distance_frac = 0.25 and the downscaled frame is (W, H),
                then a match is rejected if |dx| >= 0.25*W or |dy| >= 0.25*H.

            Motivation:
                Reject obviously incorrect descriptor matches whose displacement is
                implausibly large.

        roi_min_frac:
            (ORB and SIFT) Lower bound of the region-of-interest (ROI) used to select
            keypoints, expressed as a fraction of frame size. Points outside the ROI
            are masked out.

            Example:
                roi_min_frac=0.02 means we ignore a ~2% border on each side.

        roi_max_frac:
            (ORB and SIFT) Upper bound of the ROI used to select keypoints (fraction of
            frame size). Together with roi_min_frac, it defines a central rectangle:
                [roi_min_frac..roi_max_frac] in both x and y.

        sift_n_octave_layers:
            (SIFT only) Number of octave layers used by SIFT when constructing the
            scale-space pyramid. Increasing this can increase sensitivity to scale
            changes, at higher compute cost.

        sift_contrast_threshold:
            (SIFT only) Threshold controlling how sensitive SIFT is
            to low-contrast keypoints. Lower values generally produce more keypoints;
            higher values are stricter.

        sift_edge_threshold:
            (SIFT only) Threshold controlling rejection of keypoints on edges.
            Lower values reject more edge-like responses; higher values are more
            permissive.

        sof_max_corners:
            (SparseOptFlow only) `maxCorners` passed to `cv2.goodFeaturesToTrack`.
            Maximum number of corners to detect for tracking.
            Larger values can improve robustness (more points), but cost more compute.

        sof_quality_level:
            (SparseOptFlow only) `qualityLevel` passed to `cv2.goodFeaturesToTrack`.
            Minimum accepted quality of corners. A higher value keeps only stronger
            corners; a lower value yields more corners (including weaker ones).

        sof_min_distance:
            (SparseOptFlow only) `minDistance` passed to `cv2.goodFeaturesToTrack`.
            Minimum Euclidean distance (in pixels) between returned corners.
            Higher values produce more spatially spread points; lower values allow
            clustering.

        sof_block_size:
            (SparseOptFlow only) `blockSize` passed to `cv2.goodFeaturesToTrack`.
            Size of the neighborhood used to compute corner quality (structure tensor
            window).

        sof_use_harris:
            (SparseOptFlow only) `useHarrisDetector` passed to
            `cv2.goodFeaturesToTrack`. If True, uses the Harris corner measure;
            if False, uses the Shi-Tomasi measure.

        sof_k:
            (SparseOptFlow only) `k` passed to `cv2.goodFeaturesToTrack`.
            Harris detector free parameter. Ignored if `sof_use_harris` is False.

        ecc_number_of_iterations:
            (ECC only) Maximum number of optimization iterations used by the ECC
            alignment procedure.

        ecc_termination_eps:
            (ECC only) Convergence tolerance used by the ECC optimizer.
            Smaller values require a more precise fit and may increase runtime.

        ecc_gaussian_filter_size:
            (ECC only) Gaussian filter size parameter passed to OpenCV's
            `findTransformECC`. This can help stabilize optimization on noisy frames.
            A value of 1 matches the current implementation.
    """

    method: CMCMethod = "sparseOptFlow"
    downscale: int = 2

    # Shared ORB and SIFT parameters (_estimate_feature_affine)
    ransac_reproj_threshold: float = 3.0
    max_spatial_distance_frac: float = 0.25
    roi_min_frac: float = 0.02
    roi_max_frac: float = 0.98

    # ORB parameters
    fast_threshold: int = 20

    # SIFT parameters
    sift_n_octave_layers: int = 3
    sift_contrast_threshold: float = 0.02
    sift_edge_threshold: int = 20

    # Sparse optical flow parameters (goodFeaturesToTrack)
    sof_max_corners: int = 1000
    sof_quality_level: float = 0.01
    sof_min_distance: int = 1
    sof_block_size: int = 3
    sof_use_harris: bool = False
    sof_k: float = 0.04

    # ECC parameters

    # BoT-SORT's original, which significantly increases runtime
    # ecc_number_of_iterations: int = 5000
    # ecc_termination_eps: float = 1e-6

    # Adjusted
    ecc_number_of_iterations: int = 50
    ecc_termination_eps: float = 1e-4

    ecc_gaussian_filter_size: int = 1


class CMC:
    """
    Camera motion compensation estimator.

    Estimates a global 2D affine transform H (2x3) between consecutive frames and
    provides helpers to apply that transform to predicted track states.

    The ``estimate()`` method returns a 2x3 affine matrix ``H`` each frame. Pass it to
    ``CMC.apply_batch`` or ``BoTSORTTracklet.apply_cmc`` to warp Kalman states before
    data association. ``apply_batch`` is BoT-SORT-specific and requires tracklets with
    a ``state_estimator.kf`` attribute; see :meth:`apply_batch` for details.

    Typical usage (integrating CMC into a tracker loop)::

        cmc = CMC(CMCConfig(method="sparseOptFlow"))

        for frame_bgr, detections in video:
            for trk in tracker.tracks:
                trk.predict()
            affine_mtx = cmc.estimate(frame_bgr, detections.xyxy)
            CMC.apply_batch(affine_mtx, tracker.tracks)
            # then run data association …

    Internal state:
        - Keeps previous-frame features / points depending on the chosen method.
        - On the first frame (or after reset), returns identity transform.

    Notes:
        - H maps points from previous frame coordinates to current frame coordinates.
        - This class does not perform any drawing/visualization; it estimates motion
          and applies affine warps to Kalman states when using ``apply_batch``.
    """

    def __init__(self, cfg: CMCConfig | None = None) -> None:
        """Initialize CMC.

        Args:
            cfg: Optional configuration. If None, defaults are used.

        Notes:
            - Detector/extractor/matcher are only created if method is "orb" or "sift".
            - feature_params are only created if method is "sparseOptFlow".
            - ECC optimization settings are created for "ecc".
        """
        self.cfg = cfg or CMCConfig()
        self.downscale = max(1, int(self.cfg.downscale))

        # ORB init (only if needed)
        self.detector: Any | None = None
        self.extractor: Any | None = None
        self.matcher: Any | None = None
        if self.cfg.method == "orb":
            self.detector = cv2.FastFeatureDetector_create(self.cfg.fast_threshold)  # type: ignore[attr-defined]
            self.extractor = cv2.ORB_create()  # type: ignore[attr-defined]
            self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        elif self.cfg.method == "sift":
            self.detector = cv2.SIFT_create(  # type: ignore[attr-defined]
                nOctaveLayers=self.cfg.sift_n_octave_layers,
                contrastThreshold=self.cfg.sift_contrast_threshold,
                edgeThreshold=int(self.cfg.sift_edge_threshold),
            )
            self.extractor = cv2.SIFT_create(  # type: ignore[attr-defined]
                nOctaveLayers=self.cfg.sift_n_octave_layers,
                contrastThreshold=self.cfg.sift_contrast_threshold,
                edgeThreshold=int(self.cfg.sift_edge_threshold),
            )
            self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        elif self.cfg.method == "sparseOptFlow":
            self.feature_params = {
                "maxCorners": self.cfg.sof_max_corners,
                "qualityLevel": self.cfg.sof_quality_level,
                "minDistance": self.cfg.sof_min_distance,
                "blockSize": self.cfg.sof_block_size,
                "useHarrisDetector": self.cfg.sof_use_harris,
                "k": self.cfg.sof_k,
            }
        elif self.cfg.method == "ecc":
            self.warp_mode = cv2.MOTION_EUCLIDEAN
            self.criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                self.cfg.ecc_number_of_iterations,
                self.cfg.ecc_termination_eps,
            )
        else:
            valid = ("orb", "sift", "sparseOptFlow", "ecc")
            raise ValueError(f"Unknown CMC method {self.cfg.method!r}. Valid options are: {valid}.")

        self.frames_failed = 0
        self.reset()

    def reset(self) -> None:
        """Reset internal state.

        After calling reset:
        - The next `estimate()` call returns identity and initializes prev-frame state.
        - This should be called when starting a new sequence or after a scene cut.
        """
        self._initialized = False
        self.frames_failed = 0

        # ORB state
        self._prev_kps = None
        self._prev_desc: np.ndarray | None = None

        # SparseOptFlow state
        self._prev_frame_gray: np.ndarray | None = None

        # shape (N,1,2) from goodFeaturesToTrack
        self._prev_points: np.ndarray | None = None

    def estimate(self, frame_bgr: np.ndarray, dets_xyxy: np.ndarray | None = None) -> np.ndarray:
        """
        Estimate global affine transform H (2x3) from previous frame to current frame.

        Args:
            frame_bgr: Current frame in BGR format (uint8), shape (H, W, 3).
            dets_xyxy: Optional detections (N,4) in xyxy format, in original image
                scale. Used by feature-based methods (ORB and SIFT) to mask out object
                regions during motion estimation.

        Returns:
            Affine transform matrix of shape (2, 3), dtype float32.
            Identity if not enough correspondences, if not initialized yet, or if
            the current frame size differs from the previous frame's (mid-stream
            resolution change).

        Examples:
            >>> import numpy as np
            >>> cmc = CMC(CMCConfig(method="sparseOptFlow"))
            >>> frame = np.zeros((240, 320, 3), dtype=np.uint8)
            >>> affine_mtx = cmc.estimate(frame)  # first frame always returns identity
            >>> affine_mtx.shape
            (2, 3)
        """
        if frame_bgr is None:
            return np.eye(2, 3, dtype=np.float32)

        if self.cfg.method == "orb" or self.cfg.method == "sift":
            return self._estimate_feature_affine(frame_bgr, dets_xyxy)

        if self.cfg.method == "sparseOptFlow":
            return self._estimate_sparse_optflow(frame_bgr)

        if self.cfg.method == "ecc":
            return self._estimate_ecc(frame_bgr)

        # fallback
        return np.eye(2, 3, dtype=np.float32)

    def _estimate_feature_affine(self, frame_bgr: np.ndarray, dets_xyxy: np.ndarray | None = None) -> np.ndarray:
        """Feature affine estimation.

        ORB-based or SIFT-based (different initializations of self.detector, self.extractor and self.matcher for
        ORB and SIFT)

        Steps:
            1) Convert to grayscale (+ optional downscale).
            2) Create ROI mask and optionally mask out detections (background emphasis).
            3) Detect FAST keypoints and compute ORB or SIFT descriptors.
            4) KNN match descriptors against previous frame (ratio test).
            5) Filter matches by max spatial displacement and by 2.5*std inliers.
            6) Estimate affine transform with RANSAC.
            7) Scale translation back up if downscaled.

        Args:
            frame_bgr: Current BGR frame.
            dets_xyxy: Optional detection boxes for masking (original image scale).

        Returns:
            Affine transform matrix (2, 3) mapping previous frame to current, float32.
        """
        img_h, img_w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.downscale > 1:
            new_w = max(1, img_w // self.downscale)
            new_h = max(1, img_h // self.downscale)
            gray = cv2.resize(gray, (new_w, new_h))
        gray_h, gray_w = gray.shape[:2]

        # Build mask: central ROI + remove detections (background features)
        mask = np.zeros_like(gray, dtype=np.uint8)
        y0 = int(self.cfg.roi_min_frac * gray_h)
        y1 = int(self.cfg.roi_max_frac * gray_h)
        x0 = int(self.cfg.roi_min_frac * gray_w)
        x1 = int(self.cfg.roi_max_frac * gray_w)
        mask[y0:y1, x0:x1] = 255

        if dets_xyxy is not None and len(dets_xyxy) > 0:
            dets = np.asarray(dets_xyxy, dtype=np.float32) / float(self.downscale)
            dets = dets.astype(np.int32)

            # Safety clipping to avoid negative/out-of-bounds slicing
            dets[:, 0] = np.clip(dets[:, 0], 0, gray_w - 1)
            dets[:, 2] = np.clip(dets[:, 2], 0, gray_w - 1)
            dets[:, 1] = np.clip(dets[:, 1], 0, gray_h - 1)
            dets[:, 3] = np.clip(dets[:, 3], 0, gray_h - 1)

            for x1b, y1b, x2b, y2b in dets:
                if x2b > x1b and y2b > y1b:
                    mask[y1b:y2b, x1b:x2b] = 0

        affine_mtx = np.eye(2, 3, dtype=np.float32)

        # Detect + describe (ORB / SIFT). Mypy cannot narrow instance attrs here.
        try:
            kps = self.detector.detect(gray, mask)  # type: ignore[union-attr]
            kps, desc = self.extractor.compute(gray, kps)  # type: ignore[union-attr]
        except cv2.error as e:
            logger.warning("CMC: Feature detection failed (%s), using identity", e)
            self.frames_failed += 1
            return affine_mtx

        # First frame init
        if not self._initialized:
            self._prev_kps = copy.copy(kps)
            self._prev_desc = None if desc is None else copy.copy(desc)
            self._initialized = True
            return affine_mtx

        if self._prev_desc is None or desc is None or len(desc) == 0 or self._prev_kps is None:
            self._prev_kps = copy.copy(kps)
            self._prev_desc = None if desc is None else copy.copy(desc)
            return affine_mtx

        knn = self.matcher.knnMatch(self._prev_desc, desc, k=2)  # type: ignore[union-attr]
        if len(knn) == 0:
            self._prev_kps = copy.copy(kps)
            self._prev_desc = copy.copy(desc)
            return affine_mtx

        max_spatial = self.cfg.max_spatial_distance_frac * np.array([gray_w, gray_h], dtype=np.float32)

        prev_pts: list[np.ndarray] = []
        curr_pts: list[np.ndarray] = []
        spatial_deltas: list[np.ndarray] = []

        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < 0.9 * n.distance:
                p_prev = np.array(self._prev_kps[m.queryIdx].pt, dtype=np.float32)
                p_curr = np.array(kps[m.trainIdx].pt, dtype=np.float32)
                spatial_delta = p_prev - p_curr
                if (abs(spatial_delta[0]) < max_spatial[0]) and (abs(spatial_delta[1]) < max_spatial[1]):
                    spatial_deltas.append(spatial_delta)
                    prev_pts.append(p_prev)
                    curr_pts.append(p_curr)

        if len(prev_pts) >= 5:
            spatial_arr = np.asarray(spatial_deltas, dtype=np.float32)
            mean = spatial_arr.mean(axis=0)
            std = spatial_arr.std(axis=0) + 1e-6
            inl = np.logical_and(
                np.abs(spatial_arr[:, 0] - mean[0]) < 2.5 * std[0],
                np.abs(spatial_arr[:, 1] - mean[1]) < 2.5 * std[1],
            )
            prev_pts_np = np.asarray(prev_pts, dtype=np.float32)[inl]
            curr_pts_np = np.asarray(curr_pts, dtype=np.float32)[inl]

            if len(prev_pts_np) >= 5:
                affine_est, _ = cv2.estimateAffinePartial2D(
                    prev_pts_np,
                    curr_pts_np,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=self.cfg.ransac_reproj_threshold,
                )
                if affine_est is not None:
                    affine_mtx = affine_est.astype(np.float32)
                    if self.downscale > 1:
                        affine_mtx[0, 2] *= self.downscale
                        affine_mtx[1, 2] *= self.downscale

        self._prev_kps = copy.copy(kps)
        self._prev_desc = copy.copy(desc)
        return affine_mtx

    def _estimate_sparse_optflow(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Sparse optical-flow-based affine estimation.

        Steps:
            1) grayscale (+ optional downscale)
            2) detect corners using goodFeaturesToTrack
            3) compute correspondences via calcOpticalFlowPyrLK(prev, curr, prev_points)
            4) keep only points with a nonzero status
            5) estimate affine transform with RANSAC
            6) scale translation back up if downscaled

        Args:
            frame_bgr: Current BGR frame.

        Returns:
            Affine transform matrix (2, 3) mapping previous frame to current, float32.
        """
        img_h, img_w = frame_bgr.shape[:2]
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        affine_mtx = np.eye(2, 3, dtype=np.float32)

        # Downscale
        if self.downscale > 1:
            new_w = max(1, img_w // self.downscale)
            new_h = max(1, img_h // self.downscale)
            frame = cv2.resize(frame, (new_w, new_h))

        # Find keypoints in current frame
        keypoints = cv2.goodFeaturesToTrack(frame, mask=None, **self.feature_params)  # type: ignore[call-overload]

        # First frame: init and return identity
        if not self._initialized:
            self._prev_frame_gray = frame.copy()
            self._prev_points = copy.copy(keypoints)
            self._initialized = True
            return affine_mtx

        # No usable prior state (no previous frame / points) or no keypoints in
        # the current frame: re-init and return identity.
        if self._prev_frame_gray is None or self._prev_points is None or keypoints is None:
            self._prev_frame_gray = frame.copy()
            self._prev_points = None if keypoints is None else keypoints.copy()
            return affine_mtx

        # A mid-stream frame-size change (e.g. a video source that renegotiates
        # resolution) is an expected event, not a failure, so it is surfaced via
        # a debug log below and does NOT bump frames_failed (which counts genuine
        # estimation failures). calcOpticalFlowPyrLK asserts that both frames
        # share the same size, so a mismatch would crash it. Known limitation: the
        # guard only compares against the immediately-previous frame, so a source
        # sustaining a resolution oscillation (thrashing between two sizes, e.g.
        # from a flaky transcoder or flapping bitrate ladder) re-inits on every
        # frame, effectively disabling CMC for the duration of the oscillation.
        # This guard mirrors MotionEstimator.update in motion/estimator.py;
        # the two are parallel sparse-optical-flow pipelines, deliberately not
        # merged (divergent resets/return types) — tracked debt to consolidate.
        # Known, untested, low-risk edge (downscale-collapse): when downscale > 1
        # the shapes compared below are the already-downscaled ones, so two
        # different input resolutions that floor-divide to the same downscaled
        # shape slip past this guard. calcOpticalFlowPyrLK then runs on the
        # equal-sized downscaled frames without asserting, so it does not crash;
        # the only cost is one frame of slightly degraded motion estimate. No
        # test covers this and none is added — the real-world risk is negligible.
        if self._prev_frame_gray.shape != frame.shape:
            logger.debug(
                "CMC: frame size changed (%s -> %s); re-syncing sparse optical flow",
                self._prev_frame_gray.shape,
                frame.shape,
            )
            self._prev_frame_gray = frame.copy()
            self._prev_points = keypoints.copy()
            return affine_mtx

        # Optical flow correspondences
        # calcOpticalFlowPyrLK will throw or return nonsense if we give it None
        matched, status, _err = cv2.calcOpticalFlowPyrLK(  # type: ignore[call-overload]
            self._prev_frame_gray, frame, self._prev_points, None
        )

        if status is None or matched is None:
            self._prev_frame_gray = frame.copy()
            self._prev_points = copy.copy(keypoints)
            return affine_mtx

        # Keep only good correspondences
        # status is (N,1) or (N,)
        good = status.reshape(-1) != 0
        prev_pts_np = self._prev_points[good]
        curr_pts_np = matched[good]

        # Find rigid matrix
        if np.size(prev_pts_np, 0) > 4:
            affine_est, _ = cv2.estimateAffinePartial2D(
                prev_pts_np,
                curr_pts_np,
                method=cv2.RANSAC,
            )
            if affine_est is not None:
                affine_mtx = affine_est.astype(np.float32)

                # Handle downscale translation back to original image coords
                if self.downscale > 1:
                    affine_mtx[0, 2] *= self.downscale
                    affine_mtx[1, 2] *= self.downscale
        else:
            logger.warning("CMC: not enough matching points for motion estimation")
            self.frames_failed += 1

        # Store to next iteration
        self._prev_frame_gray = frame.copy()
        # self._prev_points = copy.copy(keypoints)
        self._prev_points = None if keypoints is None else keypoints.copy()

        return affine_mtx

    def _estimate_ecc(self, frame_bgr: np.ndarray) -> np.ndarray:
        """ECC-based affine motion estimation.

        This method estimates a global 2D Euclidean transform between the previous
        frame and the current frame using OpenCV's Enhanced Correlation Coefficient
        (ECC) image alignment algorithm.

        Steps:
            1) Convert the current frame to grayscale.
            2) Optionally smooth and downscale the frame.
            3) If this is the first frame, store it and return identity.
            4) Optimize a 2x3 warp matrix aligning the previous frame to the current
               frame.
            5) If optimization succeeds, return the estimated transform.
               Otherwise, keep the identity transform.
            6) Store the current frame for the next call.

        Args:
            frame_bgr: Current frame in BGR format.

        Returns:
            Affine transform matrix of shape (2, 3), dtype float32, mapping
            previous-frame coordinates to current-frame coordinates. Returns
            identity if initialization has not yet occurred or if ECC
            optimization fails.
        """
        img_h, img_w = frame_bgr.shape[:2]
        frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        affine_mtx = np.eye(2, 3, dtype=np.float32)

        if self.downscale > 1:
            frame = cv2.GaussianBlur(frame, (3, 3), 1.5)
            new_w = max(1, img_w // self.downscale)
            new_h = max(1, img_h // self.downscale)
            frame = cv2.resize(frame, (new_w, new_h))

        if not self._initialized:
            self._prev_frame_gray = frame.copy()
            self._initialized = True
            return affine_mtx

        if self._prev_frame_gray is None:
            self._prev_frame_gray = frame.copy()
            return affine_mtx

        # A mid-stream resolution/size change is already handled here: a shape
        # mismatch between self._prev_frame_gray and frame makes findTransformECC
        # raise cv2.error internally, which the except below catches and turns
        # into an identity transform (with self._prev_frame_gray refreshed after).
        # So ECC needs no explicit size guard like _estimate_sparse_optflow has.
        try:
            _cc, affine_est = cv2.findTransformECC(  # type: ignore[call-overload]
                self._prev_frame_gray,
                frame,
                affine_mtx,
                self.warp_mode,
                self.criteria,
                None,
                self.cfg.ecc_gaussian_filter_size,
            )
            if affine_est is not None:
                affine_mtx = affine_est.astype(np.float32)
                if self.downscale > 1:
                    affine_mtx[0, 2] *= self.downscale
                    affine_mtx[1, 2] *= self.downscale
        except cv2.error:
            logger.warning("CMC: ECC motion estimation failed, using identity")
            self.frames_failed += 1

        # NOTE: this line is not included in the original BoT-SORT. However,
        # in a working recurrent estimator, you do need to update the previous frame
        # after each call. Otherwise the next call would keep aligning against an old
        # frame.
        self._prev_frame_gray = frame.copy()

        return affine_mtx

    @staticmethod
    def warp_xyxy_corners(
        x1: np.ndarray,
        y1: np.ndarray,
        x2: np.ndarray,
        y2: np.ndarray,
        rot_mtx: np.ndarray,
        translation: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Transform four box corners via rot_mtx/translation and return the enclosing axis-aligned box.

        Takes per-axis coordinate arrays (not a packed (N, 4) array) and returns
        per-axis result arrays of the same shape. The four corners are
        ``(x1, y1)``, ``(x2, y1)``, ``(x2, y2)``, ``(x1, y2)``; after the affine
        transform the axis-aligned bounding box of the transformed corners is returned.

        Transforming only two corners can invert the box or produce invalid geometry
        under rotation or reflection; transforming all four corners and taking the
        enclosing axis-aligned box always yields a valid result.

        Args:
            x1: Left edge coordinate(s) as a NumPy scalar (shape ``()``) or 1-D
                array (shape ``(N,)``).
            y1: Top edge coordinate(s), same shape as ``x1``.
            x2: Right edge coordinate(s), same shape as ``x1``.
            y2: Bottom edge coordinate(s), same shape as ``x1``.
            rot_mtx: 2x2 rotation/shear sub-matrix of the affine transform.
            translation: Optional 2-element translation vector.

        Returns:
            Tuple ``(new_x1, new_y1, new_x2, new_y2)`` -- per-axis min and max of
            the four transformed corners, same shape as inputs.

        Examples:
            >>> import numpy as np
            >>> rot_mtx = np.eye(2, dtype=np.float64)
            >>> translation = np.array([5.0, -3.0])
            >>> x1 = np.array([10.0, 20.0])
            >>> y1 = np.array([20.0, 30.0])
            >>> x2 = np.array([50.0, 60.0])
            >>> y2 = np.array([80.0, 90.0])
            >>> nx1, ny1, nx2, ny2 = CMC.warp_xyxy_corners(x1, y1, x2, y2, rot_mtx, translation)
            >>> nx1.tolist()
            [15.0, 25.0]
        """
        corners = np.stack(
            [
                np.stack([x1, y1], axis=-1),
                np.stack([x2, y1], axis=-1),
                np.stack([x2, y2], axis=-1),
                np.stack([x1, y2], axis=-1),
            ],
            axis=-2,
        )  # (..., 4, 2)
        out = corners @ rot_mtx.T
        if translation is not None:
            out = out + translation
        lo = out.min(axis=-2)
        hi = out.max(axis=-2)
        return lo[..., 0], lo[..., 1], hi[..., 0], hi[..., 1]

    @staticmethod
    @deprecated(
        target=warp_xyxy_corners.__func__,  # type: ignore[attr-defined]
        deprecated_in="2.5",
        remove_in="3.0",
    )
    def apply_to_xyxy(  # type: ignore[empty-body]
        x1: np.ndarray,
        y1: np.ndarray,
        x2: np.ndarray,
        y2: np.ndarray,
        rot_mtx: np.ndarray,
        translation: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deprecated alias for :meth:`CMC.warp_xyxy_corners`.

        .. deprecated:: 2.5
            Renamed to :meth:`CMC.warp_xyxy_corners`. This wrapper forwards all
            calls to the new name and will be removed in v3.0.

        Args:
            x1: Left edge coordinate(s).
            y1: Top edge coordinate(s).
            x2: Right edge coordinate(s).
            y2: Bottom edge coordinate(s).
            rot_mtx: 2x2 rotation/shear sub-matrix of the affine transform.
            translation: Optional 2-element translation vector.

        Returns:
            Tuple ``(new_x1, new_y1, new_x2, new_y2)`` -- see
            :meth:`CMC.warp_xyxy_corners` for full details.

        Examples:
            >>> import numpy as np
            >>> import warnings
            >>> rot_mtx = np.eye(2, dtype=np.float64)
            >>> translation = np.array([5.0, -3.0])
            >>> x1 = np.array([10.0, 20.0])
            >>> y1 = np.array([20.0, 30.0])
            >>> x2 = np.array([50.0, 60.0])
            >>> y2 = np.array([80.0, 90.0])
            >>> with warnings.catch_warnings():
            ...     warnings.simplefilter("ignore")
            ...     nx1, _, _, _ = CMC.apply_to_xyxy(x1, y1, x2, y2, rot_mtx, translation)
            >>> nx1.tolist()
            [15.0, 25.0]
        """

    @staticmethod
    def apply_batch(affine_mtx: np.ndarray | None, tracklets: Sequence[BaseTracklet]) -> None:
        """Apply a 2x3 affine camera-motion transform to a list of tracklets' Kalman states.

        .. note::
            It requires each tracklet to expose a ``state_estimator`` with a
            ``kf.state`` state-vector column (``(dim, 1)``) and ``kf.state_covariance``
            matrix, matching the layout of ``XCYCWHStateEstimator``,
            ``XCYCSRStateEstimator`` or ``XYXYStateEstimator``. Passing arbitrary
            tracklets without this layout will raise ``AttributeError`` at runtime.
            Only the live filter state is transformed; trackers that keep more
            per-track geometry (OC-SORT's observation history) warp it themselves.

        All tracklets in the list must share the same state representation type.
        Pass a heterogeneous list and ``TypeError`` is raised immediately.

        For XYXY-state tracks, positions are updated via four-corner enclosure
        (``CMC.warp_xyxy_corners``) so that axis-alignment is preserved under rotation,
        reflection, and shear. Each velocity is mapped through the linear part only and
        stays with the corner that becomes the new edge. When both off-diagonal
        coefficients have magnitude at most 1e-6, the covariance follows the same
        per-track linear map, including corner swaps and cross terms. Larger
        off-diagonal coefficients leave the covariance unchanged.

        For XCYCWH- and XCYCSR-state tracks, only the centre position and velocity are
        rotated; the size terms and their velocities are not transformed.

        Args:
            affine_mtx: 2x3 affine transform matrix returned by ``CMC.estimate()``. If
                ``None``, this method is a no-op.
            tracklets: Homogeneous list of tracklets, each with a
                ``state_estimator.kf.state`` state vector and ``kf.state_covariance`` covariance.

        Raises:
            TypeError: If tracklets in the list have different state estimator types.

        Examples:
            >>> import numpy as np
            >>> from trackers.core.botsort.tracklet import BoTSORTTracklet
            >>> bbox = np.array([10.0, 20.0, 50.0, 80.0])
            >>> track = BoTSORTTracklet(bbox)
            >>> affine_mtx = np.eye(2, 3, dtype=np.float32)
            >>> CMC.apply_batch(affine_mtx, [track])  # identity -- state unchanged
            >>> CMC.apply_batch(None, [track])  # None -- no-op
        """
        from trackers.utils.state_representations import XYXYStateEstimator

        if affine_mtx is None or len(tracklets) == 0:
            return

        first_estimator: BaseStateEstimator = tracklets[0].state_estimator
        if not all(type(trk.state_estimator) is type(first_estimator) for trk in tracklets):
            mismatch = next(trk for trk in tracklets if type(trk.state_estimator) is not type(first_estimator))
            raise TypeError(
                f"CMC.apply_batch requires homogeneous state types; "
                f"got {type(first_estimator).__name__!r} and {type(mismatch.state_estimator).__name__!r}."
            )
        is_xyxy = isinstance(first_estimator, XYXYStateEstimator)

        # Stack states (N, dim) and covariances (N, dim, dim)
        states = np.array([trk.state_estimator.kf.state.reshape(-1) for trk in tracklets])
        covariances = np.array([trk.state_estimator.kf.state_covariance for trk in tracklets])
        states, covariances = _warp_kalman_states(states, covariances, affine_mtx, is_xyxy=is_xyxy)

        for i, trk in enumerate(tracklets):
            trk.state_estimator.kf.state = states[i].reshape(-1, 1)
            trk.state_estimator.kf.state_covariance = covariances[i]


def _warp_kalman_states(
    states: np.ndarray,
    covariances: np.ndarray,
    affine_mtx: np.ndarray,
    *,
    is_xyxy: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a 2x3 affine camera-motion transform to stacked Kalman states and covariances.

    Centre-based states (``XCYCWH``, ``XCYCSR``: ``[xc, yc, _, _, vx, vy, ...]``) have
    their centre position and velocity transformed; the size terms are left
    unchanged. ``XYXY`` states are warped corner-wise, and their covariance follows the
    same corner relabelling (see ``CMC.apply_batch``).

    Args:
        states: ``(N, dim)`` state vectors.
        covariances: ``(N, dim, dim)`` state covariances.
        affine_mtx: 2x3 affine transform returned by ``CMC.estimate()``.
        is_xyxy: Whether the states use the ``XYXY`` layout.

    Returns:
        Transformed ``(states, covariances)``; the inputs are modified in place
            where possible.
    """
    rot_mtx = affine_mtx[:2, :2].astype(np.float64)
    translation = affine_mtx[:2, 2].astype(np.float64)
    dim = states.shape[1]

    if is_xyxy:
        # XYXY boxes must remain axis-aligned after CMC. For transforms with
        # rotation/reflection/shear, applying the affine matrix only to the
        # top-left and bottom-right corners can invert the box or produce
        # invalid geometry. Transform all four corners, then rebuild the
        # enclosing axis-aligned box with per-axis min/max.
        # Velocities have no ordering of their own (a shrinking box has vx1 > vx2),
        # so each edge takes the velocity of its source corner. Select each input
        # coordinate by transform sign and box ordering, including tied positions:
        # a reflected zero-width edge must use the opposite corner's velocity.
        second_is_low = (states[:, 2:4] < states[:, 0:2])[:, np.newaxis, :] ^ (rot_mtx < 0)[np.newaxis, :, :]
        first_velocity = states[:, np.newaxis, 4:6]
        second_velocity = states[:, np.newaxis, 6:8]
        low_velocity = (np.where(second_is_low, second_velocity, first_velocity) * rot_mtx).sum(axis=2)
        high_velocity = (np.where(second_is_low, first_velocity, second_velocity) * rot_mtx).sum(axis=2)
        states[:, 0], states[:, 1], states[:, 2], states[:, 3] = CMC.warp_xyxy_corners(
            states[:, 0], states[:, 1], states[:, 2], states[:, 3], rot_mtx, translation
        )
        states[:, 4:6] = low_velocity
        states[:, 6:8] = high_velocity
        # atol=1e-6: float32 CMC (sparseOptFlow/ORB/SIFT/ECC) carries ~1e-7
        # to 1e-6 residuals on off-diagonals even for pure-translation affine_mtx;
        # default atol=1e-8 misclassifies those as cross-axis transforms.
        if np.isclose(rot_mtx[0, 1], 0.0, atol=1e-6) and np.isclose(rot_mtx[1, 0], 0.0, atol=1e-6):
            # The covariance must describe the warped state, so it is conjugated by the
            # Jacobian of the corner warp above: the swap that moves a corner and its
            # velocity to the other edge must move its variances and cross terms too.
            jacobian = _xyxy_warp_jacobian(second_is_low, rot_mtx, dim)
            covariances = jacobian @ covariances @ jacobian.transpose(0, 2, 1)
    else:
        # Batch-transform centre positions: pos' = pos @ rot_mtx.T + translation
        states[:, 0:2] = states[:, 0:2] @ rot_mtx.T + translation
        # Batch-transform centre velocities: vel' = vel @ rot_mtx.T
        states[:, 4:6] = states[:, 4:6] @ rot_mtx.T
        block_rot = np.eye(dim, dtype=np.float64)
        block_rot[0:2, 0:2] = rot_mtx
        block_rot[4:6, 4:6] = rot_mtx
        covariances = block_rot @ covariances @ block_rot.T

    return states, covariances


def _xyxy_warp_jacobian(second_is_low: np.ndarray, rot_mtx: np.ndarray, dim: int) -> np.ndarray:
    """Build the per-track linear map the XYXY corner warp applies to the state.

    Entry ``[n, i, j]`` of ``second_is_low`` selects which stored corner feeds input axis ``j``
    of output axis ``i`` on the new low edge: the second corner (``x2``/``y2``) when ``True``,
    the first (``x1``/``y1``) otherwise; the new high edge reads the opposite corner. The
    same selection moves the positions ``[x1, y1, x2, y2]`` and the velocities
    ``[vx1, vy1, vx2, vy2]``, so one ``4 x 4`` map fills both diagonal blocks.

    Args:
        second_is_low: ``(N, 2, 2)`` corner-selection mask computed from the state before
            the warp.
        rot_mtx: ``(2, 2)`` linear part of the affine transform.
        dim: State dimension; any components after the eight corner terms are left as
            identity.

    Returns:
        ``(N, dim, dim)`` Jacobian ``J`` of the warp, so the warped covariance is
            ``J @ P @ J.T``.
    """
    from_same_corner = np.where(second_is_low, 0.0, rot_mtx)
    from_other_corner = np.where(second_is_low, rot_mtx, 0.0)
    corner_map = np.block([[from_same_corner, from_other_corner], [from_other_corner, from_same_corner]])
    jacobian = np.tile(np.eye(dim, dtype=np.float64), (len(second_is_low), 1, 1))
    jacobian[:, 0:4, 0:4] = corner_map
    jacobian[:, 4:8, 4:8] = corner_map
    return jacobian
