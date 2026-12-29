# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

from typing import TYPE_CHECKING

from trackers.annotators.trace import MotionAwareTraceAnnotator
from trackers.core.botsort.tracker import BoTSORTTracker
from trackers.core.bytetrack.tracker import ByteTrackTracker
from trackers.core.cbiou.tracker import CBIoUTracker
from trackers.core.mcbyte.tracker import McByteMaskConfig, McByteTracker
from trackers.core.ocsort.tracker import OCSORTTracker
from trackers.core.sort.tracker import SORTTracker
from trackers.datasets.download import download_dataset
from trackers.datasets.manifest import Dataset, DatasetAsset, DatasetSplit
from trackers.io.mot import load_mot_file
from trackers.io.video import frames_from_source
from trackers.motion.estimator import MotionEstimator
from trackers.motion.transformation import (
    CoordinatesTransformation,
    HomographyTransformation,
    IdentityTransformation,
)
from trackers.reid import (
    DEFAULT_FRAME_GAP_BANDS,
    AppearanceDistances,
    FeatureBank,
    ReIDConfig,
    ReIDEncoder,
    ThresholdLines,
    appearance_similarity,
    extract_detection_embeddings,
    extract_ground_truth_embeddings,
    plot_appearance_distances,
    plot_frame_gap_sweep,
    roc_auc,
    sample_appearance_distances,
    sweep_frame_gap,
)
from trackers.utils.cmc import CMC, CMCConfig, CMCMethod, CMCTMethod
from trackers.utils.converters import xcycsr_to_xyxy, xyxy_to_xcycsr
from trackers.utils.iou import BaseIoU, BIoU, CIoU, DIoU, GIoU, IoU

if TYPE_CHECKING:
    # Type checkers must not see `__getattr__`: they would then accept any name on the package.
    __version__: str
else:

    def __getattr__(name: str) -> str:
        """Read ``__version__`` from the installed package on first use, as ``trackers --version`` does.

        A lookup at import time would cost every import, and fail in a source tree that is not installed.
        """
        if name == "__version__":
            from importlib.metadata import version

            return version("trackers")
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CMC",
    "DEFAULT_FRAME_GAP_BANDS",
    "AppearanceDistances",
    "BIoU",
    "BaseIoU",
    "BoTSORTTracker",
    "ByteTrackTracker",
    "CBIoUTracker",
    "CIoU",
    "CMCConfig",
    "CMCMethod",
    "CMCTMethod",
    "CoordinatesTransformation",
    "DIoU",
    "Dataset",
    "DatasetAsset",
    "DatasetSplit",
    "FeatureBank",
    "GIoU",
    "HomographyTransformation",
    "IdentityTransformation",
    "IoU",
    "McByteMaskConfig",
    "McByteTracker",
    "MotionAwareTraceAnnotator",
    "MotionEstimator",
    "OCSORTTracker",
    "ReIDConfig",
    "ReIDEncoder",
    "SORTTracker",
    "ThresholdLines",
    "appearance_similarity",
    "download_dataset",
    "extract_detection_embeddings",
    "extract_ground_truth_embeddings",
    "frames_from_source",
    "load_mot_file",
    "plot_appearance_distances",
    "plot_frame_gap_sweep",
    "roc_auc",
    "sample_appearance_distances",
    "sweep_frame_gap",
    "xcycsr_to_xyxy",
    "xyxy_to_xcycsr",
]
