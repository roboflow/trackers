# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Exercise the installed EdgeTAM extra with real masks on CPU."""

import numpy as np
import supervision as sv

from trackers import McBytePlusPlusMaskConfig, McBytePlusPlusTracker


def main() -> None:
    """Check mask shape, dtype and ownership after two tracker updates."""
    tracker = McBytePlusPlusTracker(
        enable_cmc=True,
        enable_mask_manager=True,
        edgetam_config=McBytePlusPlusMaskConfig(device="cpu"),
    )
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    detections = sv.Detections(
        xyxy=np.array([[100, 80, 200, 300]], dtype=np.float32),
        confidence=np.array([0.9], dtype=np.float32),
    )
    for _ in range(2):
        tracker.update(detections=detections, frame=frame)
    mask_output = tracker.last_mask_output
    if mask_output is None or mask_output.masks is None:
        raise RuntimeError("EdgeTAM smoke test produced no mask output.")
    if mask_output.masks.shape != (1, *frame.shape[:2]) or mask_output.masks.dtype != np.bool_:
        raise RuntimeError("EdgeTAM smoke test expected one full-resolution boolean mask.")
    if mask_output.tracklet_mask_dict != {0: 0}:
        raise RuntimeError("EdgeTAM smoke test expected a mask owned by tracklet 0.")
    # A blank image may legitimately produce an all-false mask.
    print("EdgeTAM mask pipeline OK")


if __name__ == "__main__":
    main()
