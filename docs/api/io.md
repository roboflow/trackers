---
description: Python API reference for I/O utilities in Roboflow Trackers — video frame reading, MOT-format files, saved mask layers, and webcam/RTSP streams.
---

# I/O API

::: trackers.io.video.frames_from_source

## Mask archives

Use `from trackers import save_masks, load_masks` to save and restore independent mask layers without losing overlaps. Archives retain internal tracklet IDs and association-exclusion flags; use the tracker's internal-to-public identity mapping when recoloring finalized trajectories.

::: trackers.io.masks.save_masks

::: trackers.io.masks.load_masks
