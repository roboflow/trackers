---
description: Python API reference for SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, and McByte tracker classes in Roboflow Trackers. Complete method signatures, parameters, and usage examples.
---

# Trackers API

## SORT

::: trackers.core.sort.tracker.SORTTracker

## ByteTrack

::: trackers.core.bytetrack.tracker.ByteTrackTracker

## OC-SORT

::: trackers.core.ocsort.tracker.OCSORTTracker

## BoT-SORT

::: trackers.core.botsort.tracker.BoTSORTTracker

## C-BIoU

::: trackers.core.cbiou.tracker.CBIoUTracker

## McByte

::: trackers.core.mcbyte.tracker.McByteTracker

::: trackers.core.mcbyte.tracker.McByteMaskConfig

## Positions of hidden objects

`update()` returns only the detections you pass in. An object that is occluded, or that the detector missed, is not in that result. `tracker.tracked_objects` lists every confirmed track that is still alive, hidden ones included, with its Kalman-predicted box. All trackers have it.

The result has `xyxy` and `tracker_id`, but `class_id` and `confidence` are `None`. Annotators from `supervision` color by class by default and then raise `ValueError`, so create them with `color_lookup=sv.ColorLookup.TRACK`.

This example draws the hidden objects only, as thin boxes. A predicted box drifts away from the real object the longer it stays hidden, and the track is dropped after `lost_track_buffer`.

```python
import numpy as np
import supervision as sv

from trackers import ByteTrackTracker

tracker = ByteTrackTracker()
box_annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK, thickness=1)
label_annotator = sv.LabelAnnotator(color_lookup=sv.ColorLookup.TRACK)

frame = np.zeros((360, 640, 3), dtype=np.uint8)
person = sv.Detections(xyxy=np.array([[100.0, 100.0, 140.0, 200.0]]), confidence=np.array([0.9]))

# The detector sees the person in three frames, then misses them.
for detections in [person, person, person, sv.Detections.empty()]:
    tracked = tracker.update(detections)

    known = tracker.tracked_objects
    hidden = known[~np.isin(known.tracker_id, tracked.tracker_id)]

    annotated = box_annotator.annotate(frame.copy(), hidden)
    annotated = label_annotator.annotate(annotated, hidden, labels=[f"#{i} hidden" for i in hidden.tracker_id])

print(hidden.tracker_id)  # [0]
```

::: trackers.core.base.BaseTracker.tracked_objects

## IoU variants

`BaseIoU`, `IoU`, `GIoU`, `DIoU`, `CIoU` and `BIoU` are documented in the [API reference of the IoU variants guide](../guides/iou.md#api-reference). Pass an instance as `iou=` to a tracker. `CBIoUTracker` takes no `iou` argument.

## Utilities

::: trackers.utils.converters.xyxy_to_xcycsr

::: trackers.utils.converters.xcycsr_to_xyxy
