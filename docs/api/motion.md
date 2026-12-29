---
description: Python API reference for MotionEstimator and motion compensation utilities in Roboflow Trackers — optical flow and homography-based camera motion correction.
---

# Motion API

## MotionEstimator

::: trackers.motion.estimator.MotionEstimator

## Trails on a moving camera

With a moving camera, an ordinary trail mixes camera motion with object motion. `MotionEstimator` measures the camera motion of each frame. `MotionAwareTraceAnnotator` uses it to store trail points relative to the scene, and draws them where that part of the scene is now. The `--show.trajectories` option of `trackers track` draws ordinary trails, so use this Python route for moving cameras.

```python
import cv2
import supervision as sv
from rfdetr import RFDETRMedium

from trackers import ByteTrackTracker, MotionAwareTraceAnnotator, MotionEstimator

model = RFDETRMedium()
tracker = ByteTrackTracker()
motion_estimator = MotionEstimator()
box_annotator = sv.BoxAnnotator(color_lookup=sv.ColorLookup.TRACK)
trace_annotator = MotionAwareTraceAnnotator(trace_length=60)

video_capture = cv2.VideoCapture("<SOURCE_VIDEO_PATH>")
if not video_capture.isOpened():
    raise RuntimeError("Failed to open video source")

while True:
    success, frame_bgr = video_capture.read()
    if not success:
        break

    # Estimate the motion before you draw on the frame.
    coord_transform = motion_estimator.update(frame_bgr)

    detections = model.predict(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    detections = tracker.update(detections)

    annotated_frame = box_annotator.annotate(frame_bgr, detections)
    annotated_frame = trace_annotator.annotate(annotated_frame, detections, coord_transform=coord_transform)

    cv2.imshow("Trails", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
```

The annotator keeps a trail while its ID is missing from at most `maximum_unseen_frames` calls of `annotate()` in a row (default 300), then forgets it. `None` keeps every trail. `clear_tracker(tracker_id)` removes one trail. Before you start a new video, call `reset()` on the annotator, the motion estimator and the tracker.

## MotionAwareTraceAnnotator

::: trackers.annotators.trace.MotionAwareTraceAnnotator

## CoordinatesTransformation

::: trackers.motion.transformation.CoordinatesTransformation

## IdentityTransformation

::: trackers.motion.transformation.IdentityTransformation

## HomographyTransformation

::: trackers.motion.transformation.HomographyTransformation

## Camera motion compensation

`BoTSORTTracker`, `McByteTracker` and `OCSORTTracker` use `CMC` internally to move their tracks by the camera motion between two frames. `CMC.estimate()` returns the 2x3 matrix that [`BoTSORTTracker.update(cmc_transform=...)`](../trackers/botsort.md#precomputed-camera-motion) accepts. `MotionEstimator` above returns a different kind of transform, which `cmc_transform` does not accept. `CMCTMethod` is an old alias of `CMCMethod`.

::: trackers.utils.cmc.CMC

::: trackers.utils.cmc.CMCConfig

::: trackers.utils.cmc.CMCMethod
