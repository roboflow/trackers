---
title: Troubleshooting Object Tracking — Missing IDs, ID Switches, Lost Streams
description: Fix common problems with Roboflow Trackers, including tracker_id -1, ID switches, lost tracks, empty output, lost camera streams and NumPy matmul warnings.
---

# Troubleshooting

---

## Rows with `tracker_id` -1

`-1` means that the row has no confirmed track.

- **The track is new.** Most trackers wait for a few matched frames. See [When an ID first appears](track.md#when-an-id-first-appears).
- **The confidence is too low to start a track.** `track_activation_threshold` is 0.7 by default (0.25 for SORT). ByteTrack, BoT-SORT, C-BIoU and McByte never start a track below it, so an object that stays below 0.7 keeps `-1`. Lower the threshold, or use a stronger detector.
- **OC-SORT** has no activation threshold. It ignores detections below `high_conf_det_threshold` (0.6) and returns them with `-1`.
- **A low-confidence box matched no track.** See [Detector threshold](detection-quality.md#detector-threshold).

```python
from trackers import ByteTrackTracker

tracker = ByteTrackTracker(track_activation_threshold=0.5)
```

```bash
trackers track --source source.mp4 --tracker.track_activation_threshold 0.5 --output.video output.mp4
```

A lower value also lets more false positives become tracks.

---

## ID switches

One object gets a new ID, or two objects exchange IDs.

- Check detection first. Missed and jumping boxes cause most breaks; see [Detection Quality Matters](detection-quality.md).
- Objects hidden for longer than the buffer come back with a new ID. See [Lost tracks](#lost-tracks).
- For a moving camera, use BoT-SORT or McByte, which compensate camera motion, and pass `frame` to `update()`.
- For fast or irregular motion, try [C-BIoU](../trackers/cbiou.md) or [OC-SORT](../trackers/ocsort.md).
- For similar paths of different-looking objects, try BoT-SORT with [ReID](reid.md).
- Matching ignores the class. See [Several classes](track.md#several-classes).
- With annotated data, [tune the parameters](tune.md).

---

## Lost tracks

A track without a matching detection is removed after `lost_track_buffer` frames, counted at 30 FPS. The tracker scales it by `frame_rate`: the default of 30 keeps a track for 30 frames at 30 FPS and 60 frames at 60 FPS, about one second.

```python
from trackers import ByteTrackTracker

tracker = ByteTrackTracker(lost_track_buffer=90, frame_rate=25.0)
```

A larger buffer survives longer occlusions, but it can give an old ID to a new object. If you skip frames or frames arrive at irregular times, pass [`timestamp`](dynamic-frame-rate.md) to `update()`.

---

## Empty output

- The detector found nothing. Print `len(detections)` before `update()`.
- A filter removed everything: `--filters.classes`, `--filters.track_ids` or `--detection.confidence`.
- BoT-SORT, C-BIoU and McByte leave out detections with confidence 0.1 or lower.
- You filtered `tracker_id != -1` and no track is confirmed yet. See [Rows with `tracker_id` -1](#rows-with-tracker_id-1).
- The CLI printed `No output was requested`: add `--output.video`, `--output.mot_results` or `--display`.

---

## Lost camera streams

`trackers track` does not reconnect. When a webcam or network stream stops sending frames, it keeps the output written so far, prints an error and exits with code 1. Other errors also use code 1. `frames_from_source` ends its loop without an error. To reconnect, write the loop in Python and keep the same tracker.

This example uses the `inference` package for detection (`pip install inference`).

```python
import time

import cv2

import supervision as sv
from inference import get_model
from trackers import ByteTrackTracker

url = "rtsp://camera.local/stream"
model = get_model("rfdetr-nano")
tracker = ByteTrackTracker(frame_rate=30.0)  # the frame rate of your camera
max_failures = 5
failures = 0

while failures < max_failures:
    capture = cv2.VideoCapture(url)
    while True:
        ret, frame = capture.read()
        if not ret:
            break
        failures = 0
        detections = sv.Detections.from_inference(model.infer(frame)[0])
        tracked = tracker.update(detections, timestamp=time.monotonic())
    capture.release()
    failures += 1
    time.sleep(2.0)
```

The loop stops after five dropped or failed connections in a row; each received frame resets the count. Because of `timestamp`, tracks that are older than the buffer after a long gap are removed, and new objects get new IDs. After a short gap, tracks can continue with the same ID.

---

## NumPy `matmul` warnings

On some Macs you can see warnings such as `RuntimeWarning: divide by zero encountered in matmul` (also `overflow` and `invalid value`) from `trackers/utils/kalman_filter.py`. They were reproduced with NumPy 2.2.6 and Apple Accelerate, also for plain matrix products without any tracker code, where the results were correct. This points to the NumPy build, not to a tracking error. Other machines were not tested.

To hide only these warnings, and only when they come from `trackers`:

```python
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*encountered in matmul",
    category=RuntimeWarning,
    module=r"trackers\.",
)
```

Do not turn off all warnings. If boxes are wrong or not finite, [open an issue](https://github.com/roboflow/trackers/issues) with your NumPy version.
