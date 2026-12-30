---
title: Track Objects in Video — Python API & CLI Guide
description: Learn how to run multi-object tracking on video with Roboflow Trackers. Combine any detection model with SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, or McByte to maintain consistent object IDs across frames.
---

# Track Objects

Combine object detection with multi-object tracking to follow objects through video sequences, maintaining consistent IDs even through occlusions and fast motion.

**What you'll learn:**

- Run tracking from the command line with a single command
- Configure detection models and tracking algorithms
- Visualize results with bounding boxes, IDs, and trajectories
- Build custom tracking pipelines in Python

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/track-objects-page-poster.webp" aria-label="Trackers object tracking demo">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/track-objects-page.mp4" type="video/mp4">
</video>

---

## Install

Use the base install for tracking with your own detector. The `detection` extra adds `inference-models` for built-in detection.

```text
pip install trackers
```

```text
pip install "trackers[detection]"
```

For more options, see the [install guide](install.md).

---

[![Watch: Building Real-Time Multi-Object Tracking with RF-DETR and Trackers](https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/roboflow-piotr-rf-detr-trackers-v1b-callout.png)](https://www.youtube.com/watch?v=u0k2dTZ0vfs)

---

## Quickstart

Read frames from video files, webcams, RTSP streams, or image directories. Each frame flows through detection to find objects, then through tracking to assign IDs.

=== "CLI"

    Track objects with one command. Uses RF-DETR Nano and ByteTrack by default.

    ```text
    trackers track --source source.mp4 --output.video output.mp4
    ```

=== "Python"

    While `trackers` focuses on ID assignment, this example uses the `inference` package for detection and `supervision` for format conversion to demonstrate end-to-end usage. The Python examples on this page need `inference`; install it separately with `pip install inference` (it is not part of the base `trackers` install or any of its extras).

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-nano")
    tracker = ByteTrackTracker()

    cap = cv2.VideoCapture("source.mp4")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.infer(frame)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections)
    ```

---

## CLI Command Builder

Choose a model, a tracker and an output, then copy the `trackers track` command. The builder covers the most common options, and each tracker starts from its own default values. The built-in models need the [`detection` extra](install.md#detection), and ReID needs the [`reid` extra](install.md#reid-bot-sort-appearance). McByte runs here without its mask pipeline; see the [McByte page](../trackers/mcbyte.md) to turn it on. All arguments are in the [CLI reference](#cli-reference) below.

<div id="command-builder-widget"></div>

---

## Trackers

Trackers assign stable IDs to detections across frames, maintaining object identity through motion and occlusion.

=== "CLI"

    Select a tracker with `--tracker` and tune its behavior with `--tracker.*` arguments.

    ```text
    trackers track \
        --source source.mp4 \
        --tracker bytetrack \
        --tracker.lost_track_buffer 60 \
        --tracker.min_consecutive_frames 5 \
        --output.video output.mp4
    ```

    CLI parameter names abbreviate the standard leading token: `minimum_` becomes `min_` and `maximum_` becomes `max_`. Domain words such as `threshold` stay spelled out, and the Python constructor names are unchanged.

=== "Python"

    Customize the tracker by passing parameters to the constructor, then call `update()` each frame and `reset()` between videos.

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-nano")
    tracker = ByteTrackTracker(
        lost_track_buffer=60,
        minimum_consecutive_frames=5,
    )

    cap = cv2.VideoCapture("source.mp4")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.infer(frame)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections)
    ```

### When an ID first appears

All six trackers share one `update()` call, but they do not show a new ID at the same time. An output row has `tracker_id == -1` until its track is confirmed. With default settings, and an object detected with high confidence in every frame:

| Tracker                  | Object in the first frame | Object that appears later                               | After one missed frame                                     |
| ------------------------ | ------------------------- | ------------------------------------------------------- | ---------------------------------------------------------- |
| SORT                     | ID on its 3rd frame       | ID on its 3rd frame                                     | Same ID at once                                            |
| ByteTrack                | ID on its 2nd frame       | ID on its 2nd frame                                     | Same ID at once                                            |
| OC-SORT                  | ID on its 2nd frame       | ID on its 4th frame (2nd if it appears on frame 2 or 3) | `-1` for two matched frames, then the same ID on the third |
| BoT-SORT, C-BIoU, McByte | ID on its 1st frame       | ID on its 2nd frame                                     | Same ID at once                                            |

The last column is for an object that already had its ID, after the first few frames of the video. McByte was measured with its mask pipeline off. Filter out `-1` rows before you count or store IDs: `tracked = tracked[tracked.tracker_id != -1]`.

---

## Detectors

Trackers don't detect objects—they link detections across frames. A detection or segmentation model provides per-frame bounding boxes or masks that the tracker uses to assign and maintain IDs.

=== "CLI"

    Configure detection with `--detection.*` arguments. Filter by confidence and class before tracking.

    ```text
    trackers track \
        --source source.mp4 \
        --detection.model rfdetr-medium \
        --detection.confidence 0.3 \
        --detection.device cuda \
        --filters.classes "[person,car]" \
        --output.video output.mp4
    ```

    Quote list values. Without quotes, zsh (the default shell on macOS) reads `[...]` as a file pattern and stops with `no matches found`.

=== "Python"

    Trackers are modular—combine any detection library with any tracker. This example uses `inference` with RF-DETR.

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-nano")
    tracker = ByteTrackTracker()

    cap = cv2.VideoCapture("source.mp4")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.infer(frame, confidence=0.3)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections)
    ```

---

## Visualization

Visualization renders tracking results for debugging, demos, and qualitative evaluation.

=== "CLI"

    Enable display and annotation options to see results in real time or in saved video.

    ```text
    trackers track \
        --source source.mp4 \
        --display \
        --show.labels \
        --show.confidence \
        --show.trajectories
    ```

=== "Python"

    Use `supervision` annotators to draw results on frames before saving or displaying.

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-nano")
    tracker = ByteTrackTracker()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    cap = cv2.VideoCapture("source.mp4")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.infer(frame)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections)

        frame = box_annotator.annotate(frame, detections)
        frame = label_annotator.annotate(frame, detections)
    ```

---

## Source

`trackers` accepts video files, webcams, RTSP streams, and directories of images as input sources.

=== "CLI"

    Pass videos, webcams, streams, or image directories as input.

    ```text
    trackers track --source source.mp4 --output.video output.mp4
    ```

    For a webcam, pass its device number and open a preview window:

    ```text
    trackers track --source 0 --display
    ```

    The CLI reads the frame rate from local video files. Webcams, network streams (also video files at an `http://` URL) and image folders are processed as 30 FPS, both by the tracker and in the output video. `--tracker.frame_rate` changes the tracker value only. The CLI has no timestamp option; for irregular or dropped frames, use Python and pass `timestamp` to `update()`, as in [Dynamic frame rate](#variable-frame-rate).

=== "Python"

    Use `opencv-python`'s `VideoCapture` to read frames from files, webcams, or streams.

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-nano")
    tracker = ByteTrackTracker()

    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.infer(frame)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections)
    ```

---

## Output

Save tracking results as annotated video files or display them in real time.

=== "CLI"

    Specify an output path to save annotated video.

    ```text
    trackers track --source source.mp4 --output.video output.mp4 --output.overwrite
    ```

=== "Python"

    Use `opencv-python`'s `VideoWriter` to save annotated frames with full control over codec and frame rate.

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-nano")
    tracker = ByteTrackTracker()
    box_annotator = sv.BoxAnnotator()

    cap = cv2.VideoCapture("source.mp4")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter("output.mp4", fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        result = model.infer(frame)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections)

        frame = box_annotator.annotate(frame, detections)
        out.write(frame)

    cap.release()
    out.release()
    ```

### MOT results and track IDs

`--output.mot_results` writes one line per confirmed track and frame: `frame,id,x,y,width,height,confidence,-1,-1,-1`. The three trailing `-1` values are standard MOT placeholders.

- A detection without a confirmed track has the ID `-1` in Python and is not written to the file. A track is therefore missing from the frames before it got its ID; see [When an ID first appears](#when-an-id-first-appears).
- Track IDs start at `0`. MOT ground truth usually starts at `1`. Matching in `trackers eval` does not depend on the numbers, but some tools require positive IDs.

This command shifts the IDs to start at `1`:

```bash
awk 'BEGIN { FS = OFS = "," } { $2 += 1; print }' results.txt > results_1based.txt
```

---

## Detection Data

`update()` returns rows of the input `sv.Detections` with `tracker_id` added. Rows can come back in a different order, and with default settings BoT-SORT, C-BIoU and McByte leave out detections with confidence of `0.1` or lower.

Each returned row keeps its per-detection fields: `class_id`, `mask`, and `data` entries such as `class_name` from a connector or values you add yourself. Frame-level `metadata` is kept as well. A result with no rows keeps the same fields, so the same code works on frames without detections.

To find the input detection behind each output row, store its position before tracking. Unlike the loop above, which overwrites `detections` with the tracker output, keep the input under its own name. `sv`, `tracker` and `result` come from that loop:

```python
import numpy as np

detections = sv.Detections.from_inference(result)
detections.data["input_index"] = np.arange(len(detections))
tracked = tracker.update(detections)

tracked.data["input_index"]  # position in `detections` of each output row
```

The index refers to the input of that call only; `tracker_id` is what follows an object across frames.

---

## Several classes

None of the six trackers looks at `class_id` when it matches detections to tracks. If a car is detected where a person was in the previous frames, the car can take over the person's ID.

If an ID must stay with one class, use one tracker per class. Create all trackers before the loop and update each one on every frame, also when it has no detections, so that lost tracks expire. Each tracker numbers its tracks from `0`, so the key of an object is the pair (class, ID), not the ID alone.

```python
import cv2

import supervision as sv
from inference import get_model
from trackers import ByteTrackTracker

model = get_model("rfdetr-nano")
class_ids = [0, 2]  # use the class_id values that your model returns
trackers_by_class = {class_id: ByteTrackTracker() for class_id in class_ids}
seen = set()

cap = cv2.VideoCapture("source.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    result = model.infer(frame)[0]
    detections = sv.Detections.from_inference(result)

    for class_id, tracker in trackers_by_class.items():
        tracked = tracker.update(detections[detections.class_id == class_id])
        tracked = tracked[tracked.tracker_id != -1]
        seen.update((class_id, int(tracker_id)) for tracker_id in tracked.tracker_id)

cap.release()
print(sorted(seen))  # one (class_id, tracker_id) pair per track
```

Tools that key on `tracker_id` alone, such as `sv.LineZone`, need one instance per class as well.

---

## Next steps

- [Count objects](counting.md): unique IDs, lines, zones and several cameras.
- [Troubleshooting](troubleshooting.md): `-1` IDs, ID switches, lost tracks, empty output and lost streams.

---

## Dynamic frame rate {#variable-frame-rate}

By default, each `update()` assumes one frame at a steady rate. If your pipeline skips frames or has irregular timing, pass an optional monotonic **`timestamp`** (seconds) to `tracker.update()` so Kalman prediction and lost-track pruning match the real gap. Omit `timestamp` to keep fixed-rate behaviour.

See the [Dynamic Frame Rate guide](dynamic-frame-rate.md) for when to enable it, `frame_step` semantics, edge cases, and a Python example.

---

## Moving from `sv.ByteTrack`

`sv.ByteTrack` was removed in `supervision` 0.31.0. Use `ByteTrackTracker` and call `update()` instead of `update_with_detections()`:

```python
import supervision as sv
from trackers import ByteTrackTracker

tracker = ByteTrackTracker()  # was: sv.ByteTrack()
detections = sv.Detections.from_inference(result)
tracked = tracker.update(detections)  # was: tracker.update_with_detections(detections)
tracked = tracked[tracked.tracker_id != -1]  # sv.ByteTrack returned only rows with an ID
```

The defaults differ, so results differ. The old values below are from `supervision` 0.30.0.

| `sv.ByteTrack` (default)            | `ByteTrackTracker` (default)       | What changes                                                                                                                          |
| ----------------------------------- | ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `track_activation_threshold` (0.25) | `track_activation_threshold` (0.7) | A new track needs higher confidence. The old tracker required this value plus 0.1.                                                    |
| `track_activation_threshold` (0.25) | `high_conf_det_threshold` (0.6)    | The split between the first and the second matching stage now has its own parameter.                                                  |
| `minimum_matching_threshold` (0.8)  | `minimum_iou_threshold` (0.1)      | Not the same quantity: the old value is a maximum distance that includes confidence, the new one a minimum IoU. Do not copy it.       |
| `minimum_consecutive_frames` (1)    | `minimum_consecutive_frames` (2)   | A track that starts on the first frame now gets its ID on its 2nd frame, not at once. Later tracks get it on their 2nd frame in both. |
| `lost_track_buffer` (30)            | `lost_track_buffer` (30)           | Both scale it by `frame_rate`. A fraction is now rounded up, not down: 3 at 15 FPS gives 2 frames, not 1.                             |
| `frame_rate` (30)                   | `frame_rate` (30.0)                | No change.                                                                                                                            |

Track IDs started at `1` in `sv.ByteTrack` and start at `0` here. A new track needs a detection that is not below `track_activation_threshold` (0.7) or `high_conf_det_threshold` (0.6). If your detector rarely reports 0.7 or more, lower `track_activation_threshold`, and for values below 0.6 lower `high_conf_det_threshold` too.

---

## CLI Reference

The arguments of the `trackers track` command. `--tracker.*` flags are generated from the tracker registry. Run `trackers track --help` for the list in your installed version.

Most `--tracker.*` flags default to `null` on the CLI — leaving a flag unset means the selected tracker's own default value is used, and that value differs per algorithm. See the [tracker API reference](../api/trackers.md) for actual constructor defaults and the individual [SORT](../trackers/sort.md), [ByteTrack](../trackers/bytetrack.md), [OC-SORT](../trackers/ocsort.md), [BoT-SORT](../trackers/botsort.md), [C-BIoU](../trackers/cbiou.md), and [McByte](../trackers/mcbyte.md) pages for parameter guidance. A `--tracker.*` flag that the selected tracker does not accept prints a warning and is ignored.

### Options by tracker

| `--tracker.` option                                                                  | SORT | ByteTrack | OC-SORT | BoT-SORT | C-BIoU | McByte |
| ------------------------------------------------------------------------------------ | :--: | :-------: | :-----: | :------: | :----: | :----: |
| `lost_track_buffer`, `min_consecutive_frames`, `frame_rate`, `state_estimator_class` | yes  |    yes    |   yes   |   yes    |  yes   |  yes   |
| `track_activation_threshold`                                                         | yes  |    yes    |         |   yes    |  yes   |  yes   |
| `high_conf_det_threshold`                                                            |      |    yes    |   yes   |   yes    |  yes   |  yes   |
| `min_iou_threshold`                                                                  | yes  |    yes    |   yes   |          |        |        |
| `min_iou_threshold_{first,second,unconfirmed}_assoc`                                 |      |           |         |   yes    |  yes   |  yes   |
| `instant_first_frame_activation`                                                     |      |           |         |   yes    |  yes   |  yes   |
| `iou_variant`                                                                        | yes  |    yes    |   yes   |   yes    |        |  yes   |
| `enable_cmc`, `cmc_method`, `cmc_downscale`                                          |      |           |   yes   |   yes    |        |  yes   |
| `direction_consistency_weight`, `delta_t`                                            |      |           |   yes   |          |        |        |
| `buffer_ratio_first`, `buffer_ratio_second`                                          |      |           |         |          |  yes   |        |
| `reid_config.*` (with `--reid.*`)                                                    |      |           |         |   yes    |        |        |
| `enable_mask_manager`, `mask.*`, mask matching options                               |      |           |         |          |        |  yes   |

### All arguments

<table>
  <colgroup>
    <col style="width: 40%">
    <col style="width: 40%">
    <col style="width: 20%">
  </colgroup>
  <thead>
    <tr>
      <th>Argument</th>
      <th>Description</th>
      <th>Default</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>--config</code></td>
      <td>Path to a configuration file with the same settings as the flags.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--print_config</code></td>
      <td>Print the configuration after all other arguments are applied, then exit.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--source</code></td>
      <td>Input source. Accepts file paths (<code>.mp4</code>, <code>.avi</code>), device indices (<code>0</code>, <code>1</code>), stream URLs (such as <code>rtsp://</code>, <code>rtmp://</code>, <code>udp://</code> or <code>http://</code>), or image directories. A source that cannot be opened prints <code>Error: ...</code> and exits with code 1. A webcam or network stream that stops sending frames is reported as lost: output written so far is kept, and the command exits with code 1. It does not reconnect. A network source that reports its number of frames, such as a video file at an <code>http://</code> or <code>https://</code> URL, is not reported as lost. If it ends early, the command prints a warning with the received and reported number of frames and exits with code 0.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--output.video</code></td>
      <td>Path for output video. If a directory is given, saves as <code>output.mp4</code> inside it. A path equal to an input, to an image in the <code>--source</code> folder or to <code>--output.mot_results</code> is an error. A run without <code>--output.video</code>, <code>--output.mot_results</code> or <code>--display</code> prints a warning, because its results are neither saved nor shown.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--output.overwrite</code></td>
      <td>Allow overwriting existing output files. Without this flag, an existing file prints <code>Error: ...</code> and the command exits with code 1.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--output.mot_results</code></td>
      <td>Path to write MOT-format predictions. Only confirmed tracks (IDs starting at 0) are written. Boxes without an assigned ID are omitted. A path equal to an input, to an image in the <code>--source</code> folder or to <code>--output.video</code> is an error.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--detection.model</code></td>
      <td>Model identifier. Pretrained: <code>rfdetr-nano</code>, <code>rfdetr-small</code>, <code>rfdetr-medium</code>, <code>rfdetr-large</code>. Segmentation: <code>rfdetr-seg-*</code>.</td>
      <td><code>rfdetr-nano</code></td>
    </tr>
    <tr>
      <td><code>--detection.confidence</code></td>
      <td>Minimum confidence threshold. Lower values increase recall but may add noise. Rows from <code>--detection.mot_file</code> are filtered only when you set this option.</td>
      <td><code>0.5</code> for a model, all rows for a MOT file</td>
    </tr>
    <tr>
      <td><code>--detection.device</code></td>
      <td>Compute device. Options: <code>auto</code>, <code>cpu</code>, <code>cuda</code>, <code>cuda:0</code>, <code>mps</code>.</td>
      <td><code>auto</code></td>
    </tr>
    <tr>
      <td><code>--detection.api_key</code></td>
      <td>Roboflow API key for custom hosted models.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--detection.mot_file</code></td>
      <td>Path to a pre-computed MOT-format detector-output file. It cannot be combined with <code>--detection.model</code>: passing both exits with an error. A missing, unreadable or invalid file prints <code>Error: ...</code> and exits with code 1.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--filters.classes</code></td>
      <td>List of class names or IDs to track. Example: <code>"[person,car]"</code>, <code>"[0,2]"</code>, or the mixed <code>"[person,2]"</code>. Keep the quotes: zsh needs them. With <code>--detection.mot_file</code>, only numeric IDs work. Unknown names are skipped with a warning. Numeric IDs are not checked against the class list of the model: an unknown ID gives no warning, and if no detection has a listed ID, every detection is removed. If no entry is valid, the command prints <code>Error: ...</code> and exits with code 1.</td>
      <td>all</td>
    </tr>
    <tr>
      <td><code>--filters.track_ids</code></td>
      <td>List of track IDs to keep in the output. Example: <code>"[1,3,5]"</code>. Entries that are not numbers are skipped with a warning. If no entry is valid, the command prints <code>Error: ...</code> and exits with code 1.</td>
      <td>all</td>
    </tr>
    <tr>
      <td><code>--tracker</code></td>
      <td>Tracking algorithm. Options: <code>bytetrack</code>, <code>sort</code>, <code>ocsort</code>, <code>botsort</code>, <code>cbiou</code>, <code>mcbyte</code>.</td>
      <td><code>bytetrack</code></td>
    </tr>
    <tr>
      <td><code>--tracker.frame_rate</code></td>
      <td>Video frame rate used to scale the lost track buffer to time-like behavior. Must be positive. When unset and the source is a video with a readable FPS, that FPS is used instead of the tracker's own default; sources with no FPS to read (webcam, stream, image directory, or a <code>--detection.mot_file</code>-only run) still fall back to the tracker default.</td>
      <td><code>null</code> (source FPS if readable, else tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.lost_track_buffer</code></td>
      <td>Frames to retain a track without detections. Higher values improve occlusion handling but risk ID drift.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.track_activation_threshold</code></td>
      <td>Minimum confidence to start a new track. Lower values catch more objects but increase false positives. Not used by OC-SORT.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_consecutive_frames</code></td>
      <td>Successful matched detections required before a track is confirmed. Whether a miss resets this count depends on the selected tracker.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_iou_threshold</code></td>
      <td>Minimum IoU overlap to match a detection to an existing track. Higher values require tighter alignment.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_iou_threshold_first_assoc</code></td>
      <td>Minimum score-fused geometric similarity for first-pass association. BoT-SORT and McByte use IoU; C-BIoU uses buffered IoU. McByte may further condition association with masks.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_iou_threshold_second_assoc</code></td>
      <td>Minimum geometric similarity for second-pass association without detection-score fusion. BoT-SORT and McByte use IoU; C-BIoU uses buffered IoU. McByte may further condition association with masks.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_iou_threshold_unconfirmed_assoc</code></td>
      <td>Minimum score-fused geometric similarity for matching unconfirmed tracks to remaining high-confidence detections. BoT-SORT and McByte use IoU; C-BIoU uses buffered IoU. McByte may further condition association with masks.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.high_conf_det_threshold</code></td>
      <td>Confidence threshold splitting detections into high- and low-confidence sets for two-stage association.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.direction_consistency_weight</code></td>
      <td>Weight for direction consistency in the association cost. Higher values prioritize angle alignment between motion and association direction. <code>ocsort</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.delta_t</code></td>
      <td>Number of past frames used for velocity estimation. Higher values give more stable direction estimates during occlusion. <code>ocsort</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.iou_variant</code></td>
      <td>IoU similarity metric for data association. Options: <code>iou</code>, <code>giou</code>, <code>diou</code>, <code>ciou</code>, <code>biou</code>. Applies to trackers with an <code>iou</code> parameter; <code>cbiou</code> uses its own buffered IoU, warns and ignores it.</td>
      <td><code>iou</code></td>
    </tr>
    <tr>
      <td><code>--tracker.enable_cmc</code></td>
      <td>Camera motion compensation toggle. <code>botsort</code>, <code>mcbyte</code> and <code>ocsort</code> (off by default for <code>ocsort</code>).</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.cmc_method</code></td>
      <td>CMC method. Options: <code>orb</code>, <code>sift</code>, <code>sparseOptFlow</code>, <code>ecc</code>. <code>botsort</code>, <code>mcbyte</code> and <code>ocsort</code>.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.cmc_downscale</code></td>
      <td>Downscale factor used inside CMC for speed/robustness. <code>botsort</code>, <code>mcbyte</code> and <code>ocsort</code>.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.instant_first_frame_activation</code></td>
      <td>If <code>true</code>, tracks spawned on the very first frame receive a real track ID immediately. If <code>false</code>, they start unconfirmed (<code>-1</code>) and must survive <code>min_consecutive_frames</code> like any other track.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.state_estimator_class</code></td>
      <td>State estimator used by newly created tracks, given as a dotted class path (e.g. <code>trackers.utils.state_representations.XCYCWHStateEstimator</code>).</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.buffer_ratio_first</code></td>
      <td>Box buffer scale for the first association pass. <code>cbiou</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.buffer_ratio_second</code></td>
      <td>Box buffer scale for the second association pass. <code>cbiou</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--reid.enable</code>, <code>--reid.no_enable</code></td>
      <td>Turn appearance association on or off. Setting a non-default <code>--reid.model</code>, <code>--reid.architecture</code> or <code>--reid.device</code> also turns it on. <code>--reid.no_enable</code> wins over a device or architecture setting, and cannot be combined with <code>--reid.model</code>. <code>botsort</code> only, needs <code>--source</code> and the <a href="../install/#reid-bot-sort-appearance"><code>reid</code> extra</a>.</td>
      <td><code>null</code></td>
    </tr>
    <tr>
      <td><code>--reid.model</code></td>
      <td>Checkpoint: a model alias, an <code>hf://</code> or <code>http(s)://</code> URL, or a local path. See the <a href="../reid/">ReID guide</a>.</td>
      <td><code>null</code> (<code>fastreid_mot17_sbs50</code> when ReID is on)</td>
    </tr>
    <tr>
      <td><code>--reid.device</code></td>
      <td>ReID compute device: <code>auto</code>, <code>cpu</code>, <code>cuda</code>, <code>mps</code>.</td>
      <td><code>auto</code></td>
    </tr>
    <tr>
      <td><code>--reid.architecture</code></td>
      <td>Network architecture for a bare <code>.pth</code> or <code>.safetensors</code> weights file, for example <code>osnet_x1_0</code>. Needs <code>--reid.model</code>.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--tracker.reid_config.*</code></td>
      <td>Appearance matching and fusion settings. Run <code>trackers track --tracker.reid_config.help</code>. <code>botsort</code> only, with ReID on.</td>
      <td>tracker default</td>
    </tr>
    <tr>
      <td><code>--tracker.enable_mask_manager</code></td>
      <td>Enable McByte's SAM + Cutie mask pipeline. <code>mcbyte</code> only; see <code>--tracker.mask.*</code> below.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--tracker.mask.*</code></td>
      <td>Backend settings for the mcbyte mask pipeline — SAM/Cutie device and checkpoints. Run <code>trackers track --tracker.mask.help</code> for the full sub-option list.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--tracker.min_mask_average_confidence</code></td>
      <td>Minimum average confidence of a mask before it can influence matching. <code>mcbyte</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_mask_coverage</code></td>
      <td>Minimum share of the visible track mask that must be inside a detection box. <code>mcbyte</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_mask_fill_ratio</code></td>
      <td>Minimum share of a detection box that the track mask must fill. <code>mcbyte</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.enable_isolated_mask_matching</code></td>
      <td>Let mask evidence match an isolated candidate with low similarity. <code>mcbyte</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_mask_creation_frames</code></td>
      <td>Frames before a mask is created for a track. <code>mcbyte</code> only.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--display</code></td>
      <td>Opens a live preview window. Press <code>q</code> or <code>ESC</code> to quit.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--show.boxes</code></td>
      <td>Draw bounding boxes around tracked objects.</td>
      <td><code>true</code></td>
    </tr>
    <tr>
      <td><code>--show.masks</code></td>
      <td>Draw segmentation masks. Only available with <code>rfdetr-seg-*</code> models.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--show.confidence</code></td>
      <td>Show detection confidence scores in labels.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--show.labels</code></td>
      <td>Show class names in labels.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--show.ids</code></td>
      <td>Show tracker IDs in labels.</td>
      <td><code>true</code></td>
    </tr>
    <tr>
      <td><code>--show.trajectories</code></td>
      <td>Draw motion trails showing recent positions of each track. The trails do not follow camera motion; for a moving camera, use <a href="../../api/motion/#motionawaretraceannotator"><code>MotionAwareTraceAnnotator</code></a> in Python.</td>
      <td><code>false</code></td>
    </tr>
  </tbody>
</table>
