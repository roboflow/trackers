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

The command is written for bash and zsh, the usual shells on Linux and macOS. On Windows, run it in Git Bash or WSL. Command Prompt and PowerShell read some of its quotes and line breaks differently.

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
        --detection.confidence 0.4 \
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

    The CLI reads the frame rate from local video files and from network sources such as `rtmp://` or `udp://`. Webcams, `rtsp://` streams, `http://` and `https://` URLs (also video files served there) and image folders are processed as 30 FPS, both by the tracker and in the output video. `--tracker.frame_rate` changes the tracker value only. The CLI has no timestamp option; for irregular or dropped frames, use Python and pass `timestamp` to `update()`, as in [Dynamic frame rate](#variable-frame-rate).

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
| `lost_track_buffer`, `min_consecutive_frames`, `frame_rate`, `state_estimator_class` |  ✅  |    ✅     |   ✅    |    ✅    |   ✅   |   ✅   |
| `track_activation_threshold`                                                         |  ✅  |    ✅     |    -    |    ✅    |   ✅   |   ✅   |
| `high_conf_det_threshold`                                                            |  -   |    ✅     |   ✅    |    ✅    |   ✅   |   ✅   |
| `min_iou_threshold`                                                                  |  ✅  |    ✅     |   ✅    |    -     |   -    |   -    |
| `min_iou_threshold_{first,second,unconfirmed}_assoc`                                 |  -   |     -     |    -    |    ✅    |   ✅   |   ✅   |
| `instant_first_frame_activation`                                                     |  -   |     -     |    -    |    ✅    |   ✅   |   ✅   |
| `iou_variant`                                                                        |  ✅  |    ✅     |   ✅    |    ✅    |   -    |   ✅   |
| `enable_cmc`, `cmc_method`, `cmc_downscale`                                          |  -   |     -     |   ✅    |    ✅    |   -    |   ✅   |
| `direction_consistency_weight`, `delta_t`                                            |  -   |     -     |   ✅    |    -     |   -    |   -    |
| `buffer_ratio_first`, `buffer_ratio_second`                                          |  -   |     -     |    -    |    -     |   ✅   |   -    |
| `reid_config.*` (with `--reid.*`)                                                    |  -   |     -     |    -    |    ✅    |   -    |   -    |
| `enable_mask_manager`, `mask.*`, mask matching options                               |  -   |     -     |    -    |    -     |   -    |   ✅   |

### All arguments

The **Values** columns show the type and the useful range or the options. Most ranges are not checked: a value outside them can give poor results instead of an error. A `flag` needs no value. Except for `--print_config`, it has a `no_` form that turns it off, such as `--show.no_boxes`.

#### Input and detection

| Argument                 | Description                                                                                                                                                                                                                                                                                                                                           | Values                                                                                                 |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `--config`               | Configuration file with the same settings as the flags.                                                                                                                                                                                                                                                                                               | path                                                                                                   |
| `--print_config`         | Print the configuration after all other arguments are applied, then exit.                                                                                                                                                                                                                                                                             | flag                                                                                                   |
| `--source`               | Video, webcam, stream or folder of images to track. See the notes below.                                                                                                                                                                                                                                                                              | path, URL or device index such as `0`                                                                  |
| `--detection.model`      | Detection model. If omitted, `rfdetr-nano`. Models with `seg` in the name also give masks.                                                                                                                                                                                                                                                            | `rfdetr-nano`, `rfdetr-small`, `rfdetr-medium`, `rfdetr-large`, `rfdetr-seg-*`, or a Roboflow model ID |
| `--detection.confidence` | Minimum confidence of the boxes that the model gives. Lower values keep more objects but add noise. A model also has [its own threshold](detection-quality.md#detector-threshold), which this option does not change. If omitted, `0.5` for a model. A MOT file is not filtered; setting this for one is deprecated and filters its rows from 2.10.0. | float, `0` to `1`                                                                                      |
| `--detection.device`     | Device for the detection model.                                                                                                                                                                                                                                                                                                                       | `auto`, `cpu`, `cuda`, `cuda:0`, `mps`                                                                 |
| `--detection.api_key`    | Roboflow API key for custom hosted models.                                                                                                                                                                                                                                                                                                            | text                                                                                                   |
| `--detection.mot_file`   | Read detections from a MOT file instead of a model. Cannot be combined with `--detection.model`.                                                                                                                                                                                                                                                      | path                                                                                                   |

- `--source` accepts video files (`.mp4`, `.avi`), webcam indices, stream URLs (such as `rtsp://`, `rtmp://`, `udp://` or `http://`) and image folders. When a stream cannot be opened or read, the error shows only its protocol and host, such as `rtsp://camera.local:554/...`, so a user name or password in the address stays hidden. OpenCV can still print the full address by itself.
- A source that cannot be opened, or a missing or invalid `--detection.mot_file`, prints `Error: ...` and exits with code 1.
- A webcam or network stream that stops sending frames is reported as lost unless one of the exceptions below applies. Output written so far is kept, and the command exits with code 1. It does not reconnect.
- A network source that reports its number of frames, such as a video file at an `https://` URL, is not reported as lost. If it delivers at least one frame and ends early, the command prints a warning with the received and reported number of frames and exits with code 0.
- An HTTP(S) source that reports no length and ends after delivering at least one frame exits with code 0 and a warning. A completed recording and a disconnected camera can both end this way. An exception while reading frames or a source that yields no frames still exits with code 1.

#### Filters

| Argument              | Description                                                        | Values                                                            |
| --------------------- | ------------------------------------------------------------------ | ----------------------------------------------------------------- |
| `--filters.classes`   | Keep only these classes. If omitted, all are kept.                 | list of names or IDs: `"[person,car]"`, `"[0,2]"`, `"[person,2]"` |
| `--filters.track_ids` | Keep only these track IDs in the output. If omitted, all are kept. | list of int: `"[1,3,5]"`                                          |

- Keep the quotes around lists: zsh needs them.
- Unknown class names, and track IDs that are not numbers, are skipped with a warning. If no entry is valid, the command prints `Error: ...` and exits with code 1.
- Numeric class IDs are not checked against the class list of the model. An unknown ID gives no warning, and if no detection has a listed ID, every detection is removed.
- With `--detection.mot_file`, only numeric class IDs work.

#### Tracker

Options that not every tracker accepts are marked in [Options by tracker](#options-by-tracker). Some IoU thresholds can be outside the range in the table:

- With `giou`, `diou` or `ciou`, scores can be negative. `min_iou_threshold` and, for `botsort`, `min_iou_threshold_second_assoc` can then be below `0`.
- With ReID on and `--tracker.reid_config.fusion adaptive`, `botsort` adds appearance to the IoU. `min_iou_threshold_first_assoc` and `min_iou_threshold_unconfirmed_assoc` can then be above `1`, up to `2.25` with the default ReID weights.
- `mcbyte` has no exception. With every `iou_variant`, a threshold outside `0` to `1` stops the run with an error when a matching pass uses it.

| Argument                                        | Description                                                                                                                                                                                       | Values                                                                          |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| `--tracker`                                     | Tracking algorithm. If omitted, `bytetrack`.                                                                                                                                                      | `bytetrack`, `sort`, `ocsort`, `botsort`, `cbiou`, `mcbyte`                     |
| `--tracker.frame_rate`                          | Frame rate used to scale `lost_track_buffer`. If omitted, the frame rate of the video is used, or the tracker default if the source has none, such as a webcam, stream, image folder or MOT file. | float, above `0`                                                                |
| `--tracker.lost_track_buffer`                   | How long to keep a track without detections, in frames at 30 FPS. Higher values survive longer occlusions but risk ID switches.                                                                   | int, `0` or more                                                                |
| `--tracker.track_activation_threshold`          | Minimum confidence to start a track. Lower values catch more objects but add false positives.                                                                                                     | float, `0` to `1`                                                               |
| `--tracker.min_consecutive_frames`              | Matched detections needed to confirm a track. Whether a miss resets the count depends on the tracker.                                                                                             | int, `1` or more                                                                |
| `--tracker.high_conf_det_threshold`             | Confidence that separates the detections for the first and the second matching pass. For `mcbyte`, it must be above `0.1`.                                                                        | float, `0` to `1`                                                               |
| `--tracker.min_iou_threshold`                   | Minimum IoU to match a detection to a track. Higher values need closer boxes.                                                                                                                     | float, `0` to `1`                                                               |
| `--tracker.min_iou_threshold_first_assoc`       | Minimum similarity in the first pass: IoU combined with the detection score.                                                                                                                      | float, `0` to `1`                                                               |
| `--tracker.min_iou_threshold_second_assoc`      | Minimum similarity in the second pass: IoU without the detection score.                                                                                                                           | float, `0` to `1`                                                               |
| `--tracker.min_iou_threshold_unconfirmed_assoc` | Minimum similarity to match unconfirmed tracks to the remaining high-confidence detections: IoU combined with the detection score.                                                                | float, `0` to `1`                                                               |
| `--tracker.iou_variant`                         | IoU formula used for matching. `cbiou` has its own buffered IoU, so it warns and ignores this option.                                                                                             | `iou`, `giou`, `diou`, `ciou`, `biou`                                           |
| `--tracker.instant_first_frame_activation`      | Whether tracks that start on the first frame get an ID at once. If `false`, they start with `-1` and must be confirmed like any other track.                                                      | `true`, `false`                                                                 |
| `--tracker.state_estimator_class`               | State estimator for new tracks.                                                                                                                                                                   | class path, such as `trackers.utils.state_representations.XCYCWHStateEstimator` |
| `--tracker.enable_cmc`                          | Compensate for camera motion. Off by default for `ocsort`.                                                                                                                                        | `true`, `false`                                                                 |
| `--tracker.cmc_method`                          | Method for camera motion compensation.                                                                                                                                                            | `orb`, `sift`, `sparseOptFlow`, `ecc`                                           |
| `--tracker.cmc_downscale`                       | Shrink frames by this factor for camera motion compensation. Higher is faster.                                                                                                                    | int, `1` or more                                                                |
| `--tracker.direction_consistency_weight`        | Weight of the motion direction in matching. `ocsort` only.                                                                                                                                        | float, `0` or more                                                              |
| `--tracker.delta_t`                             | Past frames used to estimate the velocity. Higher values are more stable during occlusion. `ocsort` only.                                                                                         | int, `1` or more                                                                |
| `--tracker.buffer_ratio_first`                  | How much boxes grow for the first pass. `cbiou` only.                                                                                                                                             | float, `0` or more                                                              |
| `--tracker.buffer_ratio_second`                 | How much boxes grow for the second pass. `cbiou` only.                                                                                                                                            | float, `0` or more                                                              |

The three `min_iou_threshold_*_assoc` options use IoU for `botsort` and `mcbyte`, and buffered IoU for `cbiou`. With `mcbyte`, masks can also influence the match.

#### Appearance (ReID)

`botsort` only. Needs `--source` and the [`reid` extra](install.md#reid-bot-sort-appearance).

| Argument                  | Description                                                                                            | Values                                            |
| ------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------- |
| `--reid.enable`           | Match by appearance too. `--reid.no_enable` turns it off.                                              | flag                                              |
| `--reid.model`            | Checkpoint. If omitted, `fastreid_mot17_sbs50` is used when ReID is on. See the [ReID guide](reid.md). | model alias, `hf://` or `http(s)://` URL, or path |
| `--reid.device`           | Device for the ReID model.                                                                             | `auto`, `cpu`, `cuda`, `mps`                      |
| `--reid.architecture`     | Network architecture of a bare `.pth` or `.safetensors` weights file. Needs `--reid.model`.            | text, such as `osnet_x1_0`                        |
| `--tracker.reid_config.*` | Appearance matching and fusion settings.                                                               | see `trackers track --tracker.reid_config.help`   |

Setting `--reid.model`, `--reid.architecture` or `--reid.device` to a value other than the default also turns ReID on. `--reid.no_enable` wins over a device or architecture setting, and cannot be combined with `--reid.model`.

#### Masks (McByte)

`mcbyte` only.

| Argument                                  | Description                                                                  | Values                                   |
| ----------------------------------------- | ---------------------------------------------------------------------------- | ---------------------------------------- |
| `--tracker.enable_mask_manager`           | Use the SAM and Cutie mask pipeline. Off by default.                         | `true`, `false`                          |
| `--tracker.mask.*`                        | Device and checkpoints for SAM and Cutie.                                    | see `trackers track --tracker.mask.help` |
| `--tracker.min_mask_average_confidence`   | Minimum average confidence of a mask before it can influence matching.       | float, `0` to `1`                        |
| `--tracker.min_mask_coverage`             | Minimum share of the visible track mask that must be inside a detection box. | float, `0` to `1`                        |
| `--tracker.min_mask_fill_ratio`           | Minimum share of a detection box that the track mask must fill.              | float, `0` to `1`                        |
| `--tracker.enable_isolated_mask_matching` | Let masks match an isolated candidate with low similarity.                   | `true`, `false`                          |
| `--tracker.min_mask_creation_frames`      | Frames before a mask is created for a track.                                 | int, `1` or more                         |

#### Output and display

| Argument               | Description                                                                                                         | Values |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------- | ------ |
| `--output.video`       | Write the annotated video. A folder gets a file named `output.mp4`.                                                 | path   |
| `--output.mot_results` | Write tracks in MOT format. Only confirmed tracks (IDs starting at 0) are written; boxes without an ID are omitted. | path   |
| `--output.overwrite`   | Replace existing output files. Without it, an existing file prints `Error: ...` and the command exits with code 1.  | flag   |
| `--display`            | Open a live preview window. Press `q` or `ESC` to quit.                                                             | flag   |
| `--show.boxes`         | Draw boxes. On by default.                                                                                          | flag   |
| `--show.ids`           | Show track IDs in labels. On by default.                                                                            | flag   |
| `--show.labels`        | Show class names in labels.                                                                                         | flag   |
| `--show.confidence`    | Show detection confidence in labels.                                                                                | flag   |
| `--show.masks`         | Draw segmentation masks. Needs a `rfdetr-seg-*` model.                                                              | flag   |
| `--show.trajectories`  | Draw the recent path of each track.                                                                                 | flag   |

- An output path equal to `--source`, `--detection.mot_file` or the other output path is an error, and so is an image in the `--source` folder. Other input files, such as `--config`, are not checked: with `--output.overwrite`, an output at the same path replaces them.
- A missing `--output.video` path such as `run.v1` or `run.mp4` is treated as a folder when `--output.mot_results` is inside it and the results path differs from `<folder>/output.mp4`.
- A run without `--output.video`, `--output.mot_results` or `--display` prints a warning, because its results are neither saved nor shown.
- Trajectories do not follow camera motion. For a moving camera, use [`MotionAwareTraceAnnotator`](../api/motion.md#motionawaretraceannotator) in Python.
