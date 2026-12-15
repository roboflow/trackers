---
title: Track Objects in Video — Python API & CLI Guide
description: Learn how to run multi-object tracking on video with Roboflow Trackers. Combine any detection model with SORT, ByteTrack, OC-SORT, or BoT-SORT to maintain consistent object IDs across frames.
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

    While `trackers` focuses on ID assignment, this example uses `inference-models` for detection and `supervision` for format conversion to demonstrate end-to-end usage.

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

Generate a production-ready `trackers track` command in seconds. Use interactive controls to tune core settings without memorizing flags.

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
        --tracker.min_consecutive_frames 5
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
        --filters.classes [person,car]
    ```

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
    trackers track --source source.mp4
    ```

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

## Dynamic frame rate {#variable-frame-rate}

By default, each `update()` assumes one frame at a steady rate. If your pipeline skips frames or has irregular timing, pass an optional monotonic **`timestamp`** (seconds) to `tracker.update()` so Kalman prediction and lost-track pruning match the real gap. Omit `timestamp` to keep fixed-rate behaviour.

See the [Dynamic Frame Rate guide](dynamic-frame-rate.md) for when to enable it, `frame_step` semantics, edge cases, and a Python example.

---

## CLI Reference

The commonly used arguments accepted by the `trackers track` command. `--tracker.*` is generated from the tracker registry, so it also carries algorithm-specific parameters beyond those listed here. Run `trackers track --help` for the complete set. For mask backend settings, use `trackers track --tracker.mask.help` for McByte's SAM/Cutie pipeline or `trackers track --tracker.edgetam.help` for McByte++'s EdgeTAM pipeline.

Most `--tracker.*` flags default to `null` on the CLI — leaving a flag unset means the selected tracker's own default value is used, and that value differs per algorithm. See the [tracker API reference](../api/trackers.md) for actual constructor defaults and the individual [SORT](../trackers/sort.md), [ByteTrack](../trackers/bytetrack.md), [OC-SORT](../trackers/ocsort.md), [BoT-SORT](../trackers/botsort.md), [C-BIoU](../trackers/cbiou.md), [McByte](../trackers/mcbyte.md), and [McByte++](../trackers/mcbyteplusplus.md) pages for parameter guidance. Note that OC-SORT has no `track_activation_threshold` parameter, even though `--tracker.track_activation_threshold` is exposed globally on the CLI.

For McByte++ long-term joining, use `--tracker.name mcbyteplusplus --reid.model mcbyteplusplus_sports` with an image/video `--source`. The shorter name `--tracker.name mcbyte++` is an equivalent alias. Re-ID is optional and independent of masks. Selecting a model enables the default policies that skip new re-ID feature extraction during strong estimated camera motion and subject occlusion, and extend pending identity decision deadlines. Historical buffering is enabled by default. Add `--tracker.enable_mask_manager true` for EdgeTAM, and configure joining through `--tracker.reid_joining_config.*`. Current finalized rows and resolved historical rows are written automatically with the selected output filters. With re-ID enabled, pending live IDs remain `-1` and are not written to MOT text output yet. With historical buffering enabled (the default), these observations are retained and added to the file with their original frame numbers once the tracklet reconnects to an earlier identity or receives a new ID. After the frame loop, the command calls `finish()` once: remaining pending identities receive new IDs and their buffered observations are also written. With buffering disabled, pending observations are discarded permanently. Without re-ID, the generic command retains its ordinary output policy, including unassigned rows. After a processing error, it attempts to recover buffered history from successfully returned updates before reporting the original failure; see [McByte++ output semantics](../trackers/mcbyteplusplus.md#live-and-historical-output).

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
      <td><code>--source</code></td>
      <td>Input source. Accepts file paths (<code>.mp4</code>, <code>.avi</code>), device indices (<code>0</code>, <code>1</code>), stream URLs (<code>rtsp://</code>), or image directories.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--output.video</code></td>
      <td>Path for output video. If a directory is given, saves as <code>output.mp4</code> inside it.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--output.overwrite</code></td>
      <td>Allow overwriting existing output files. Without this flag, existing files cause an error.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--output.mot_results</code></td>
      <td>Path to write MOT-format predictions.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--detection.model</code></td>
      <td>Model identifier. Pretrained: <code>rfdetr-nano</code>, <code>rfdetr-small</code>, <code>rfdetr-medium</code>, <code>rfdetr-large</code>. Segmentation: <code>rfdetr-seg-*</code>.</td>
      <td><code>rfdetr-nano</code></td>
    </tr>
    <tr>
      <td><code>--detection.confidence</code></td>
      <td>Minimum confidence threshold. Lower values increase recall but may add noise.</td>
      <td><code>0.5</code></td>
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
      <td>Path to a pre-computed MOT-format detector-output file. When set, this takes precedence over <code>--detection.model</code>, which is ignored.</td>
      <td>none</td>
    </tr>
    <tr>
      <td><code>--filters.classes</code></td>
      <td>List of class names or IDs to track. Example: <code>[person,car]</code>, <code>[0,2]</code>, or the mixed <code>[person,2]</code>.</td>
      <td>all</td>
    </tr>
    <tr>
      <td><code>--filters.track_ids</code></td>
      <td>List of track IDs to keep in the output. Example: <code>[1,3,5]</code>.</td>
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
      <td>Minimum score-fused geometric similarity for first-pass association. BoT-SORT, McByte and McByte++ use IoU; C-BIoU uses buffered IoU. McByte and McByte++ may further condition association with masks.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_iou_threshold_second_assoc</code></td>
      <td>Minimum geometric similarity for second-pass association without detection-score fusion. BoT-SORT, McByte and McByte++ use IoU; C-BIoU uses buffered IoU. McByte and McByte++ may further condition association with masks.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.min_iou_threshold_unconfirmed_assoc</code></td>
      <td>Minimum score-fused geometric similarity for matching unconfirmed tracks to remaining high-confidence detections. BoT-SORT, McByte and McByte++ use IoU; C-BIoU uses buffered IoU. McByte and McByte++ may further condition association with masks.</td>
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
      <td>Camera motion compensation toggle. <code>botsort</code>, <code>mcbyte</code>, <code>mcbyteplusplus</code> and <code>ocsort</code> (off by default for <code>ocsort</code>).</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.cmc_method</code></td>
      <td>CMC method. Options: <code>orb</code>, <code>sift</code>, <code>sparseOptFlow</code>, <code>ecc</code>. <code>botsort</code>, <code>mcbyte</code>, <code>mcbyteplusplus</code> and <code>ocsort</code>.</td>
      <td><code>null</code> (tracker default)</td>
    </tr>
    <tr>
      <td><code>--tracker.cmc_downscale</code></td>
      <td>Downscale factor used inside CMC for speed/robustness. <code>botsort</code>, <code>mcbyte</code>, <code>mcbyteplusplus</code> and <code>ocsort</code>.</td>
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
      <td><code>--tracker.enable_mask_manager</code></td>
      <td>Build the selected tracker's default mask pipeline: SAM/Cutie for <code>mcbyte</code> (install <code>trackers[mask]</code>), or EdgeTAM for <code>mcbyteplusplus</code> (install <code>trackers[edgetam]</code>).</td>
      <td><code>null</code> (tracker default: <code>false</code> for both)</td>
    </tr>
    <tr>
      <td><code>--tracker.mask.*</code></td>
      <td>McByte's SAM/Cutie backend settings. Requires <code>--tracker.enable_mask_manager true</code>. Run <code>trackers track --tracker.mask.help</code> for all sub-options.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--tracker.edgetam.*</code></td>
      <td>McByte++'s EdgeTAM backend settings, including model revision, device and session bound. Requires <code>--tracker.enable_mask_manager true</code>. Run <code>trackers track --tracker.edgetam.help</code> for all sub-options.</td>
      <td>—</td>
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
      <td>Draw motion trails showing recent positions of each track.</td>
      <td><code>false</code></td>
    </tr>
  </tbody>
</table>
