---
title: OC-SORT — Observation-Centric SORT Tracker
comments: true
description: OC-SORT (Observation-Centric SORT) enhances SORT with three mechanisms for robust tracking under occlusion and non-linear motion, improving identity consistency on crowded scenes.
---

# OC-SORT

## What is OC-SORT?

OC-SORT remains Simple, Online, and Real-Time like ([SORT](sort.md)) but improves robustness during occlusion and non-linear motion. It recognizes limitations from SORT and the linear motion assumption of the Kalman filter, and adds three mechanisms to enhance tracking. These mechanisms help having better Kalman Filter parameters after an occlusion, add a term to the association process to incorporate how consistent is the direction with the new association with respect to the tracks' previous direction and add a second-stage association step between the last observation of unmatched tracks and the unmatched observations after the usual association to attempt to recover tracks that were lost due to object stopping or short-term occlusion.

## How does OC-SORT compare to other trackers?

For comparisons with other trackers, plus dataset context and evaluation details, see the [tracker comparison](../evaluations/results.md) page.

<!-- BENCH-XREF copy-of: [docs/evaluations/results.md](../evaluations/results.md) OC-SORT row in mot17-default/sportsmot-default/soccernet-default tables. Also duplicated in [docs/index.md](../index.md) (L13 headline + Algorithms table), and [README.md](../../README.md) (Algorithms table). No DanceTrack row here by design. Update results.md first, then mirror here. -->

Default OC-SORT results on the test split (CMC off):

|  Dataset  | HOTA | IDF1 | MOTA |
| :-------: | :--: | :--: | :--: |
|   MOT17   | 61.9 | 76.4 | 76.0 |
| SportsMOT | 71.7 | 71.4 | 95.0 |
| SoccerNet | 78.4 | 72.6 | 94.1 |

## Watch It in Action

<video title="OC-SORT demo video" width="100%" style="aspect-ratio: 16/9;" controls preload="none" poster="../../assets/ocsort-demo-poster.webp">
  <source src="https://github.com/user-attachments/assets/9ccae3a0-9dc2-4c9c-b9cf-ff6e3982b147" type="video/mp4">
</video>

## How does OC-SORT work?

OC-SORT extends [SORT](sort.md) with three observation-centric mechanisms that address the linear motion assumption's failures during occlusion and non-linear trajectories. It retains the same Kalman filter and Hungarian algorithm backbone but adds corrections that use stored observations rather than relying solely on the filter's predicted state.

**OCM (Observation-Centric Momentum).** Standard IoU matching ignores direction of motion. OCM adds a direction-consistency term to the cost matrix used in the primary (1st-stage) Hungarian matching: for each track-detection candidate pair, it compares the direction implied by the match against the track's stored velocity, computed from its recent observation history. A candidate match that would require the track to have moved in a direction inconsistent with its recent history is penalized. The `direction_consistency_weight` parameter controls the strength of this penalty. This helps prevent cross-identity matches when two objects are close but moving in different directions.

**ORU (Observation-Centric Re-Update).** When a track goes unmatched, it freezes its Kalman filter state. Once the track is re-matched to a new detection, ORU restores that frozen state and replays a virtual trajectory: it linearly interpolates a sequence of observations between the last real observation and the new detection across the missed frames, running a predict-and-update cycle at each interpolated step before applying the real update. This smooths the filter's re-entry into tracking instead of jumping straight to the new detection from a potentially drifted prediction.

**OCR (second-chance association).** After the primary OCM-weighted matching, OCR performs a second-stage association using plain IoU between the last observation of tracks left unmatched and the detections left unmatched. This recovers tracks that were briefly lost due to a momentary stop or 1-2 frame occlusion, where the Kalman prediction drifted too far from the actual position for the primary pass to succeed.

Together, these three mechanisms make OC-SORT effective for group dancing, sports, and other scenarios where objects follow non-linear paths, stop and restart, or are occluded in dense groups.

**Camera motion compensation (optional).** All three mechanisms compare boxes across frames, so a moving camera shows up as object motion: the Kalman prediction lands where the object would be under a static camera, and ORU replays the pan as a trajectory. With `enable_cmc=True`, OC-SORT estimates the global motion between consecutive frames and warps every track into the current frame before association — the Kalman state, the stored observations used by OCM and OCR, and the frozen state ORU restores. It uses the same `CMC` module as [BoT-SORT](botsort.md) and needs the frame passed to `update()`:

```python
tracker = OCSORTTracker(enable_cmc=True)
detections = tracker.update(detections, frame=frame_bgr)
```

CMC is off by default, which keeps the original OC-SORT and its frame-free throughput. Turn it on for handheld, panning, or broadcast footage, and leave it off for static cameras: when moving objects fill most of the frame, the motion estimate picks some of them up as camera motion.

Contributor-reported validation-split runs (YOLOX detections) show gains from CMC on MOT17 and SportsMOT and a slight loss on DanceTrack. These runs are not part of the [tracker comparison](../evaluations/results.md) and have not been independently reproduced; see [PR #611](https://github.com/roboflow/trackers/pull/611) for details.

## Key Parameters

| Parameter                      | Purpose                                                                                                                                                                                                                                                                                                                                                                                                      | Tuning guidance                                                                                                                    |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| `lost_track_buffer`            | Frames to keep an unmatched track alive before deletion (specified in 30 FPS units, scaled proportionally by `frame_rate`).                                                                                                                                                                                                                                                                                  | Higher tolerates longer occlusions but risks false re-association. 10-30 for most scenes; up to 60 for very long occlusions.       |
| `minimum_consecutive_frames`   | Consecutive matches required to confirm a track after the frame that created it. At the start of a sequence, in the first `minimum_consecutive_frames + 1` updates (empty frames count), the first match is enough.                                                                                                                                                                                          | With 1, the first match gives the ID, not the creating frame; 2-3 filters false positives.                                         |
| `minimum_iou_threshold`        | Minimum IoU to accept a track-detection match.                                                                                                                                                                                                                                                                                                                                                               | Lower associates through more displacement between frames. 0.1-0.3 typical.                                                        |
| `direction_consistency_weight` | Strength of the OCM direction-consistency penalty in the primary association cost.                                                                                                                                                                                                                                                                                                                           | 0.1-0.3 typical. Higher enforces stricter directional consistency, useful in crowded scenes.                                       |
| `high_conf_det_threshold`      | Minimum detection confidence used for association. Detections below this threshold are still returned (`tracker_id=-1`), just never associated or used to spawn a track — OC-SORT has no ByteTrack-style low-confidence recovery stage. Users who don't want these rows returned can pre-filter before `update()` — e.g. `detections[detections.confidence >= t]` — when detections carry confidence scores. | 0.5-0.7 typical. Lower values include more detections in association; higher values keep association to more confident detections. |
| `delta_t`                      | Frame lookback used to compute each track's velocity, feeding the OCM direction-consistency term.                                                                                                                                                                                                                                                                                                            | 1-3 typical. Larger values smooth velocity estimate over more frames.                                                              |
| `enable_cmc`                   | Compensate camera motion before association. Requires passing `frame` to `update()`.                                                                                                                                                                                                                                                                                                                         | `False` by default. Enable for moving cameras; leave off for static ones to skip the per-frame motion estimate.                    |
| `cmc_method`                   | Camera motion estimator: `"sparseOptFlow"`, `"orb"`, `"sift"`, or `"ecc"`.                                                                                                                                                                                                                                                                                                                                   | `"sparseOptFlow"` is fast and robust for most footage.                                                                             |
| `cmc_downscale`                | Integer downscale factor applied to frames before estimating motion.                                                                                                                                                                                                                                                                                                                                         | Higher is faster but less precise. 2 by default.                                                                                   |
| `frame_rate`                   | Frame rate of the source, used to scale `lost_track_buffer`.                                                                                                                                                                                                                                                                                                                                                 | Set it to the real frame rate of the video. 30.0 by default.                                                                       |
| `state_estimator_class`        | Kalman state representation, see the [state estimators guide](../guides/state-estimators.md).                                                                                                                                                                                                                                                                                                                | `XCYCSRStateEstimator` by default.                                                                                                 |
| `iou`                          | IoU metric used for association, see the [IoU variants guide](../guides/iou.md).                                                                                                                                                                                                                                                                                                                             | Standard `IoU` when omitted.                                                                                                       |

!!! warning "Frames are only used with camera motion compensation"

    `OCSORTTracker.update()` uses `frame` only when `enable_cmc=True`. Otherwise OC-SORT does not look at image pixels: if you pass `frame` with a non-`None` value, the tracker emits a `UserWarning` and ignores it.

## Run on video, webcam, or RTSP stream

These examples use OpenCV for decoding and display. Replace `<SOURCE_VIDEO_PATH>` and `<RTSP_STREAM_URL>` with your inputs. The webcam example opens camera `0`; change the number to use another camera.

=== "CLI"

    Run OC-SORT on a video without writing any Python. See the [CLI reference](../guides/cli.md) for every argument, including `--source 0` for a webcam or an `rtsp://` URL for a stream.

    ```bash
    trackers track \
        --source <SOURCE_VIDEO_PATH> \
        --tracker ocsort \
        --output.video output.mp4
    ```

=== "Video"

    ```python
    import cv2
    import supervision as sv
    from rfdetr import RFDETRMedium
    from trackers import OCSORTTracker

    tracker = OCSORTTracker()
    model = RFDETRMedium()

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    video_capture = cv2.VideoCapture("<SOURCE_VIDEO_PATH>")
    if not video_capture.isOpened():
        raise RuntimeError("Failed to open video source")

    while True:
        success, frame_bgr = video_capture.read()
        if not success:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = model.predict(frame_rgb)
        detections = tracker.update(detections)
        detections = detections[detections.tracker_id != -1]

        annotated_frame = box_annotator.annotate(frame_bgr, detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections, labels=detections.tracker_id)

        cv2.imshow("RF-DETR + OC-SORT", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    ```

=== "Webcam"

    ```python
    import cv2
    import supervision as sv
    from rfdetr import RFDETRMedium
    from trackers import OCSORTTracker

    tracker = OCSORTTracker()
    model = RFDETRMedium()

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    video_capture = cv2.VideoCapture(0)  # 0 is the default webcam; change the index to use another camera
    if not video_capture.isOpened():
        raise RuntimeError("Failed to open webcam")

    while True:
        success, frame_bgr = video_capture.read()
        if not success:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = model.predict(frame_rgb)
        detections = tracker.update(detections)
        detections = detections[detections.tracker_id != -1]

        annotated_frame = box_annotator.annotate(frame_bgr, detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections, labels=detections.tracker_id)

        cv2.imshow("RF-DETR + OC-SORT", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    ```

=== "RTSP"

    ```python
    import cv2
    import supervision as sv
    from rfdetr import RFDETRMedium
    from trackers import OCSORTTracker

    tracker = OCSORTTracker()
    model = RFDETRMedium()

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    video_capture = cv2.VideoCapture("<RTSP_STREAM_URL>")
    if not video_capture.isOpened():
        raise RuntimeError("Failed to open RTSP stream")

    while True:
        success, frame_bgr = video_capture.read()
        if not success:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        detections = model.predict(frame_rgb)
        detections = tracker.update(detections)
        detections = detections[detections.tracker_id != -1]

        annotated_frame = box_annotator.annotate(frame_bgr, detections)
        annotated_frame = label_annotator.annotate(annotated_frame, detections, labels=detections.tracker_id)

        cv2.imshow("RF-DETR + OC-SORT", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    ```

## Reference

Cao, J., Pang, J., Weng, X., Khirodkar, R., and Kitani, K. (2023). Observation-Centric SORT: Rethinking SORT for Robust Multi-Object Tracking. CVPR. [arXiv:2203.14360](https://arxiv.org/abs/2203.14360)
