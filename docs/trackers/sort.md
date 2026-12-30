---
title: SORT Tracker — Simple Online and Realtime Tracking
comments: true
description: SORT (Simple Online and Realtime Tracking) uses a Kalman filter and Hungarian algorithm to track objects in real time using only bounding-box geometry — fast, lightweight, and easy to integrate.
---

# SORT

## What is SORT?

SORT is a classic online, tracking-by-detection method that predicts object motion with a Kalman filter and matches predicted tracks to detections using the Hungarian algorithm based on Intersection over Union (IoU). The tracker uses only geometric cues from bounding boxes, without appearance features, so it runs extremely fast and scales to hundreds of frames per second on typical hardware. Detections from a strong CNN detector feed SORT, which updates each track's state via a constant velocity motion model and prunes stale tracks. Because SORT lacks explicit re-identification or appearance cues, it can suffer identity switches and fragmented tracks under long occlusions or heavy crowding.

## How does SORT compare to other trackers?

For comparisons with other trackers, plus dataset context and evaluation details, see the [tracker comparison](../evaluations/results.md) page.

<!-- BENCH-XREF copy-of: [docs/evaluations/results.md](../evaluations/results.md) SORT row in mot17-default/sportsmot-default/soccernet-default tables. Also duplicated in [docs/index.md](../index.md) (Algorithms table), and [README.md](../../README.md) (Algorithms table). No DanceTrack row here by design (see results.md dancetrack-default xref). Update results.md first, then mirror here. -->

|  Dataset  | HOTA | IDF1 | MOTA |
| :-------: | :--: | :--: | :--: |
|   MOT17   | 58.4 | 69.9 | 67.2 |
| SportsMOT | 70.8 | 68.9 | 95.5 |
| SoccerNet | 81.6 | 76.2 | 95.1 |

## Watch It in Action

<video title="SORT demo video" width="100%" style="aspect-ratio: 16/9;" controls preload="none" poster="../../assets/sort-demo-poster.webp">
  <source src="https://github.com/user-attachments/assets/98c73178-cb7d-4cdd-88b0-fda68b09fd80" type="video/mp4">
</video>

## How does SORT work?

SORT models each tracked object with an eight-dimensional state vector `[x1, y1, x2, y2, vx1, vy1, vx2, vy2]` by default, where `x1, y1` and `x2, y2` are the top-left and bottom-right corners of the bounding box and each corner has its own independent velocity. This corner-based representation lets the box's width, height, and aspect ratio change over time rather than assuming a fixed aspect ratio. SORT can alternatively be configured with `state_estimator_class=XCYCSRStateEstimator` for the original center-based, constant-aspect-ratio representation `[x, y, s, r, dx, dy, ds]`.

**Prediction.** A constant-velocity Kalman filter propagates each track's state to the next frame. The filter assumes linear motion between frames and maintains an uncertainty covariance that grows when a track is not matched to a detection.

**Association.** The Hungarian algorithm solves the assignment between predicted track positions and incoming detections. The cost matrix is computed from pairwise IoU between predicted boxes and detection boxes. Any assignment where the IoU falls below `minimum_iou_threshold` is rejected, leaving both the track and the detection unmatched.

**Track lifecycle.** When a detection is not matched to any existing track, a new tentative track is created. The track is promoted to confirmed status only after it accumulates `minimum_consecutive_frames` successful updates on consecutive frames. An unconfirmed track that matches no detection in a frame is deleted, and the object starts again with a new one. With `minimum_consecutive_frames=1`, the detection that creates a track is already enough: the track survives misses for up to `lost_track_buffer` frames, but it still gets its ID only on its first match. A confirmed track that goes unmatched for more than `lost_track_buffer` frames is deleted. `lost_track_buffer` counts frames at 30 FPS: `frame_rate` scales it, and when `update()` gets timestamps the limit is `lost_track_buffer / 30` seconds. This lifecycle prevents single spurious detections from creating permanent tracks and limits unbounded growth of the track set.

**Limitations.** SORT uses no appearance features. When two objects cross paths or one object occludes another, the IoU-only matching can swap identities, producing ID switches. For scenes with frequent occlusion, [ByteTrack](bytetrack.md) and [OC-SORT](ocsort.md) provide mechanisms that reduce these errors.

## Key Parameters

| Parameter                    | Purpose                                                                                                                     | Tuning guidance                                                                                                              |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| `lost_track_buffer`          | Frames to keep an unmatched track alive before deletion (specified in 30 FPS units, scaled proportionally by `frame_rate`). | Higher tolerates longer occlusions but risks false re-association. 10-30 for most scenes; up to 60 for very long occlusions. |
| `track_activation_threshold` | Minimum detection confidence to create a track. Existing tracks match detections of any confidence.                         | Higher reduces spurious tracks; lower catches weak detections. 0.5-0.9 typical.                                              |
| `minimum_consecutive_frames` | Successful updates required to confirm a new track, counting the one that created it. A miss deletes an unconfirmed track.  | With 1, a new track survives misses, and the first match gives the ID, not the creating frame; 2-3 filters false positives.  |
| `minimum_iou_threshold`      | Minimum IoU to accept a track-detection match.                                                                              | Lower associates through more displacement between frames. 0.1-0.3 typical.                                                  |
| `frame_rate`                 | Frame rate of the source, used to scale `lost_track_buffer`.                                                                | Set it to the real frame rate of the video. 30.0 by default.                                                                 |
| `state_estimator_class`      | Kalman state representation, see the [state estimators guide](../guides/state-estimators.md).                               | `XYXYStateEstimator` by default.                                                                                             |
| `iou`                        | IoU metric used for association, see the [IoU variants guide](../guides/iou.md).                                            | Standard `IoU` when omitted.                                                                                                 |

!!! warning "Frame input is ignored by SORT"

    `SORTTracker.update()` accepts `frame` for API consistency with other trackers, but SORT does not use image/frame pixels. If you pass `frame` with a non-`None` value, the tracker emits a `UserWarning` and ignores it.

!!! note "SORTTracker is not deprecated"

    `SORTTracker` itself is not deprecated. Only the `tracker.trackers` attribute alias is deprecated in favor of `tracker.tracks`.

## Run on video, webcam, or RTSP stream

These examples use `opencv-python` for decoding and display. Replace `<SOURCE_VIDEO_PATH>` and `<RTSP_STREAM_URL>` with your inputs. The webcam example opens camera `0`; change the number to use another camera.

=== "CLI"

    Run SORT on a video without writing any Python. See the [CLI reference](../guides/cli.md) for every argument, including `--source 0` for a webcam or an `rtsp://` URL for a stream.

    ```bash
    trackers track \
        --source <SOURCE_VIDEO_PATH> \
        --tracker sort \
        --output.video output.mp4
    ```

=== "Video"

    ```python
    import cv2
    import supervision as sv
    from rfdetr import RFDETRMedium
    from trackers import SORTTracker

    tracker = SORTTracker()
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
        annotated_frame = label_annotator.annotate(
            annotated_frame,
            detections,
            labels=detections.tracker_id,
        )

        cv2.imshow("RF-DETR + SORT", annotated_frame)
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
    from trackers import SORTTracker

    tracker = SORTTracker()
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
        annotated_frame = label_annotator.annotate(
            annotated_frame,
            detections,
            labels=detections.tracker_id,
        )

        cv2.imshow("RF-DETR + SORT", annotated_frame)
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
    from trackers import SORTTracker

    tracker = SORTTracker()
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
        annotated_frame = label_annotator.annotate(
            annotated_frame,
            detections,
            labels=detections.tracker_id,
        )

        cv2.imshow("RF-DETR + SORT", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    ```

## Reference

Bewley, A., Ge, Z., Ott, L., Ramos, F., and Upcroft, B. (2016). Simple online and realtime tracking. ICIP. [arXiv:1602.00763](https://arxiv.org/abs/1602.00763)
