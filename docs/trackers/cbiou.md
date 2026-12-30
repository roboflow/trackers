---
title: C-BIoU — Cascaded-Buffered IoU Tracker
comments: true
description: C-BIoU improves association under fast or irregular motion by matching with Buffered IoU instead of plain IoU, using a ByteTrack-style pipeline.
---

# C-BIoU (Cascaded-Buffered IoU)

## What is C-BIoU?

C-BIoU builds on the same tracking pipeline as [ByteTrack](bytetrack.md) but replaces plain IoU with **Buffered IoU (BIoU)**, expanding boxes before overlap is computed so tracks and detections can still match when motion of the object is fast or boxes barely align. It runs two association passes with a small buffer first and a larger buffer second (`buffer_ratio_first` and `buffer_ratio_second`), so only bounding boxes are required. C-BIoU is a strong fit for sports and dance footage where objects move fast and change direction.

Keep your detector's confidence threshold well below `high_conf_det_threshold` (default 0.6), or the low-confidence stage gets little or nothing to match; see [Detector threshold](../guides/detection-quality.md#detector-threshold).

## How does C-BIoU compare to other trackers?

For comparisons with other trackers, plus default and tuned parameters, see the [tracker comparison](../evaluations/results.md) page.

<!-- BENCH-XREF copy-of: [docs/evaluations/results.md](../evaluations/results.md) C-BIoU row in mot17-default/sportsmot-default/soccernet-default/dancetrack-default tables. Also duplicated in [README.md](../../README.md) (Algorithms table) — note [docs/index.md](../index.md)'s Algorithms table has NO C-BIoU row (only SORT/ByteTrack/OC-SORT/BoT-SORT), so C-BIoU changes don't touch index.md. Update results.md first, then mirror here. -->

|  Dataset   | HOTA | IDF1 | MOTA |
| :--------: | :--: | :--: | :--: |
|   MOT17    | 63.0 | 79.1 | 77.4 |
| SportsMOT  | 73.1 | 72.6 | 96.7 |
| SoccerNet  | 82.6 | 76.6 | 97.0 |
| DanceTrack | 56.7 | 56.7 | 92.2 |

## How does C-BIoU work?

C-BIoU keeps the [ByteTrack](bytetrack.md)-style association pipeline used in [BoT-SORT](botsort.md) but replaces plain IoU with **Cascaded Buffered IoU** at each association step.

**First association (b1).** High-confidence detections are matched to confirmed and lost tracks using BIoU with `buffer_ratio_first` ([paper](#reference) **b1**, small buffer). Costs are fused with detection confidence.

**Second association (b2).** Remaining *tracked* tracks (not lost) are matched to low-confidence detections using BIoU with `buffer_ratio_second` ([paper](#reference) **b2**, large buffer). In this implementation, this larger buffer corresponds to ByteTrack's recovery stage for unmatched tracks and low-confidence detections.

**Unconfirmed association (b1).** Leftover high-confidence detections are matched to unconfirmed tracks using the same buffer as pass 1. Unmatched unconfirmed tracks are removed. This step is inherited from ByteTrack lifecycle logic, not the paper's two-buffer cascade.

**Track lifecycle.** To reduce one-frame false positives, a new track is confirmed after `minimum_consecutive_frames` consecutive detections, counting the one that created it. A new track gets its ID on a match, so not on the frame that created it, except on the first frame. Existing tracks that remain unmatched longer than `lost_track_buffer` are removed.

## Key Parameters

| Parameter                                 | Purpose                                                                                                | Tuning guidance                                                                                                                                                                                                                                    |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lost_track_buffer`                       | Number of frames to keep an unmatched track alive before deletion.                                     | Higher value tolerates longer occlusions but risks false re-association. Use range (10, 30) for most scenes; up to 60 for very long occlusions.                                                                                                    |
| `track_activation_threshold`              | Minimum detection confidence required to start a new track.                                            | Higher value reduces noisy track creation; lower value retains harder objects. 0.5-0.9 typical depending on detector quality. This does not control low-confidence association, which still discards detections at a fixed `0.1` confidence floor. |
| `minimum_consecutive_frames`              | Consecutive detections required to confirm a new track, counting the one that created it.              | With 1, the first match gives the ID, not the creating frame (except on the first frame, see `instant_first_frame_activation`); 2-3 filters false positives.                                                                                       |
| `minimum_iou_threshold_first_assoc`       | Minimum fused BIoU similarity for the first association pass.                                          | Lower value helps maintain matches under fast motion; higher value is stricter.                                                                                                                                                                    |
| `minimum_iou_threshold_second_assoc`      | Minimum BIoU similarity for the second association pass.                                               | Typically set higher than the first-pass threshold: this pass has no confidence fusion, so a stricter geometric threshold guards against over-matching low-confidence detections.                                                                  |
| `minimum_iou_threshold_unconfirmed_assoc` | Minimum fused BIoU similarity when associating unconfirmed tracks.                                     | Higher value makes tentative tracks harder to confirm spuriously; lower value helps short-lived or noisy objects survive.                                                                                                                          |
| `high_conf_det_threshold`                 | Confidence split between stage-1 and stage-2 detections.                                               | 0.5-0.7 common. Higher value shifts more detections to recovery stage; lower value gives stage-1 broader coverage.                                                                                                                                 |
| `buffer_ratio_first`                      | Paper **b1**, small BIoU buffer for the first association pass.                                        | Typical range 0.1-0.7. Should be **less than** `buffer_ratio_second`.                                                                                                                                                                              |
| `buffer_ratio_second`                     | Paper **b2**, large BIoU buffer for the second association pass.                                       | Typical range 0.2-1.0. Should be **greater than** `buffer_ratio_first`.                                                                                                                                                                            |
| `frame_rate`                              | Frame rate of the source, used to scale `lost_track_buffer`.                                           | Set it to the real frame rate of the video. 30.0 by default.                                                                                                                                                                                       |
| `instant_first_frame_activation`          | Tracks created on the first frame get an ID at once, without waiting for `minimum_consecutive_frames`. | `True` by default.                                                                                                                                                                                                                                 |
| `state_estimator_class`                   | Kalman state representation, see the [state estimators guide](../guides/state-estimators.md).          | `XCYCWHStateEstimator` by default.                                                                                                                                                                                                                 |

<a id="buffer-ordering"></a>

!!! warning "Buffer ordering (b1 < b2)"

    Always set `buffer_ratio_first` < `buffer_ratio_second`. The cascaded matcher applies the **smaller** buffer first, then the **larger** buffer only on pairs that remain unmatched. Reversing the order (b1 ≥ b2) is not consistent with the paper and usually hurts performance.

!!! warning "Frame input is ignored by C-BIoU"

    `CBIoUTracker.update()` accepts `frame` for API consistency with other trackers, but C-BIoU does not use image/frame pixels. If you pass `frame` with a non-`None` value, the tracker emits a `UserWarning` and ignores it.

## Run on video, webcam, or RTSP stream

These examples use `opencv-python` for decoding and display. Replace `<SOURCE_VIDEO_PATH>` and `<RTSP_STREAM_URL>` with your inputs. The webcam example opens camera `0`; change the number to use another camera.

=== "CLI"

    Run C-BIoU on a video without writing any Python. See the [CLI reference](../guides/cli.md) for every argument, including `--source 0` for a webcam or an `rtsp://` URL for a stream.

    ```bash
    trackers track \
        --source <SOURCE_VIDEO_PATH> \
        --tracker cbiou \
        --output.video output.mp4
    ```

=== "Video"

    ```python
    import cv2
    import supervision as sv
    from rfdetr import RFDETRMedium
    from trackers import CBIoUTracker

    tracker = CBIoUTracker()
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

        cv2.imshow("RF-DETR + C-BIoU", annotated_frame)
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
    from trackers import CBIoUTracker

    tracker = CBIoUTracker()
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

        cv2.imshow("RF-DETR + C-BIoU", annotated_frame)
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
    from trackers import CBIoUTracker

    tracker = CBIoUTracker()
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

        cv2.imshow("RF-DETR + C-BIoU", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    video_capture.release()
    cv2.destroyAllWindows()
    ```

For BIoU mathematics and using `BIoU(buffer_ratio=...)` on other trackers, see [IoU variants](../guides/iou.md#biou). To tune hyperparameters with Optuna, see [Hyperparameter tuning](../guides/tune.md).

## Reference

Yang, F., Odashima, S., Masui, S., and Jiang, S. (2023). Hard To Track Objects with Irregular Motions and Similar Appearances? Make It Easier by Buffering the Matching Space. WACV 2023. [arXiv:2211.14317](https://arxiv.org/abs/2211.14317)
