---
description: Understand how detector quality affects tracking performance. Benchmark results show the impact of detection confidence and accuracy on HOTA, IDF1, and MOTA scores.
---

# Detection Quality Matters

Tracking quality starts at the detector. If it misses an object, the tracker never gets a chance. This guide isolates the effect of detector choice by running ByteTrack with three models of increasing accuracy on the MOT17 benchmark.

**What you'll learn:**

- Run the same tracker with different detection models
- Measure how detector choice impacts tracking metrics
- Compare YOLO26 Nano, RF-DETR Nano, and RF-DETR Medium on MOT17

---

## Install

Install `trackers` with the detection extra to enable built-in model support.

```text
pip install "trackers[detection]"
```

For more options, see the [install guide](install.md).

---

## Detection Models

We pick three models that span a wide accuracy range on COCO, from a lightweight YOLO to a mid-size transformer detector. The gap in COCO accuracy between the weakest and strongest model is nearly 15 AP. The question is how much of that carries over to tracking.

![RF-DETR vs top object detectors on MS COCO](https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/rf_detr_1-2_latency_accuracy_object_detection.png)

<p align="center" style="margin-top: -0.4em;"><small>Comparison of RF-DETR against other top real-time detectors on MS COCO.</small></p>

|     Model      | COCO AP50 | COCO AP50:95 | Latency (ms) |
| :------------: | :-------: | :----------: | :----------: |
|  YOLO26 Nano   |   55.8    |     40.3     |     1.7      |
|  RF-DETR Nano  |   67.6    |     48.4     |     2.3      |
| RF-DETR Medium |   73.6    |     54.7     |     4.4      |

---

## Download Data

Download the MOT17 validation split (frames for detection, annotations for evaluation) — see the [download guide](../evaluations/download.md) for the available options.

```bash
trackers download --name mot17 \
    --split val \
    --asset frames,annotations \
    --output ./data
```

---

## Run the Experiment

Run ByteTrack with default parameters three times, changing only the detection model each time. This experiment covers ByteTrack only; other trackers may respond differently to detector quality.

### YOLO26 Nano

=== "Single sequence"

    ```bash
    trackers track \
        --source ./data/mot17/val/MOT17-13-FRCNN/img1 \
        --detection.model yolo26n-640 \
        --tracker bytetrack \
        --filters.classes "[person]" \
        --output.mot_results results/yolo26n/MOT17-13-FRCNN.txt
    ```

=== "All sequences"

    ```bash
    for seq in MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN; do
        trackers track \
            --source ./data/mot17/val/$seq/img1 \
            --detection.model yolo26n-640 \
            --tracker bytetrack \
            --filters.classes "[person]" \
            --output.mot_results results/yolo26n/$seq.txt
    done
    ```

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/yolo26n-mot17-13-poster.webp" aria-label="ByteTrack with YOLO26 Nano on MOT17-13">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/yolo26n_MOT17-13-FRCNN.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>ByteTrack with YOLO26 Nano on MOT17-13.</small></p>

### RF-DETR Nano

=== "Single sequence"

    ```bash
    trackers track \
        --source ./data/mot17/val/MOT17-13-FRCNN/img1 \
        --detection.model rfdetr-nano \
        --tracker bytetrack \
        --filters.classes "[person]" \
        --output.mot_results results/rfdetr-nano/MOT17-13-FRCNN.txt
    ```

=== "All sequences"

    ```bash
    for seq in MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN; do
        trackers track \
            --source ./data/mot17/val/$seq/img1 \
            --detection.model rfdetr-nano \
            --tracker bytetrack \
            --filters.classes "[person]" \
            --output.mot_results results/rfdetr-nano/$seq.txt
    done
    ```

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/rfdetr-nano-mot17-13-poster.webp" aria-label="ByteTrack with RF-DETR Nano on MOT17-13">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/rfdetr_nano_MOT17-13-FRCNN.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>ByteTrack with RF-DETR Nano on MOT17-13.</small></p>

### RF-DETR Medium

=== "Single sequence"

    ```bash
    trackers track \
        --source ./data/mot17/val/MOT17-13-FRCNN/img1 \
        --detection.model rfdetr-medium \
        --tracker bytetrack \
        --filters.classes "[person]" \
        --output.mot_results results/rfdetr-medium/MOT17-13-FRCNN.txt
    ```

=== "All sequences"

    ```bash
    for seq in MOT17-02-FRCNN MOT17-04-FRCNN MOT17-05-FRCNN MOT17-09-FRCNN MOT17-10-FRCNN MOT17-11-FRCNN MOT17-13-FRCNN; do
        trackers track \
            --source ./data/mot17/val/$seq/img1 \
            --detection.model rfdetr-medium \
            --tracker bytetrack \
            --filters.classes "[person]" \
            --output.mot_results results/rfdetr-medium/$seq.txt
    done
    ```

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/rfdetr-medium-mot17-13-poster.webp" aria-label="ByteTrack with RF-DETR Medium on MOT17-13">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/rfdetr_medium_MOT17-13-FRCNN.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>ByteTrack with RF-DETR Medium on MOT17-13.</small></p>

---

## Evaluate

Evaluate each run against ground truth using CLEAR, HOTA, and Identity metrics.

### YOLO26 Nano

```text
trackers eval \
    --gt_dir ./data/mot17/val \
    --predictions_dir results/yolo26n \
    --metrics '[CLEAR,HOTA,Identity]' \
    --columns '[MOTA,HOTA,IDF1]'
```

**Output:**

```
                                MOTA    HOTA    IDF1
----------------------------------------------------
COMBINED                      23.444  32.874  34.411
```

### RF-DETR Nano

```text
trackers eval \
    --gt_dir ./data/mot17/val \
    --predictions_dir results/rfdetr-nano \
    --metrics '[CLEAR,HOTA,Identity]' \
    --columns '[MOTA,HOTA,IDF1]'
```

**Output:**

```
                                MOTA    HOTA    IDF1
----------------------------------------------------
COMBINED                      25.667  35.735  38.182
```

### RF-DETR Medium

```text
trackers eval \
    --gt_dir ./data/mot17/val \
    --predictions_dir results/rfdetr-medium \
    --metrics '[CLEAR,HOTA,Identity]' \
    --columns '[MOTA,HOTA,IDF1]'
```

**Output:**

```
                                MOTA    HOTA    IDF1
----------------------------------------------------
COMBINED                      29.141  38.637  41.950
```

---

## Results

Same tracker, same data, same parameters. The only difference is the detector.

|    Detector    |    MOTA    |    HOTA    |    IDF1    |
| :------------: | :--------: | :--------: | :--------: |
|  YOLO26 Nano   |   23.444   |   32.874   |   34.411   |
|  RF-DETR Nano  |   25.667   |   35.735   |   38.182   |
| RF-DETR Medium | **29.141** | **38.637** | **41.950** |

RF-DETR Medium leads across every metric, showing that a stronger detector directly lifts tracking quality.

---

## Detector threshold

The detector removes boxes below its confidence threshold before the tracker sees them. ByteTrack, BoT-SORT, C-BIoU and McByte match in two stages, and the second stage exists to keep tracks alive with low-confidence boxes, for example while an object is partly hidden. It can only use boxes that the detector lets through.

With default settings the confidence bands are:

| Detection confidence | Use in the four two-stage trackers                                                           |
| -------------------- | -------------------------------------------------------------------------------------------- |
| 0.7 and higher       | First stage. Can start a new track (`track_activation_threshold`).                           |
| 0.6 to below 0.7     | First stage. Can continue a track, cannot start one.                                         |
| Below 0.6            | Second stage only (`high_conf_det_threshold`). BoT-SORT, C-BIoU and McByte drop 0.1 or less. |

With a detection model, `trackers track` keeps only boxes with a confidence of 0.5 or more by default, so the second stage only receives boxes from 0.5 to below 0.6. Boxes from `--detection.mot_file` are not filtered. Setting `--detection.confidence` for them changes nothing yet, warns, and filters them from 2.10.0. A threshold of 0.6 or higher leaves it nothing. Keep the threshold well below `high_conf_det_threshold`.

`--detection.confidence` does not change the threshold of the model itself. The model first drops boxes below its own default, then the option filters what is left. RF-DETR models in `inference-models` 0.42 return only boxes above 0.4, so a lower value gives no more boxes. To go lower, pass the threshold to the model in Python, or run your own detector and give its boxes to `trackers track` with `--detection.mot_file`, which is not filtered.

=== "CLI"

    This keeps all boxes that an RF-DETR model returns with its own default threshold.

    ```bash
    trackers track \
        --source source.mp4 \
        --tracker bytetrack \
        --detection.confidence 0.4 \
        --output.video output.mp4
    ```

=== "Python"

    This passes the threshold to the model, so it can go below the default. It uses the `inference` package (`pip install inference`).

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

        result = model.infer(frame, confidence=0.1)[0]
        detections = sv.Detections.from_inference(result)
        tracked = tracker.update(detections)
        tracked = tracked[tracked.tracker_id != -1]

    cap.release()
    ```

The trade-off: more false positives reach the tracker. A low-confidence box cannot start a track, but the second stage can attach a wrong one to an existing track. Low-confidence boxes that match no track come back with `tracker_id == -1`, so `update()` returns more `-1` rows. `--output.mot_results` leaves them out. The effect on tracking metrics was not measured, so compare thresholds on your own video. OC-SORT and SORT do not have this low-confidence stage.

---

## Takeaway

Before tweaking tracker hyperparameters, invest in detection quality. The results above show that swapping the detector alone produces larger gains than most tracker-level optimizations.
