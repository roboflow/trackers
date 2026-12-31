---
title: Evaluate Tracker Performance — HOTA, IDF1, MOTA Metrics
description: Measure tracker accuracy with standard MOT metrics — HOTA, IDF1, and MOTA — using Roboflow Trackers built-in evaluation pipeline on MOT benchmark datasets.
---

# Evaluate Trackers

Measure tracker quality with standard MOT metrics to get reproducible scores for development and benchmarking.

**What you'll learn:**

- Download ground-truth annotations and detections for evaluation
- Run tracking on pre-computed detections
- Evaluate tracking results against ground truth

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/mot17-ground-truth-poster.webp" aria-label="MOT17 ground-truth annotations">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/datasets/MOT17_MOT17-04-DPM-1280x720.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>Visualization of ground-truth annotations for MOT17.</small></p>

---

## Install

Get started by installing the package.

```text
pip install trackers
```

For more options, see the [install guide](../guides/install.md).

---

## Download Data

Download ground-truth annotations and detections for MOT17 validation — see the [download guide](download.md) for all options and the output layout.

```text
trackers download --name mot17 \
    --split val \
    --asset annotations,detections \
    --output ./data
```

The commands below read `./data/mot17/val/<sequence>/det/det.txt` and `./data/mot17/val/<sequence>/gt/gt.txt`. Without `--output`, the files land in `./mot17` instead.

---

## Run Tracking

Feed the pre-computed detections into a tracker and write the results to a file for evaluation. Pass `--detection.mot_file` to provide precomputed MOT detector output and `--output.mot_results` to save the tracker output in MOT format — see the [track guide](../guides/track.md) for more on `trackers track`.

```text
trackers track \
    --detection.mot_file ./data/mot17/val/MOT17-02-FRCNN/det/det.txt \
    --tracker bytetrack \
    --output.mot_results results/MOT17-02-FRCNN.txt
```

---

## Evaluate

Compare the tracker output against ground truth to compute standard MOT metrics.

```text
trackers eval \
    --gt ./data/mot17/val/MOT17-02-FRCNN/gt/gt.txt \
    --predictions results/MOT17-02-FRCNN.txt \
    --metrics '[CLEAR,HOTA,Identity]' \
    --columns '[MOTA,HOTA,IDF1]'
```

**Output:**

```
Sequence                        MOTA    HOTA    IDF1
----------------------------------------------------
MOT17-02-FRCNN                30.192  35.475  38.515
```

---

## Data Format

Ground-truth and tracker output files use the MOT Challenge text format. Tracker output files look like this:

```
<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,<x>,<y>,<z>
```

**Example:**

```
1,1,100,200,50,80,1,-1,-1,-1
1,2,300,150,60,90,1,-1,-1,-1
2,1,105,198,50,80,1,-1,-1,-1
```

Each line contains the frame number, object ID, bounding box (`left`, `top`, `width`, `height`), confidence score, and 3D position (set to `-1` when unused).

In a ground-truth file, the last columns are `<class>,<visibility>` instead of a 3D position, and `<conf>` set to `0` excludes a row from scored ground truth:

```
1,1,100,200,50,80,1,1,1.0
```

A zero-confidence row can still affect distractor matching: its box participates in matching, and a distractor-class row can remove a matched tracker detection.

By default only class `1` (pedestrian) is scored; `--class_config` changes this. A class below `1` that `--class_config` does not name raises an error, such as the `-1` placeholders in the MOT15 layout, because those rows would not be scored. To score those rows, add the placeholder to the scored classes: `--class_config '{"scored_classes": [1, -1]}'`. Naming only `-1` would leave any class `1` rows in the file unscored. In a file with only the first 6 or 7 columns, every row is treated as class `1`.

Loading a ground-truth or tracker file raises `ValueError` when a frame number, ID, or class is not finite (`nan` or `inf`), or when an ID or class is outside the platform's integer range. The loader reads column 8, if present, as the class in both kinds of file, also where a tracker file puts a world coordinate there. Numbers are parsed as 64-bit floats, so the integer range check is not exact beyond `±2**53`. The error names the file and the invalid field; `trackers eval` prints it and exits with code 1.

A tracker results file with no rows is read as a tracker that output nothing: every scored ground-truth box counts as a miss. MOTA, HOTA, and IDF1 are zero when computed for a sequence with scored ground truth. An empty ground-truth file is still an error.

---

## Multi-Sequence Evaluation

Evaluate all sequences at once and get per-sequence results plus a combined aggregate. This needs a `results/<sequence>.txt` prediction file for every sequence under `--gt_dir`, so run the tracking command above once per sequence first. To score only some sequences, list their names in a file and pass it with `--seqmap`. Each name is relative to `--gt_dir` and `--predictions_dir` and can include a folder. An absolute path, a drive letter or a `..` that leads out of the folder is deprecated: `trackers eval` still reads it with a warning, and raises from 2.10.0. `trackers tune`, which writes files, rejects such a line. A `..` that stays inside is deprecated in both and raises from 2.10.0. Existing symbolic links inside these folders are followed, also when they lead to files outside them.

```text
trackers eval \
    --gt_dir ./data/mot17/val \
    --predictions_dir results \
    --metrics '[CLEAR,HOTA,Identity]' \
    --columns '[MOTA,HOTA,IDF1]' \
    --output results.json
```

**Output:**

```
Sequence                        MOTA    HOTA    IDF1
----------------------------------------------------
MOT17-02-FRCNN                30.192  35.475  38.515
MOT17-04-FRCNN                48.912  55.096  61.854
MOT17-05-FRCNN                52.755  45.515  55.705
MOT17-09-FRCNN                51.441  50.108  57.038
MOT17-10-FRCNN                51.832  49.648  55.797
MOT17-11-FRCNN                55.501  49.401  55.061
MOT17-13-FRCNN                60.488  58.651  69.884
----------------------------------------------------
COMBINED                      47.406  50.355  56.600
```

Use `--output` to save the full results to a JSON file for later analysis.

---

## Evaluate from Python

Use the Python functions to score inside a notebook or a CI job. `evaluate_mot_sequence` takes one ground-truth file and one predictions file. `evaluate_mot_sequences` takes two directories, like `--gt_dir` and `--predictions_dir`. Both compute only CLEAR unless you pass `metrics`.

This example writes a two-frame sequence, so you can run it as it is:

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from trackers.eval import evaluate_mot_sequence, evaluate_mot_sequences

tmp = TemporaryDirectory()  # keeps the example away from your own files
gt_dir, results_dir = Path(tmp.name, "gt"), Path(tmp.name, "results")
gt_file, results_file = gt_dir / "seq-01/gt/gt.txt", results_dir / "seq-01.txt"
gt_file.parent.mkdir(parents=True)
results_dir.mkdir()
gt_file.write_text("1,1,100,200,50,80,1,1,1.0\n2,1,105,198,50,80,1,1,1.0\n")
results_file.write_text("1,7,100,200,50,80,1,-1,-1,-1\n")

metrics = ["CLEAR", "HOTA", "Identity"]

one = evaluate_mot_sequence(gt_file, results_file, metrics=metrics)
print(one.CLEAR.MOTA, one.Identity.IDF1)  # 0.5 0.6666666666666666

benchmark = evaluate_mot_sequences(gt_dir, results_dir, metrics=metrics)
print(benchmark.sequences["seq-01"].HOTA.HOTA)  # 0.5
print(benchmark.aggregate.CLEAR.MOTA)  # 0.5
print(benchmark.table(columns=["MOTA", "HOTA", "IDF1"]))
```

The scores are fractions, while the printed table shows them as percentages. `benchmark.save("results.json")` writes the same JSON file as `--output`.

If the ground-truth directory mixes `<seq>.txt` files and `<seq>/gt/gt.txt` folders, so that a nested sequence would be skipped, `evaluate_mot_sequences` and `trackers eval` raise an error. Keep one layout, or pass a `seqmap` that lists sequences of one layout.

### Score arrays directly

`compute_clear_metrics`, `compute_hota_metrics`, and `compute_identity_metrics` score per-frame arrays without MOT files. Each takes three lists with one entry per frame: ground-truth IDs, tracker IDs, and a similarity matrix of shape `(num_gt, num_tracker)`.

```python
import numpy as np

from trackers.eval import compute_clear_metrics

gt_ids = [np.array([0, 1]), np.array([0, 1])]
tracker_ids = [np.array([0, 1]), np.array([], dtype=int)]  # nothing tracked in the second frame
similarity_scores = [np.array([[0.9, 0.1], [0.0, 0.8]]), np.empty((2, 0))]

result = compute_clear_metrics(gt_ids, tracker_ids, similarity_scores)
print(result["MOTA"])  # 0.5
```

A frame needs its matrix also when one side is empty: `(num_gt, 0)` without tracker detections, `(0, num_tracker)` without ground truth, and `(0, 0)` without either. `np.array([])` has shape `(0,)` and is rejected. All three functions raise `ValueError` when the lists differ in length or a matrix has the wrong shape for its frame. `box_iou` and `box_ioa` from `trackers.eval` build similarity matrices from boxes, and the [Evals API](../api/evals.md#metrics-from-arrays) lists all the signatures.

---

## CLI Reference

All arguments accepted by `trackers eval`.

Give either `--gt` and `--predictions` for one sequence, or `--gt_dir` and `--predictions_dir` for several.

| Argument            | Description                                                                                                                                        | Values                                              |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `--gt`              | Ground-truth file in MOT format.                                                                                                                   | path                                                |
| `--predictions`     | Tracker predictions file in MOT format. Formerly `--tracker`.                                                                                      | path                                                |
| `--gt_dir`          | Folder with the ground truth of several sequences.                                                                                                 | path                                                |
| `--predictions_dir` | Folder with the tracker predictions of several sequences. Formerly `--tracker_dir`.                                                                | path                                                |
| `--seqmap`          | File that lists the sequences to evaluate. If omitted, all sequences found in `--gt_dir` are evaluated, except those whose name starts with a dot. | path                                                |
| `--metrics`         | Metric families to compute. If omitted, only `CLEAR`.                                                                                              | list of `CLEAR`, `HOTA`, `Identity`                 |
| `--threshold`       | IoU needed for a match in `CLEAR` and `Identity`. If omitted, `0.5`. `HOTA` uses its own range of thresholds.                                      | float, `0` to `1`                                   |
| `--class_config`    | How ground-truth classes are handled. If omitted, `mot17`. `mot20` adds class 6 as a distractor.                                                   | `mot17`, `mot20` (lowercase only), or a JSON object |
| `--columns`         | Metric columns to show. If omitted, all columns of the selected metrics except `CLR_Frames` and `MOTP_sum`.                                        | list of names, such as `'[MOTA,HOTA]'`              |
| `--output`          | Save the results as JSON.                                                                                                                          | path                                                |

- Quote JSON values: `--class_config '{"distractor_classes": [2, 6, 7, 8, 12]}'`.
- Columns that are misspelled or have no value for the selected metrics are skipped with a `UserWarning` that names them. If none remain, the default columns are shown.
