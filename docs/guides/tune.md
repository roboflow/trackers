---
title: Tune Tracker Hyperparameters — Optuna Guide
description: Optimize tracker hyperparameters with the Trackers Tuner class and CLI using Optuna, MOT-format detections, and evaluation metrics like HOTA, MOTA, and IDF1.
---

# Tune Trackers

Use Optuna to tune tracker hyperparameters automatically and maximize your target metric on MOT-format evaluation data.

**What you'll learn:**

- Install tuning dependencies
- Prepare ground truth and detection files for tuning
- Run tuning from CLI and Python
- Save and apply the best parameter set

---

## Install

Install the tuning extra to enable Optuna-based hyperparameter search.

```text
pip install "trackers[tune]"
```

For more options, see the [install guide](install.md).

---

## Prepare Data

The tuner needs matching MOT files for ground truth and detections.

By default, the **first trial** evaluates a baseline parameter set before Optuna samples further combinations. That trial counts toward `--n-trials` / `n_trials`. Set `enqueue_defaults=False` on `Tuner` to disable this behavior.

For each `search_space` key, the baseline uses the tracker's default when it lies within the search space. If you pass a `search_space` range that excludes the default, that parameter is sampled in the first trial and a warning names it; the other defaults are kept. The limits of a `randint` range must be whole numbers.

Options that are not tuned (or differ from `__init__`) are set with `fixed_params` on `Tuner`. They apply to every trial, including the baseline, override the same key in `search_space` if present, and are returned from `run()` merged into the best parameter dict.

Use `fixed_defaults` to hold named parameters at their tracker constructor defaults without copying their values. These parameters are also excluded from the search and returned with the best parameters. If a name appears in both, its explicit `fixed_params` value wins.

=== "Python"

    ```python
    from trackers.tune import Tuner

    # Detection-only BoTSORT (no frames, CMC off)
    tuner = Tuner(
        tracker_id="botsort",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        fixed_params={"enable_cmc": False},
        n_trials=50,
    )

    # BoTSORT with CMC (MOT-style images required)
    tuner = Tuner(
        tracker_id="botsort",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        images_dir="./data/images",
        fixed_params={"enable_cmc": True},
        n_trials=50,
    )
    ```

=== "CLI"

    ```text
    trackers tune \
        --tracker botsort \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --fixed_params '{"enable_cmc": false}'
    ```

### Frame Rate

Tuning runs every sequence at 30 FPS unless you set `frame_rate` yourself. The tuner does not read the frame rate in `seqinfo.ini`. This matters because trackers count `lost_track_buffer` in frames at 30 FPS and scale it to `frame_rate`: tuned at the wrong rate, the value stands for a different time in seconds. One study uses one rate, so tune footage with different frame rates in separate runs.

=== "Python"

    ```python
    from trackers.tune import Tuner

    tuner = Tuner(
        tracker_id="bytetrack",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        fixed_params={"frame_rate": 25.0},
    )
    ```

=== "CLI"

    ```text
    trackers tune \
        --tracker bytetrack \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --fixed_params '{"frame_rate": 25.0}'
    ```

### File Layout

Images are read from `{images_dir}/{sequence}/img1/` using MOT-style stems: 6-digit (`000001.jpg`, MOT17/SportsMOT) or 8-digit (`00000001.jpg`, DanceTrack), plus common extensions (`.jpg`, `.png`, …).

```text
data
├── gt
│   ├── MOT17-02-FRCNN.txt
│   ├── MOT17-04-FRCNN.txt
│   └── ...
└── detections
    ├── MOT17-02-FRCNN.txt
    ├── MOT17-04-FRCNN.txt
    └── ...
```

Each sequence must have matching names in both directories. Detections use `{sequence}.txt`; all selected ground-truth sequences must use the same layout: either `{sequence}.txt` or the `{sequence}/gt/gt.txt` layout of a downloaded dataset.

Detections use MOT format lines, with `id=-1`:

```text
<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,<x>,<y>,<z>
```

Ground-truth lines carry a class and visibility in place of the 3D position, and column 8 is read as the class:

```text
<frame>,<id>,<bb_left>,<bb_top>,<bb_width>,<bb_height>,<conf>,<class>,<visibility>
```

Do not copy the `-1` placeholders from the detection layout into ground truth. Tuning rejects any considered ground-truth row whose class is below `1` and not named in the class configuration (a row with `conf=0` is not considered). For more details on the format and evaluation workflow, see the [evaluation guide](../evaluations/evaluate.md).

### Class Configuration

By default, trials are scored with the `mot17` class rules: only class `1` counts as ground truth. Set `class_config` to use the `mot20` preset or your own classes. It accepts the same values as `trackers eval --class_config`, so use the same setting for tuning and for the final evaluation.

=== "Python"

    ```python
    from trackers.eval import MOTClassConfig
    from trackers.tune import Tuner

    tuner = Tuner(
        tracker_id="bytetrack",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        class_config=MOTClassConfig(scored_classes=(1, 3)),  # or "mot20"
    )
    ```

=== "CLI"

    ```text
    trackers tune \
        --tracker bytetrack \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --class_config '{"scored_classes": [1, 3]}'
    ```

---

## Quickstart

=== "CLI"

    Tune ByteTrack and optimize `HOTA`.

    ```text
    trackers tune \
        --tracker bytetrack \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --objective HOTA \
        --metrics '[CLEAR,HOTA,Identity]' \
        --n_trials 50 \
        --output ./results/bytetrack-best.json
    ```

=== "Python"

    Run the same tuning flow with the `Tuner` class.

    ```python
    from trackers.tune import Tuner

    tuner = Tuner(
        tracker_id="bytetrack",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        objective="HOTA",
        metrics=["CLEAR", "HOTA", "Identity"],
        n_trials=50,
        seed=42,
    )

    best_params = tuner.run()
    print(best_params)
    ```

---

## Tune a Sequence Subset

Use a seqmap file when you want to tune on a specific subset of sequences. Blank lines, lines starting with `#` (indented or not) and a `name` header line are skipped. Every other line is a sequence name, relative to the ground-truth and detection folders. It can include a folder, such as `train/MOT17-02-FRCNN`. An absolute path, a drive letter or `..`, as in `../MOT17-02-FRCNN`, is an error.

```text
# seqmap.txt
MOT17-02-FRCNN
MOT17-04-FRCNN
MOT17-09-FRCNN
```

=== "CLI"

    ```text
    trackers tune \
        --tracker bytetrack \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --seqmap ./seqmap.txt
    ```

=== "Python"

    ```python
    from trackers.tune import Tuner

    tuner = Tuner(
        tracker_id="bytetrack",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        seqmap="./seqmap.txt",
        n_trials=25,
    )

    best_params = tuner.run()
    print(best_params)
    ```

---

## Tune ReID Thresholds

Pass an encoder to BoT-SORT and the search adds `reid_config.appearance_threshold` and `reid_config.proximity_threshold`. Tune the two together: a looser proximity gate usually needs a stricter appearance threshold. To search only these two, hold the other search parameters at BoT-SORT's constructor defaults with `fixed_defaults`. `images_dir` is required, because the encoder reads the frames.

Every trial replays the same detections, so `cache_embeddings=True` embeds each one once and reuses it, which saves most of a study's time. The embeddings then stay in memory for the whole study, about 1 GB per 500k detections, which is why it is off by default.

These examples also need the `reid` extra:

```bash
pip install "trackers[tune,reid]"
```

=== "CLI"

    ```text
    trackers tune \
        --tracker botsort \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --images_dir ./data/images \
        --reid.model fastreid_mot17_sbs50 \
        --fixed_defaults '["lost_track_buffer", "minimum_consecutive_frames", "minimum_iou_threshold_first_assoc", "minimum_iou_threshold_second_assoc", "minimum_iou_threshold_unconfirmed_assoc", "high_conf_det_threshold", "track_activation_threshold", "cmc_downscale"]' \
        --n_trials 20
    ```

=== "Python"

    ```python
    from trackers.tune import Tuner

    motion_defaults = [
        "lost_track_buffer",
        "minimum_consecutive_frames",
        "minimum_iou_threshold_first_assoc",
        "minimum_iou_threshold_second_assoc",
        "minimum_iou_threshold_unconfirmed_assoc",
        "high_conf_det_threshold",
        "track_activation_threshold",
        "cmc_downscale",
    ]

    tuner = Tuner(
        tracker_id="botsort",
        gt_dir="./data/gt",
        detections_dir="./data/detections",
        images_dir="./data/images",
        fixed_params={"reid_model": "fastreid_mot17_sbs50"},
        fixed_defaults=motion_defaults,
        n_trials=20,
        cache_embeddings=True,
    )
    best_params = tuner.run()
    ```

With the cache on, each detection is embedded once and reused by later trials, so the first trial is the slow one. The Python result contains a `ReIDConfig` object and can be passed directly to `BoTSORTTracker`. When loading saved JSON, construct `ReIDConfig(**best_params["reid_config"])` before unpacking it into the tracker.

---

## Use Best Parameters

Apply tuned values by unpacking the saved JSON dictionary into your tracker constructor.

```python
import json

from trackers import ByteTrackTracker

with open("./results/bytetrack-best.json", "r", encoding="utf-8") as f:
    best_params = json.load(f)

tracker = ByteTrackTracker(**best_params)
```

## CLI Reference

All arguments accepted by `trackers tune`.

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
      <td><code>--tracker</code></td>
      <td>Tracker name to tune: <code>sort</code>, <code>bytetrack</code>, <code>ocsort</code>, <code>botsort</code>, or <code>cbiou</code>. <code>mcbyte</code> has no search space and cannot be tuned.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--gt_dir</code></td>
      <td>Directory with ground-truth MOT files (<code>{sequence}.txt</code> or <code>{sequence}/gt/gt.txt</code>).</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--detections_dir</code></td>
      <td>Directory with detection MOT files (<code>{sequence}.txt</code>), one file per sequence.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--objective</code></td>
      <td>Metric to maximize: <code>MOTA</code>, <code>HOTA</code>, or <code>IDF1</code>.</td>
      <td><code>HOTA</code></td>
    </tr>
    <tr>
      <td><code>--n_trials</code></td>
      <td>Number of Optuna trials to run.</td>
      <td><code>100</code></td>
    </tr>
    <tr>
      <td><code>--fixed_params</code></td>
      <td>Tracker constructor kwargs held constant across every trial (JSON object). Applied on top of, and taking priority over, any overlapping <code>search_space</code> key; also merged into the returned best-parameter dict.</td>
      <td>None</td>
    </tr>
    <tr>
      <td><code>--fixed_defaults</code></td>
      <td>Tracker constructor parameter names held at their defaults across every trial (JSON list). Explicit <code>fixed_params</code> values take priority.</td>
      <td>None</td>
    </tr>
    <tr>
      <td><code>--images_dir</code></td>
      <td>MOT-style image root for frame-based features such as CMC. Frames are read from <code>{images_dir}/{sequence}/img1/</code>.</td>
      <td>None</td>
    </tr>
    <tr>
      <td><code>--reid.model</code></td>
      <td>ReID encoder for BoT-SORT: alias, <code>hf://</code> or <code>http(s)://</code> URL, or local path. See the <a href="https://reid.roboflow.com/guides/loading/"><code>reid</code> loading guide</a> for more. Adds <code>reid_config.appearance_threshold</code> and <code>reid_config.proximity_threshold</code> to the search. Requires <code>--images_dir</code>. Also accepts <code>--reid.device</code> and <code>--reid.architecture</code>.</td>
      <td>None</td>
    </tr>
    <tr>
      <td><code>--search_space</code></td>
      <td>Search-space entries that replace or extend the tracker's own for this run (JSON object, same format as the tracker's <code>search_space</code>).</td>
      <td>None</td>
    </tr>
    <tr>
      <td><code>--enqueue_defaults</code></td>
      <td>Evaluate the tracker's default parameters as the first trial before Optuna sampling begins. Negate with <code>--no_enqueue_defaults</code>.</td>
      <td><code>true</code></td>
    </tr>
    <tr>
      <td><code>--metrics</code></td>
      <td>Metric families to compute: <code>CLEAR</code>, <code>HOTA</code>, <code>Identity</code>. The family required by <code>--objective</code> is added automatically.</td>
      <td><code>CLEAR</code></td>
    </tr>
    <tr>
      <td><code>--threshold</code></td>
      <td>IoU threshold used during evaluation matching for <code>CLEAR</code> and <code>Identity</code>. Higher values make scoring stricter, lower values make it more permissive.</td>
      <td><code>0.5</code></td>
    </tr>
    <tr>
      <td><code>--class_config</code></td>
      <td>MOT ground-truth class handling, with the same values as <code>trackers eval --class_config</code>. Presets: <code>mot17</code> and <code>mot20</code> (lowercase only). Also accepts an inline JSON object, e.g. <code>--class_config '{"scored_classes": [1, 3]}'</code>.</td>
      <td><code>mot17</code></td>
    </tr>
    <tr>
      <td><code>--seqmap</code></td>
      <td>Optional path to a sequence map file. When set, only listed sequences are tuned.</td>
      <td>all files in <code>--detections_dir</code></td>
    </tr>
    <tr>
      <td><code>--seed</code></td>
      <td>Random seed for Optuna's TPE sampler (reproducible sampled trials).</td>
      <td>None</td>
    </tr>
    <tr>
      <td><code>--output</code></td>
      <td>Path to save best parameters as JSON.</td>
      <td>None</td>
    </tr>
  </tbody>
</table>
