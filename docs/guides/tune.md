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

For each `search_space` key, the baseline uses the tracker's default when it lies within the search space. If you pass a `search_space` range that excludes the default, that parameter is sampled in the first trial and a warning names it; the other defaults are kept. The limits of a `randint` range must be whole numbers. Fractional limits are deprecated: they are cut to whole numbers with a warning, and raise from 2.10.0.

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
        objective="HOTA",
        class_config=MOTClassConfig(scored_classes=(1, 3)),  # or "mot20"
    )
    ```

=== "CLI"

    ```text
    trackers tune \
        --tracker bytetrack \
        --gt_dir ./data/gt \
        --detections_dir ./data/detections \
        --objective HOTA \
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

Without a seqmap, the tuner uses every `*.txt` file directly in the detections folder, except hidden files. It does not search subfolders: beside files at the top level, a nested one such as `train/MOT17-02-FRCNN.txt` is left out without a message. To tune on nested sequences, list every sequence you want in a seqmap.

Use a seqmap file as well when you want to tune on a specific subset of sequences. Blank lines, lines starting with `#` (indented or not) and a `name` header line are skipped. Every other line is a sequence name, relative to the ground-truth and detection folders. It can include a folder, such as `train/MOT17-02-FRCNN`. An absolute path, a drive letter or a `..` that leads out of the folder, as in `../MOT17-02-FRCNN`, is an error, and so is a part made only of dots and spaces, such as `...`. A `..` that stays inside is deprecated: it warns, and raises from 2.10.0.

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
        --objective HOTA \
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
        objective="HOTA",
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

| Argument             | Description                                                                                                                          | Values                                              |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------- |
| `--tracker`          | **Required.** Tracker to tune. `mcbyte` has no search space and cannot be tuned.                                                     | `sort`, `bytetrack`, `ocsort`, `botsort`, `cbiou`   |
| `--gt_dir`           | **Required.** Ground-truth MOT files, as `{sequence}.txt` or `{sequence}/gt/gt.txt`.                                                 | path                                                |
| `--detections_dir`   | **Required.** Detection MOT files, one `{sequence}.txt` per sequence.                                                                | path                                                |
| `--objective`        | Metric to maximize. If omitted, `HOTA`.                                                                                              | `MOTA`, `HOTA`, `IDF1`                              |
| `--n_trials`         | Number of Optuna trials. If omitted, `100`.                                                                                          | int, `1` or more                                    |
| `--search_space`     | Entries that replace or extend the search space of the tracker, in the same format.                                                  | JSON object                                         |
| `--fixed_params`     | Tracker parameters held at these values in every trial. They win over `--search_space` and are part of the returned best parameters. | JSON object                                         |
| `--fixed_defaults`   | Tracker parameters held at their defaults in every trial. `--fixed_params` wins over it.                                             | JSON list of names                                  |
| `--enqueue_defaults` | Try the defaults first. One outside the search space is sampled instead. On by default; `--no_enqueue_defaults` turns it off.        | flag                                                |
| `--images_dir`       | Image root for features that need frames, such as CMC. Frames are read from `{images_dir}/{sequence}/img1/`.                         | path                                                |
| `--reid.model`       | ReID model for BoT-SORT. Requires `--images_dir`. See the notes below.                                                               | model alias, `hf://` or `http(s)://` URL, or path   |
| `--metrics`          | Metric families to compute. If omitted, `CLEAR`. The family that `--objective` needs is added automatically.                         | list of `CLEAR`, `HOTA`, `Identity`                 |
| `--threshold`        | IoU needed for a match in `CLEAR` and `Identity`. If omitted, `0.5`. Higher values make scoring stricter.                            | float, `0` to `1`                                   |
| `--class_config`     | How ground-truth classes are handled, as in `trackers eval`. If omitted, `mot17`.                                                    | `mot17`, `mot20` (lowercase only), or a JSON object |
| `--seqmap`           | File that lists the sequences to tune on. If omitted, all `*.txt` files directly in `--detections_dir`, except hidden ones.          | path                                                |
| `--seed`             | Random seed, to sample the same trials again.                                                                                        | int, `0` or more                                    |
| `--output`           | Save the best parameters as JSON.                                                                                                    | path                                                |

- `--reid.model` adds `reid_config.appearance_threshold` and `reid_config.proximity_threshold` to the search. `--reid.device` and `--reid.architecture` work too. See the [`reid` loading guide](https://reid.roboflow.com/guides/loading/).
- Quote JSON values: `--class_config '{"scored_classes": [1, 3]}'`.
