---
title: Benchmark Runner — MOT17, SportsMOT, DanceTrack, SoccerNet
description: Run a tracker over complete MOT benchmark test sets and write MOTChallenge-format results per sequence with the trackers benchmark command.
---

# Benchmark Runner

Run a tracker over a complete benchmark test set — MOT17, DanceTrack, SportsMOT, or SoccerNet-tracking — and write one MOTChallenge-format result file per sequence, step by step.

**What you'll learn:**

- Get detection/frame data in place, downloaded or self-supplied
- Point the command at your detection and frame directories
- Select one or more datasets to run
- Read the output layout, including the MOT17 submission files

`trackers benchmark` is a command group, one subcommand per tracker with a benchmark harness. McByte is the only one available today, so every example below reads `trackers benchmark mcbyte`; the steps and the output layout are the same for any harness added later.

!!! note "McByte specifics"

    `trackers benchmark mcbyte` always builds McByte's full SAM + Cutie mask pipeline (`enable_mask_manager=True`), so — unlike the default `McByteTracker()` construction described on the [McByte page](../trackers/mcbyte.md) — both SAM and Cutie must be installed before running this command. See the [optional heavyweight dependencies note](../trackers/mcbyte.md#overview) for install steps.

---

## Step 1 — Get Your Data

| Dataset      | Detection format | Layout note                                                 |
| ------------ | ---------------- | ----------------------------------------------------------- |
| `mot17`      | `xyxy`           | Frame directories use the `<sequence>-FRCNN` suffix.        |
| `dancetrack` | `xyxy`           | —                                                           |
| `sportsmot`  | `xyxy`           | —                                                           |
| `soccernet`  | `mot`            | Detection filenames follow the SoccerNet naming convention. |

`mot17` and `sportsmot` can be fetched directly with `trackers download` — see [Download Datasets](download.md). `dancetrack` and `soccernet` aren't downloadable via that command yet; supply your own `detection_root`/`image_root` directories for those two, pointed at in Step 2.

Each sequence is processed independently with a fresh tracker instance. If a sequence fails, the error is logged and the run continues with the remaining sequences.

---

## Step 2 — Configure Dataset Roots

Every dataset needs a `detection_root` (one detection file per sequence) and an `image_root` (one frame directory per sequence). Neither has a built-in value — supply both per run, either through a `--config` file or inline as JSON with `--dataset_roots`.

=== "CLI"

    Supply roots as JSON on the command line.

    ```text
    trackers benchmark mcbyte --dataset_roots='{"mot17": {"detection_root": "/data/dets", "image_root": "/data/frames"}}'
    ```

=== "Config file"

    A config file is the readable spelling.

    ```yaml
    # run.yaml
    dataset: [mot17]
    dataset_roots:
      mot17:
        detection_root: /data/detections/MOT17/test
        image_root: /data/datasets/MOT17/test
    ```

    ```text
    trackers benchmark mcbyte --config run.yaml
    ```

`detection_root` holds one detection `.txt` file per sequence:

```text
detections/MOT17/test/MOT17-01.txt
detections/dancetrack/test/dancetrack0003.txt
detections/sportsmot/test/v_-9kabh1K8UA_c008.txt
detections/SoccerNet_tracking_2022_test_set_dets/SNMOT-116__det.txt
```

`image_root` holds one directory per sequence, each with an `img1` subdirectory of frames, for every dataset:

```text
datasets/dancetrack/test/
    dancetrack0003/img1/
    dancetrack0009/img1/
    ...
```

MOT17, DanceTrack and SportsMOT detections use `frame,x1,y1,x2,y2,confidence` (XYXY). SoccerNet-tracking detections use the original ground-truth MOT layout, `frame,id,left,top,width,height,confidence,...` — the identity column is ignored, since identities are produced by the tracker.

---

## Step 3 — Select Datasets

Pass `--dataset` as a list to choose which datasets to run. Omit it to run every dataset from Step 1's table.

```text
trackers benchmark mcbyte --dataset='[mot17,soccernet]' --device=cuda
```

A bare repeated `--dataset` overwrites the previous value — use `--dataset+` to append instead:

```text
trackers benchmark mcbyte --dataset+ mot17 --dataset+ soccernet
```

As with every `trackers` subcommand, hyphens and underscores are interchangeable (`--cmc-downscale` and `--cmc_downscale` are the same option), and every boolean flag has a `--no_` negation, e.g. `--no_enable_cmc`.

---

## Step 4 — Run and Read the Output

Results are written under `--output_root`, in one timestamped directory per run (`<timestamp>__isolation` or `<timestamp>__no_isolation`, reflecting `--enable_isolated_mask_matching`), with one subdirectory per dataset and a `run.log` capturing progress and failures.

```text
outputs/mcbyte_benchmarks/
└── 20260807_120000__no_isolation/
    ├── run.log
    └── mot17/
        ├── raw/
        │   ├── MOT17-01.txt
        │   └── ...
        └── submission/
            ├── MOT17-01-FRCNN.txt
            ├── MOT17-01-SDP.txt
            ├── MOT17-01-DPM.txt
            └── ...
```

Each sequence result is first written to a `.partial` file and only replaces the final file on success; use `--skip_existing` to skip a sequence whose result file is already present, and `--keep_partial_results` to keep a failed sequence's `.partial` file instead of deleting it.

### MOT17 submission files

The MOT17 evaluation server expects one result file per detector name (`FRCNN`, `SDP`, `DPM`). Since the tracker is detector-agnostic, `trackers benchmark mcbyte` duplicates each completed sequence's result across all three suffixes under `mot17/submission/`. Seven MOT17 test-sequence numbers (`02`, `04`, `05`, `09`, `10`, `11`, `13`) have no detection file in this benchmark's layout and are never attempted — for these, all three suffixes always get an empty placeholder file. The other seven (`01`, `03`, `06`, `07`, `08`, `12`, `14`) are attempted; if one of them fails, its raw result is missing and no placeholder is written for it — that sequence's submission files are simply absent, and a warning is logged instead.

`trackers benchmark mcbyte` writes raw per-sequence result files, not aggregate scores — it doesn't compute HOTA/IDF1/MOTA itself. Score the output with `trackers eval` (see [Evaluate Trackers](evaluate.md)); published McByte numbers already appear on the [Results](results.md) page.

---

## CLI Reference

All arguments accepted by `trackers benchmark mcbyte`.

| Argument                          | Description                                                                                                         | Values                                                        |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `--config`                        | Configuration file.                                                                                                 | path                                                          |
| `--print_config`                  | Print the configuration after all other arguments are applied, then exit.                                           | flag                                                          |
| `--dataset`                       | Datasets to run: `--dataset='[mot17,soccernet]'`. If omitted, all. `--dataset+` appends instead of replacing.       | list of `mot17`, `dancetrack`, `sportsmot`, `soccernet`       |
| `--dataset_roots`                 | Where the files of each dataset are. Neither root has a built-in value.                                             | for each dataset name, a `detection_root` and an `image_root` |
| `--device`                        | Device for SAM and Cutie. `auto` uses CUDA when available, otherwise the CPU. MPS is used only when you ask for it. | `auto`, `cpu`, `cuda`, `mps`                                  |
| `--enable_isolated_mask_matching` | Let masks match an isolated candidate with low similarity. Off by default.                                          | flag                                                          |
| `--output_root`                   | Folder that gets one folder with a timestamp per run. If omitted, `outputs/mcbyte_benchmarks`.                      | path                                                          |
| `--skip_existing`                 | Skip a sequence that already has a result file. Off by default.                                                     | flag                                                          |
| `--enable_cmc`                    | Compensate for camera motion. On by default; `--no_enable_cmc` turns it off.                                        | flag                                                          |
| `--cmc_method`                    | Method for camera motion compensation. If omitted, `sparseOptFlow`.                                                 | `orb`, `sift`, `sparseOptFlow`, `ecc`                         |
| `--cmc_downscale`                 | Shrink frames by this factor for camera motion compensation. If omitted, `6`.                                       | int, `1` or more                                              |
| `--keep_partial_results`          | Keep the `.partial` file of a failed sequence instead of deleting it. Off by default.                               | flag                                                          |
