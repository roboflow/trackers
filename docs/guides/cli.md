---
title: CLI Command Reference — trackers track, eval, tune, inspect
description: One-page reference for every trackers CLI command and subcommand, including the full flag tables for trackers inspect and a link to each command's detailed guide.
---

# CLI Reference

Every command the `trackers` CLI exposes, in one table, plus the full flag reference for `trackers inspect`'s four subcommands — the one part of the CLI with no flag table anywhere else in the docs.

**What you'll learn:**

- Every top-level command and subcommand the CLI exposes
- Where each command's detailed guide and flag table lives
- The full flag reference for `trackers inspect sam` / `cutie` / `mask-manager` / `mcbyte`

---

## Install

Get started by installing the package.

```text
pip install trackers
```

`inspect` subcommands additionally need the `mask` extra — see [Requires the mask extra](#requires-the-mask-extra) below. For more options, see the [install guide](install.md).

---

## Commands

| Command                         | Purpose                                                                                                   | Reference                                                                  |
| ------------------------------- | --------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| `trackers track`                | Run a tracker on a video, webcam, RTSP stream, or image directory.                                        | [Track guide](track.md#cli-reference)                                      |
| `trackers eval`                 | Score tracker output against ground truth with CLEAR, HOTA, and Identity metrics.                         | [Evaluate guide](../evaluations/evaluate.md#cli-reference)                 |
| `trackers download`             | Download MOT benchmark datasets — MOT17 and SportsMOT.                                                    | [Download guide](../evaluations/download.md#cli-reference)                 |
| `trackers tune`                 | Search tracker hyperparameters with Optuna.                                                               | [Tune guide](tune.md#cli-reference)                                        |
| `trackers inspect sam`          | Run SAM mask generation on a single image and save a visualization.                                       | [Below](#inspect-subcommands)                                              |
| `trackers inspect cutie`        | Seed masks with SAM on the first frame, then propagate them with Cutie across a frame range.              | [Below](#inspect-subcommands)                                              |
| `trackers inspect mask-manager` | Run the real `MaskManager` orchestration — initialize, propagate, add, remove — in `manual` or `gt` mode. | [Below](#inspect-subcommands)                                              |
| `trackers inspect mcbyte`       | Compare locked-IoU vs. mask-conditioned McByte on one sequence.                                           | [Below](#inspect-subcommands)                                              |
| `trackers benchmark mcbyte`     | Run McByte over complete benchmark test sets and write MOTChallenge-format results.                       | [Benchmark Runner guide](../evaluations/benchmark-runner.md#cli-reference) |

For a narrative walkthrough of `track`, `eval`, `download`, or `tune`, see their own guides linked above. For `inspect`, see the [Inspect the Mask Pipeline guide](inspect.md) for worked examples — the flag tables below cover the full surface of each subcommand.

Every `trackers` subcommand accepts `--config <file>` to load arguments from a YAML file, and hyphens and underscores are interchangeable in flag names (`--cmc-downscale` and `--cmc_downscale` are the same option). Boolean flags gain a negated `--no_<name>` counterpart. A nested option group (e.g. `--tracker.mask.*`) exposes a `.help` sub-command — `--tracker.mask.help` lists that group's fields without printing the rest of `--help`.

---

## Requires the mask extra

All four `inspect` subcommands need the mask extra, so install it first:

```bash
pip install "trackers[mask]"
```

`inspect sam` builds only SAM. `inspect mcbyte --modes='[locked_iou]'` builds neither SAM nor Cutie and needs only PyTorch from the extra.

Without the extra, the command exits with an install hint rather than a traceback. For more options, see the [install guide](install.md).

---

## Inspect Subcommands

Each tab lists all arguments accepted by that `trackers inspect` subcommand.

=== "sam"

    `trackers inspect sam`

    | Argument        | Description                                                                                               | Values                                    |
    | --------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
    | `--image_path`  | **Required.** Input image.                                                                                | path                                      |
    | `--box`         | **Required.** Boxes to segment. Append with `--box+=...`.                                                 | list of `xyxy` boxes: `'[[x1,y1,x2,y2]]'` |
    | `--output_path` | Where to save the visualization. If omitted, `outputs/inspect/sam/sam_masks.jpg`.                         | path                                      |
    | `--device`      | Device for SAM. `auto` uses CUDA when available, otherwise the CPU. MPS is used only when you ask for it. | `auto`, `cpu`, `cuda`, `mps`              |
    | `--model_type`  | SAM model type. Only `vit_b` has a built-in checkpoint.                                                   | `vit_b`                                   |

=== "cutie"

    `trackers inspect cutie`

    | Argument              | Description                                                                                                         | Values                                    |
    | --------------------- | ------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
    | `--image_dir`         | **Required.** Folder with the input frames.                                                                         | path                                      |
    | `--start_file`        | **Required.** First frame, included.                                                                                | file name                                 |
    | `--end_file`          | **Required.** Last frame, included.                                                                                 | file name                                 |
    | `--box`               | **Required.** Boxes on the first selected frame. Append with `--box+=...`.                                          | list of `xyxy` boxes: `'[[x1,y1,x2,y2]]'` |
    | `--add_at`            | Add a new object from a box on the given frame. Its mask reaches the next frame, as in McByte.                      | list of `filename:x1,y1,x2,y2`            |
    | `--remove_at`         | Remove a mask before the given frame is processed.                                                                  | list of `filename:manual_mask_id`         |
    | `--output_root`       | Folder that gets one folder with a timestamp per run. If omitted, `outputs/inspect/cutie`.                          | path                                      |
    | `--device`            | Device for SAM and Cutie. `auto` uses CUDA when available, otherwise the CPU. MPS is used only when you ask for it. | `auto`, `cpu`, `cuda`, `mps`              |
    | `--sam_model_type`    | SAM model type. Only `vit_b` has a built-in checkpoint.                                                             | `vit_b`                                   |
    | `--cutie_model_type`  | Cutie model type. Only `base-mega` has a built-in checkpoint.                                                       | `base-mega`                               |
    | `--cutie_config_path` | Folder with the Cutie Hydra config. If omitted, the one from the installed Cutie package.                           | path                                      |
    | `--cutie_config_name` | Name of the Cutie Hydra config. If omitted, `eval_config`.                                                          | text                                      |

=== "mask-manager"

    `trackers inspect mask-manager` — `--mode` selects `manual` or `gt`; passing an option that belongs to the other mode is an error.

    | Argument                                 | Description                                                                                                                                                                                        | Values                                    |
    | ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
    | `--image_dir`                            | **Required.** Folder with the frames.                                                                                                                                                              | path                                      |
    | `--mode`                                 | **Required.** `manual` takes boxes and events from the command line, `gt` replays a ground-truth file.                                                                                             | `manual`, `gt`                            |
    | `--start_file`                           | *Manual mode.* First frame.                                                                                                                                                                        | file name                                 |
    | `--end_file`                             | *Manual mode.* Last frame.                                                                                                                                                                         | file name                                 |
    | `--box`                                  | *Manual mode.* Boxes on the first selected frame. Append with `--box+=...`.                                                                                                                        | list of `xyxy` boxes: `'[[x1,y1,x2,y2]]'` |
    | `--add_at`                               | *Manual mode.* Add a tracklet from a box on the given frame.                                                                                                                                       | list of `filename:x1,y1,x2,y2`            |
    | `--remove_at`                            | *Manual mode.* Remove a tracklet. The named frame still shows the mask; it is gone from the next frame.                                                                                            | list of `filename:tracklet_id`            |
    | `--gt_file`                              | *GT mode.* MOT ground-truth file to replay.                                                                                                                                                        | path                                      |
    | `--start_frame`                          | *GT mode.* First frame number.                                                                                                                                                                     | int                                       |
    | `--end_frame`                            | *GT mode.* Last frame number.                                                                                                                                                                      | int                                       |
    | `--tracklet_id`                          | *GT mode.* Tracklets to replay. If omitted, all.                                                                                                                                                   | list of int: `'[3,7]'`, or `'[all]'`      |
    | `--mask_creation_bbox_overlap_threshold` | *GT mode.* A mask is created later while a box with a lower bottom edge covers this share of the box or more. With `0`, no mask is created, also for a box that nothing covers. If omitted, `0.6`. | float, `0` to `1`                         |
    | `--output_root`                          | Folder for the results, saved in `<output_root>/<mode>/<timestamp>/`. If omitted, `outputs/inspect/mask-manager`.                                                                                  | path                                      |
    | `--device`                               | Device for SAM and Cutie. `auto` uses CUDA when available, otherwise the CPU. MPS is used only when you ask for it.                                                                                | `auto`, `cpu`, `cuda`, `mps`              |
    | `--sam_model_type`                       | SAM model type. Only `vit_b` has a built-in checkpoint.                                                                                                                                            | `vit_b`                                   |
    | `--cutie_model_type`                     | Cutie model type. Only `base-mega` has a built-in checkpoint.                                                                                                                                      | `base-mega`                               |
    | `--cutie_config_path`                    | Folder with the Cutie Hydra config. If omitted, the one from the installed Cutie package.                                                                                                          | path                                      |
    | `--cutie_config_name`                    | Name of the Cutie Hydra config. If omitted, `eval_config`.                                                                                                                                         | text                                      |

=== "mcbyte"

    `trackers inspect mcbyte` — options are grouped into nested dataclasses: `--sequence.*`, `--cmc.*`, `--mask.*`.

    | Argument                          | Description                                                                                                                               | Values                                   |
    | --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
    | `--sequence.image_dir`            | **Required.** Folder with the frames.                                                                                                     | path                                     |
    | `--sequence.det_file`             | **Required.** Detection file.                                                                                                             | path                                     |
    | `--sequence.start_frame`          | **Required.** First frame number, included.                                                                                               | int                                      |
    | `--sequence.end_frame`            | **Required.** Last frame number, included.                                                                                                | int                                      |
    | `--sequence.det_format`           | Columns of the detection file. If omitted, `mot_tlwh`. See the notes below.                                                               | `mot_tlwh`, `xyxy`                       |
    | `--sequence.frame_rate`           | Frame rate used to scale the lost-track buffer. If omitted, `30`.                                                                         | float, above `0`                         |
    | `--modes`                         | Configurations to run: `--modes='[locked_iou]'`. If omitted, both.                                                                        | list of `locked_iou`, `mask_conditioned` |
    | `--cmc.enable`                    | Compensate for camera motion in both runs. Off by default.                                                                                | flag                                     |
    | `--cmc.method`                    | Method for camera motion compensation. If omitted, `sparseOptFlow`.                                                                       | `orb`, `sift`, `sparseOptFlow`, `ecc`    |
    | `--cmc.downscale`                 | Shrink frames by this factor for camera motion compensation. If omitted, `6`.                                                             | int, `1` or more                         |
    | `--mask.device`                   | Device for SAM and Cutie in the run with masks. `auto` uses CUDA when available, otherwise the CPU. MPS is used only when you ask for it. | `auto`, `cpu`, `cuda`, `mps`             |
    | `--mask.enable_isolated_matching` | Let masks match isolated pairs whose IoU is above zero but below the normal threshold. Off by default.                                    | flag                                     |
    | `--output_dir`                    | Folder that gets one folder with a timestamp per run, for both configurations. If omitted, `outputs/inspect/mcbyte`.                      | path                                     |

    - `mot_tlwh` columns: `frame,id,left,top,width,height,confidence,...`
    - `xyxy` columns: `frame,x1,y1,x2,y2,confidence`
