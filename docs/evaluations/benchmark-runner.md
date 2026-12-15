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

`trackers benchmark` is a command group, one subcommand per tracker. The steps below describe `trackers benchmark mcbyte`. For McByte++, see [its benchmark examples](#mcbyte-benchmarks); that command reads unzipped sequence directories and also saves visual outputs and timings.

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
trackers benchmark mcbyte --dataset=[mot17,soccernet] --device=cuda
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
      <td><code>--config</code></td>
      <td>Path to a configuration file.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--print_config</code></td>
      <td>Print the configuration after applying all other arguments, then exit.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--dataset</code></td>
      <td>Datasets to run, as a list: <code>--dataset=[mot17,soccernet]</code>. Repeat as <code>--dataset+</code> to append instead of overwrite.</td>
      <td>all datasets</td>
    </tr>
    <tr>
      <td><code>--dataset_roots</code></td>
      <td>Where each dataset's files live, keyed by the same names <code>--dataset</code> selects. Each entry holds a <code>detection_root</code> and an <code>image_root</code>; neither has a built-in value.</td>
      <td>—</td>
    </tr>
    <tr>
      <td><code>--device</code></td>
      <td>Device for SAM + Cutie, e.g. <code>cuda</code>, <code>cpu</code>, or <code>mps</code>. <code>auto</code> resolves to CUDA when available, otherwise CPU; MPS is never auto-selected and must be requested explicitly.</td>
      <td><code>auto</code></td>
    </tr>
    <tr>
      <td><code>--enable_isolated_mask_matching</code></td>
      <td>Match masks in isolation. Negate with <code>--no_enable_isolated_mask_matching</code>.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--output_root</code></td>
      <td>Directory holding one timestamped run directory per run.</td>
      <td><code>outputs/mcbyte_benchmarks</code></td>
    </tr>
    <tr>
      <td><code>--skip_existing</code></td>
      <td>Skip a sequence whose result file is already present. Negate with <code>--no_skip_existing</code>.</td>
      <td><code>false</code></td>
    </tr>
    <tr>
      <td><code>--enable_cmc</code></td>
      <td>Compensate for camera motion. Negate with <code>--no_enable_cmc</code>.</td>
      <td><code>true</code></td>
    </tr>
    <tr>
      <td><code>--cmc_method</code></td>
      <td>Camera-motion compensation method. Options: <code>orb</code>, <code>sift</code>, <code>sparseOptFlow</code>, <code>ecc</code>.</td>
      <td><code>sparseOptFlow</code></td>
    </tr>
    <tr>
      <td><code>--cmc_downscale</code></td>
      <td>Frame downscale factor applied before compensation.</td>
      <td><code>6</code></td>
    </tr>
    <tr>
      <td><code>--keep_partial_results</code></td>
      <td>Keep the <code>.partial</code> file a failed sequence leaves behind instead of deleting it. Negate with <code>--no_keep_partial_results</code>.</td>
      <td><code>false</code></td>
    </tr>
  </tbody>
</table>

## McByte++ benchmarks

`trackers benchmark mcbyteplusplus` (also available as `trackers benchmark mcbyte++`) runs one dataset per invocation. Use the same common configuration with the appropriate image and detection paths for SoccerNet, MOT17, DanceTrack or SportsMOT. The examples below show those layouts and how to select visual outputs.

### SoccerNet with oracle detections

Install `trackers[edgetam]` and point `--dataset_root` at the unzipped **test** directory. Each sequence must contain `seqinfo.ini`, `img1/`, and `det/det.txt`. Ground-truth files are reserved for separate evaluation and are not read by this command. Oracle detections supply boxes with confidence set to 1.0; input identity columns are ignored.

The [common benchmark config](https://github.com/roboflow/trackers/blob/develop/src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json) ([download JSON](https://raw.githubusercontent.com/roboflow/trackers/develop/src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json)) provides shared settings for all four datasets. Supply the dataset name, input paths and visual sequence selection through CLI arguments. From a repository checkout:

```bash
trackers benchmark mcbyteplusplus \
    --config src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json \
    --dataset soccernet \
    --dataset_root /path/to/SoccerNet/tracking/test \
    --visual_sequences '[SNMOT-116,SNMOT-128]' \
    --output_root outputs/mcbyteplusplus_benchmarks/soccernet_on
```

This saves text results for all discovered `SNMOT-*` directories and annotated frames for SNMOT-116 and SNMOT-128. For a short CPU trial, add `--sequences '[SNMOT-116]' --visual_sequences '[SNMOT-116]' --max_frames 10 --edgetam.device cpu` instead. Omit `--max_frames` for complete sequences. Every declared frame is processed, including frames without detections; sequence length and playback FPS come from `seqinfo.ini` (25 FPS for SoccerNet).

EdgeTAM masks are always enabled. The `--edgetam.*`, `--cmc.*` and `--tracker.*` groups expose the same options as the [McByte++ inspector](../guides/inspect.md#inspect-mcbyte-with-oracle-detections). The benchmark example selects conditional sparse optical flow at downscale 4, with EdgeTAM sessions bounded to 200 images and mask refreshing and exclusion enabled. The CLI default method remains ORB when no method is supplied. Conditional CMC supports all four methods; use `--cmc.conditional false` to select the shared regular CMC implementation for the chosen method. Configurations record the selected mode and acceptance thresholds. A fresh tracker is constructed for each sequence and reset on exit.

Long-term re-ID is optional; the common JSON does not select a model. Add `--reid.model mcbyteplusplus_sports` to any dataset command below to use the GTA-link sports encoder used by the original McByte++. Install `trackers[reid]` as well, and select its inference device with `--reid.device cpu` or `--reid.device cuda`.

The encoder converts person crops into appearance feature vectors. Its weights are loaded once for the benchmark invocation and reused for each sequence. Each sequence still gets independent tracking state: public IDs, pending observations and the **gallery** of terminated identities and their appearance features are cleared between sequences, so people are never joined across videos.

Configure feature sampling, identity joining and historical output with `--tracker.reid_joining_config.*`; for example, `--tracker.reid_joining_config.minimum_cosine_similarity 0.8` sets the minimum appearance similarity for a join. In the common JSON, `reid_joining_config: null` means “use the default joining configuration if a model is selected.” It does not turn off feature-occlusion filtering or buffering. With no model selected, long-term re-ID remains disabled.

Once a re-ID model is selected, two enabled-by-default policies can skip new appearance features: strong estimated camera motion affects all subjects on that image, while box overlap can identify individual subjects as occluded. For affected new tracklets, paused steps also stop counting toward the decision deadline: they get more time to reconnect to a terminated identity before receiving a new ID. Features already collected can still support a join. Tracking, mask propagation and lost-track expiry continue normally.

Keep **historical buffering** enabled for complete trajectories: it stores observations returned with pending live ID `-1`, then supplies those earlier observations with their original frame numbers and final IDs after the identity decision. Without buffering, observations skipped while pending cannot be recovered, and a long pause can remove a substantial part of a trajectory from text output.

The camera-motion policy uses `--tracker.enable_reid_camera_motion_pause true` and a displacement threshold of `0.02` of the image diagonal. The subject-occlusion policy uses `--tracker.reid_joining_config.enable_feature_occlusion_filter true` and `--tracker.reid_joining_config.pause_reconnection_on_occlusion true`, with foreground-box overlap threshold `0.6`. If both reasons apply, that step extends the deadline only once. The [tracker guide](../trackers/mcbyteplusplus.md#re-id-feature-extraction-pauses-for-subject-occlusion) explains the checks and how to disable them. When using re-ID with regular CMC (`--cmc.conditional false`), also pass `--tracker.enable_reid_camera_motion_pause false`, because that pause requires the conditional CMC signal. Saved configurations containing explicit OFF values retain them when replayed.

The command automatically writes current observations with final, nonnegative IDs and collects previously pending observations as soon as their IDs are resolved. It never writes the live `-1` placeholders. After the last frame of each sequence, it calls `finish()` once: remaining pending tracklets receive new IDs, and their buffered observations are written with those IDs. If historical rows were added, the command sorts the MOT records by frame so that recovered early observations appear in chronological order.

Visual frames show the identities known during processing; earlier images are not rerendered after a later identity decision. Saved configurations and reports include the re-ID settings and model provenance. Feature extraction and joining are included in the timed tracker update. See [the output contract and model details](../trackers/mcbyteplusplus.md#optional-long-term-re-identification).

For a positive lost-track buffer, the effective limit is `ceil(tracker_frame_rate / reference_fps * lost_track_buffer)`, where `reference_fps` is the fixed normalization rate of **30 FPS** and `lost_track_buffer` is expressed in frames at that rate. For example, a **25 FPS** tracker rate and buffer setting of **36** give `ceil(25 / 30 * 36) = 30` processed frames. An explicit zero buffer keeps a zero-frame limit.

The benchmark example sets `tracker_frame_rate=30` and `tracker.lost_track_buffer=30`, retaining the original McByte++'s **30-frame** lost-track limit on every dataset. This corresponds to 1.2 seconds of SoccerNet's 25 FPS video. The rate override changes the tracker's time reference, not image selection or playback FPS. Without the override, the benchmark uses each sequence's native FPS; a buffer setting of `30` then gives SoccerNet a 25-frame limit.

The source and download links follow the `develop` branch. For an older installation, select its matching release tag on GitHub. With an installed package and no checkout, download the common JSON and pass its local path to `--config`; this example file is not included in the installed package. Replace the dataset path in either case. The separate SoccerNet inspection JSON has a different command schema; use `mcbyteplusplus-common.json` for this benchmark command.

For the variant with both mask refreshing and exclusion set as OFF, append `--tracker.enable_mask_refresh false --tracker.enable_mask_trust_filter false`. Both flags must be disabled: turning off refreshing alone leaves the mask-trust filter active. Keep the buffer and other settings unchanged when comparing the variants. To use conditional ORB, append `--cmc.method orb`.

Each run creates a timestamped directory:

```text
outputs/mcbyteplusplus_benchmarks/soccernet_on/<timestamp>/
├── config.json              # reusable CLI settings, resolved device/revision
├── run.json                 # per-sequence and pooled timing, warnings, status
├── run.log                  # library diagnostics, including any OOM fallbacks
├── results/
│   ├── SNMOT-116.txt         # ten-column MOT results; original frame numbers
│   └── ...
└── frames/
    ├── SNMOT-116/
    │   ├── 000001.jpg       # masks, boxes, IDs and exclusion status
    │   └── ...
    └── ...
```

Annotated JPEGs are enabled by default (`--save_frames true`), with one image per processed frame under `frames/<sequence>/`. Videos are disabled by default; `--save_video true` additionally writes `videos/<sequence>.mp4`. To save only text results and reports, use `--save_frames false --save_video false`; with both visual options off, the command skips drawing entirely. The CLI beta notice remains visible; captured Python warnings are saved in `run.json`.

Use `--visual_sequences '[SNMOT-116,SNMOT-128]'` to restrict enabled visual outputs to those sequences while retaining text results for every sequence. This differs from `--sequences`, which restricts tracking itself. An empty visual list (`[]`) disables all visuals; the default (`null`) includes every selected sequence.

### MOT17, DanceTrack and SportsMOT with YOLOX detections

Select `--dataset mot17`, `dancetrack` or `sportsmot` and supply `--detection_root`. Each detection file must be named `<sequence>.txt` and contain `frame,x1,y1,x2,y2,confidence`. The command preserves these confidences and processes every frame declared in `seqinfo.ini` in source order, without resampling or real-time pacing. Native FPS determines video playback and, unless overridden, the tracker's reference frame rate. The command never reads ground-truth files.

MOT17 uses canonical names such as `MOT17-01` for detection files, sequence selection and results. Image folders may include `-FRCNN`, `-DPM` or `-SDP`; duplicate videos are processed once, preferring FRCNN when available. Completed results are also copied into `submission/` under all three suffixes (21 files for the seven test videos). DanceTrack and SportsMOT retain their original sequence names.

### Shared configuration for all four datasets

The [common benchmark config](https://github.com/roboflow/trackers/blob/develop/src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json) ([download JSON](https://raw.githubusercontent.com/roboflow/trackers/develop/src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json)) explicitly lists every field in the `cmc`, `edgetam` and `tracker` groups: conditional sparse optical flow at downscale 4, mask refreshing and exclusion ON, the pinned EdgeTAM model on CUDA with 200-image sessions, and a 30-frame lost-track budget. It also sets the shared frame-limit and output options. The dataset name, input paths and visual sequence selection are supplied through the command line. The same JSON is used for all four datasets, with one command invocation per dataset.

The commands below illustrate different dataset paths and visual-sequence selections for variety; the shared tracker settings remain the same. Each command runs one complete test split, writes text results for every discovered sequence, and saves annotated frames for the specified visual sequences. Replace the placeholder paths with existing dataset and detection directories. Run the commands one after another to process all four datasets. With an installed package and no checkout, download the common JSON and replace `--config` with its local path.

**SoccerNet — visual outputs for SNMOT-116 and SNMOT-128:**

```bash
trackers benchmark mcbyteplusplus \
    --config src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json \
    --dataset soccernet \
    --dataset_root /path/to/SoccerNet/tracking/test \
    --visual_sequences '[SNMOT-116,SNMOT-128]' \
    --output_root outputs/mcbyteplusplus_benchmarks/soccernet_on
```

**MOT17 — visual outputs for all seven test sequences:**

```bash
trackers benchmark mcbyteplusplus \
    --config src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json \
    --dataset mot17 \
    --dataset_root /path/to/MOT17/test \
    --detection_root /path/to/detections/mot17/test \
    --visual_sequences '[MOT17-01,MOT17-03,MOT17-06,MOT17-07,MOT17-08,MOT17-12,MOT17-14]' \
    --output_root outputs/mcbyteplusplus_benchmarks/mot17_on
```

**DanceTrack — visual outputs for dancetrack0003 and dancetrack0091:**

```bash
trackers benchmark mcbyteplusplus \
    --config src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json \
    --dataset dancetrack \
    --dataset_root /path/to/dancetrack/test \
    --detection_root /path/to/detections/dancetrack/test \
    --visual_sequences '[dancetrack0003,dancetrack0091]' \
    --output_root outputs/mcbyteplusplus_benchmarks/dancetrack_on
```

**SportsMOT — visual outputs for three selected test sequences:**

```bash
trackers benchmark mcbyteplusplus \
    --config src/trackers/cli/benchmark/configs/mcbyteplusplus-common.json \
    --dataset sportsmot \
    --dataset_root /path/to/SportsMOT/test \
    --detection_root /path/to/detections/sportsmot/test \
    --visual_sequences '[v_-9kabh1K8UA_c008,v_-hhDbvY5aAM_c001,v_2Dnx8BpgUEs_c003]' \
    --output_root outputs/mcbyteplusplus_benchmarks/sportsmot_on
```

For the OFF variant, append `--tracker.enable_mask_refresh false --tracker.enable_mask_trust_filter false` and choose an output root ending in `_off`. The common JSON leaves `visual_sequences` unspecified; omitting that CLI argument saves visuals for every processed sequence. Use `--visual_sequences '[]'` for text outputs and reports only.

These commands enable masks and conditional CMC. To reproduce the complete long-term re-ID reference, also append `--reid.model mcbyteplusplus_sports`. The model selection enables the default similarity threshold of 0.8, historical buffering, and both pauses for re-ID feature extraction and pending identity decisions (strong camera motion and subject occlusion). The common JSON deliberately leaves the model unspecified. For a dataset-trained alternative, replace the model name with the corresponding `osnet_x1_0_*` alias. See [McByte++ re-ID models and joining thresholds](mcbyteplusplus.md) for scores and interpretation; those Roboflow-trained model results have **only an indicative character**.

The common JSON sets the following values to reproduce the original McByte++'s **30-frame lost-track buffer on every dataset**:

```bash
--tracker_frame_rate 30 --tracker.lost_track_buffer 30
```

`--tracker_frame_rate` overrides only the reference FPS passed to the tracker. Its default, `null`, uses the sequence's native FPS. Every input image is still processed once, without timestamps or resampling, and saved videos retain their native playback FPS. Each sequence's report records the native `frame_rate`, the `tracker_frame_rate`, and the tracker's actual `effective_lost_track_buffer_frames`. Setting `lost_track_buffer=36` with native FPS gives 30 frames at 25 FPS, but gives different frame budgets at other frame rates.

Each annotated image has colored masks and tracked boxes with ID labels. A fixed, left-aligned panel in the top-left corner shows the tracker name, original frame number, current output track IDs, internal mask-owner IDs and excluded mask IDs. Raw masks remain visible even when excluded from association, making the exclusion status useful for debugging.

**Timing definitions:**

These measurements show throughput on the machine used for the run. FPS depends on the GPU type, available CPU resources, software and settings, and whether inference runs on a GPU or CPU. Compare timings only with those conditions in mind; they are not a hardware-independent tracker speed.

- `tracking_fps` is completed frames divided by the sum of their `tracker.update()` times. It includes CMC, EdgeTAM generation/propagation, additions, removals, refreshes and session rollover. CUDA/MPS work is synchronized before and after each update. The first update is included; there is no discarded warm-up.
- `end_to_end_fps` divides completed frames by the total run time, including model loading, detection-file reading, image decoding, rendering, writing outputs and tracker reset. The report also records model-loading time separately per sequence.
- Pooled tracking FPS uses **total frames / total tracking seconds**, not the mean of per-sequence FPS. Precomputed detections mean there is no detector inference in either measurement. Hardware, software versions, model revision and settings are recorded for comparison.

Results retain `.partial` names until the sequence succeeds. A failed sequence is recorded and the remaining sequences continue; the command exits nonzero if any fail. Ctrl-C preserves completed outputs, partial files and the run report. After interruption or a processing error, buffered re-ID history from successfully returned updates is finalized when possible before the result file closes; an update that failed before returning is excluded. A finalization failure is reported without replacing the original processing error. The sequence remains incomplete. Failed sequences are excluded from pooled tracking FPS, so an incomplete run must not be reported as a full-test-set result. `all_discovered_sequences_completed` is true only when every discovered sequence completed its full declared length; this is a check against the supplied directory, not an independent check that the download contains the official complete split.

Check completion and `run.log` before evaluating HOTA, IDF1 and MOTA from `results/*.txt` with the SoccerNet ground truth. The tracker retains its OOM fallback, so any logged fallback must be considered when interpreting quality and speed. The benchmark command itself does not calculate these metrics. Replay the saved configuration with `trackers benchmark mcbyteplusplus --config <run>/config.json`; command-line options can override it, and replay creates a new output directory.

Run `trackers benchmark mcbyteplusplus --help` for all options.
