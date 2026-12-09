---
title: Tracker Comparison — MOT Benchmark Results
description: Side-by-side MOT benchmark comparison of SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte, and McByte++ on MOT17, DanceTrack, SportsMOT, and SoccerNet — HOTA, IDF1, MOTA with default and tuned parameters.
---

# Tracker Comparison

**McByte++ (McByteV2)** is available as `McByteV2Tracker` in Python and `mcbytev2` on the CLI.

This page shows head-to-head performance of SORT, ByteTrack, OC-SORT, C-BIoU, BoT-SORT, McByte, and McByte++ on standard MOT benchmarks. Results are shown with default parameters and with parameter-tuned configurations found via grid search. McByte is reported at default parameters only (mask-conditioned association enabled); it is designed to require no per-dataset tuning, so there is no Tuned row. McByte++ is also reported with one common reference configuration across datasets: EdgeTAM masks with refreshing/exclusion, conditional sparse optical flow at downscale 4, the original sports re-ID model at similarity 0.8, historical buffering, and both feature-extraction/deadline pauses enabled. The reference explicitly enables masks, selects the re-ID model and changes CMC from its default ORB method to sparse optical flow; refreshing, exclusion, buffering and both pause policies then use their enabled defaults. See [McByte++ re-ID configurations](mcbytev2.md); dataset-trained model results are supplementary and have **only an indicative character**. BoT-SORT + ReID is shown at library defaults in the Default tabs, with the default encoder `fastreid_mot17_sbs50` throughout; its Tuned rows show the best test result among the configurations in the [ReID guide](../guides/reid.md#results), each with an encoder trained on that dataset: `osnet_x1_0` fine-tuned on the SportsMOT, SoccerNet and DanceTrack train splits, and on MOT17 `fastreid_mot17_sbs50`, which the BoT-SORT authors trained on MOT17.

!!! info "Benchmark version"

    Results use **trackers v2.6.0** (released 2026-08-03), except the BoT-SORT + ReID rows, which were produced in v2.7.0, the release that adds appearance association. McByte++ rows come from the long-term-joining implementation in [PR #677](https://github.com/roboflow/trackers/pull/677), using the reference configuration described above. Existing rows retain their original evaluation versions. Detections are from YOLOX (MOT17, SportsMOT, DanceTrack) or ground-truth oracle boxes (SoccerNet). Parameters were tuned via grid search on held-out splits, and the ReID thresholds with [`trackers tune`](../guides/tune.md#tune-reid-thresholds). See [Methodology](methodology.md) for details.

    v2.6.0 changed all trackers' lost-track lifecycle from exclusive (`time_since_update < maximum_frames_without_update`) to inclusive (`<=`) boundary semantics, so confirmed tracks now survive one additional missed frame. Expect small IDSW/HOTA shifts versus earlier versions even for trackers whose parameters didn't change — see the [Changelog](../changelog.md) for details.

!!! note "Benchmark methodology"

    Results measured using YOLOX detections (MOT17, SportsMOT, DanceTrack) or oracle ground-truth boxes (SoccerNet) with default and grid-searched parameters. Performance varies across detectors — see [Detection Quality Matters](../guides/detection-quality.md) for the impact of detector quality on tracking metrics.

## [MOT17](https://arxiv.org/abs/1603.00831)

Pedestrian tracking with crowded scenes and frequent occlusions. Strongly tests re-identification and identity stability.

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/mot17-ground-truth-poster.webp" aria-label="MOT17 ground-truth annotations">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/datasets/MOT17_MOT17-04-DPM-1280x720.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>Visualization of ground-truth annotations for MOT17.</small></p>

!!! info

    Parameters were tuned on the validation set. Results are reported on the test set via Codabench submission. Detections come from a YOLOX model. The BoT-SORT row is geometry and CMC only; BoT-SORT + ReID adds the encoder named under the table. The [ReID guide](../guides/reid.md#results) carries both fusion methods and the generic and fine-tuned encoders side by side.

=== "Default"

    Results using default tracker parameters, with the explicit McByte++ reference setup described above. The BoT-SORT + ReID row is BoT-SORT at library defaults with the default `fastreid_mot17_sbs50` encoder, BoT-SORT's own ReID model trained on MOT17 pedestrian crops (see [encoders](../guides/reid.md#choosing-an-encoder)).

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   58.4   |   69.9   |   67.2   |
    |    ByteTrack    |   60.1   |   73.2   |   74.1   |
    |     OC-SORT     |   61.9   |   76.4   |   76.0   |
    |     C-BIoU      |   63.0   |   79.1   |   77.4   |
    |    BoT-SORT     |   63.7   |   78.7   | **79.2** |
    | BoT-SORT + ReID |   63.9   |   78.9   | **79.2** |
    |     McByte      | **64.1** | **79.7** |   79.1   |
    |    McByte++     |   61.5   |   75.4   |   79.1   |

    <!-- BENCH-XREF canonical:this-table id=mot17-default
         SORT row      -> docs/trackers/sort.md (table), docs/index.md (Algorithms table + L13 headline not from this row), README.md (Algorithms table)
         ByteTrack row -> docs/trackers/bytetrack.md (table), docs/index.md (L13 headline + Algorithms table), README.md (Algorithms table)
         OC-SORT row   -> docs/trackers/ocsort.md (table), docs/index.md (L13 headline + Algorithms table), README.md (Algorithms table)
         BoT-SORT row  -> docs/trackers/botsort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table), docs/trackers/mcbyte.md (BoT-SORT row, "MOT17" tab)
         C-BIoU row    -> docs/trackers/cbiou.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         McByte row    -> docs/trackers/mcbyte.md (McByte row, "MOT17" tab), docs/index.md (Algorithms table + FAQ dataset-specific leader claim), README.md (Algorithms table)
         BoT-SORT + ReID row -> docs/index.md (Algorithms table), README.md (Algorithms table)
         Change any cell above -> update every listed location + re-check FAQ leader claim still true.
         McByte++ row -> docs/trackers/mcbytev2.md, docs/evaluations/mcbytev2.md (original-model row), docs/index.md and README.md (HOTA).
         -->

=== "Tuned"

    Results after grid search over tracker parameters.

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   60.4   |   72.5   |   75.8   |
    |    ByteTrack    |   60.5   |   72.7   |   76.1   |
    |     OC-SORT     |   62.0   |   76.5   |   77.3   |
    |     C-BIoU      |   63.0   |   79.1   |   77.4   |
    |    BoT-SORT     |   63.8   |   78.7   | **79.4** |
    | BoT-SORT + ReID | **64.6** | **79.9** | **79.4** |

    <!-- BENCH-XREF canonical:this-table id=mot17-tuned
         BoT-SORT row        -> docs/guides/reid.md (Results, both tabs, BoT-SORT row, HOTA/IDF1/MOTA)
         BoT-SORT + ReID row <- copied FROM docs/guides/reid.md (best test row across its tabs); its HOTA
                                also appears in the README.md and docs/index.md BoT-SORT + ReID footnote
         Change any cell above -> update every listed location. -->

    Tuned configuration for each tracker. The ReID row uses `fastreid_mot17_sbs50`, trained on MOT17 by the BoT-SORT authors, with `reid_config.fusion="adaptive"`: the best MOT17 test result in the [ReID guide](../guides/reid.md#results). It was chosen on test; on val-half, `botsort` scored 0.10 higher.

    ```yaml
    SORT:
      lost_track_buffer: 10
      track_activation_threshold: 0.75
      minimum_consecutive_frames: 2
      minimum_iou_threshold: 0.3

    ByteTrack:
      lost_track_buffer: 10
      track_activation_threshold: 0.7
      minimum_consecutive_frames: 1
      minimum_iou_threshold: 0.3
      high_conf_det_threshold: 0.5

    OC-SORT:
      lost_track_buffer: 30
      minimum_iou_threshold: 0.3
      minimum_consecutive_frames: 3
      direction_consistency_weight: 0.2
      high_conf_det_threshold: 0.4
      delta_t: 1

    BoT-SORT:
      lost_track_buffer: 30
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.2
      minimum_iou_threshold_second_assoc: 0.5
      minimum_iou_threshold_unconfirmed_assoc: 0.2
      high_conf_det_threshold: 0.5
      track_activation_threshold: 0.6
      enable_cmc: true
      cmc_method: sparseOptFlow

    C-BIoU:
      lost_track_buffer: 30
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.2
      minimum_iou_threshold_second_assoc: 0.5
      minimum_iou_threshold_unconfirmed_assoc: 0.3
      high_conf_det_threshold: 0.6
      track_activation_threshold: 0.7
      buffer_ratio_first: 0.3
      buffer_ratio_second: 0.5

    BoT-SORT + ReID:
      reid_model: fastreid_mot17_sbs50
      reid_config.fusion: adaptive
      reid_config.appearance_weight: 1.908
      reid_config.adaptive_weight_cap: 0.545
      reid_config.appearance_threshold: 0.3095
      reid_config.proximity_threshold: 0.772
      minimum_iou_threshold_first_assoc: 0.846
    ```

## [SportsMOT](https://arxiv.org/abs/2304.05170)

Sports broadcast tracking with fast motion, camera pans, and similar-looking targets. Tests association under speed and appearance ambiguity.

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/sportsmot-ground-truth-poster.webp" aria-label="SportsMOT ground-truth annotations">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/datasets/SportsMOT_v_-6Os86HzwCs_c001-1280x720.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>Visualization of ground-truth annotations for SportsMOT.</small></p>

!!! info

    Parameters were tuned on the validation set. Results are reported on the test set via Codabench submission. Detections come from a YOLOX model.

=== "Default"

    Results using default tracker parameters, with the explicit McByte++ reference setup described above. The BoT-SORT + ReID row is BoT-SORT at library defaults with the default `fastreid_mot17_sbs50` encoder, BoT-SORT's own ReID model trained on MOT17 pedestrian crops (see [encoders](../guides/reid.md#choosing-an-encoder)).

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   70.8   |   68.9   |   95.5   |
    |    ByteTrack    |   73.0   |   72.5   |   96.4   |
    |     OC-SORT     |   71.7   |   71.4   |   95.0   |
    |     C-BIoU      |   73.1   |   72.6   |   96.7   |
    |    BoT-SORT     |   73.8   |   73.4   |   96.9   |
    | BoT-SORT + ReID |   75.5   |   75.2   | **97.0** |
    |     McByte      |   76.5   |   76.9   | **97.0** |
    |    McByte++     | **79.8** | **83.5** | **97.0** |

    <!-- BENCH-XREF canonical:this-table id=sportsmot-default
         SORT row      -> docs/trackers/sort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         ByteTrack row -> docs/trackers/bytetrack.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         OC-SORT row   -> docs/trackers/ocsort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         BoT-SORT row  -> docs/trackers/botsort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table), docs/trackers/mcbyte.md (BoT-SORT row, "SportsMOT" tab)
         C-BIoU row    -> docs/trackers/cbiou.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         McByte row    -> docs/trackers/mcbyte.md (McByte row, "SportsMOT" tab), docs/index.md (Algorithms table + FAQ dataset-specific leader claim), README.md (Algorithms table)
         BoT-SORT + ReID row -> docs/index.md (Algorithms table), README.md (Algorithms table)
         Change any cell above -> update every listed location + re-check FAQ leader claim still true.
         McByte++ row -> docs/trackers/mcbytev2.md, docs/evaluations/mcbytev2.md (original-model row), docs/index.md and README.md (HOTA).
         -->

=== "Tuned"

    Results after grid search over tracker parameters.

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   72.9   |   73.0   |   95.8   |
    |    ByteTrack    |   73.3   |   73.5   |   95.9   |
    |     OC-SORT     |   74.0   |   75.4   |   95.6   |
    |     C-BIoU      |   73.1   |   72.6   |   96.7   |
    |    BoT-SORT     |   74.1   |   74.0   | **96.9** |
    | BoT-SORT + ReID | **77.8** | **78.5** | **96.9** |

    <!-- BENCH-XREF canonical:this-table id=sportsmot-tuned
         BoT-SORT row        -> docs/guides/reid.md (Results, both tabs, BoT-SORT row, HOTA/IDF1/MOTA)
         BoT-SORT + ReID row <- copied FROM docs/guides/reid.md (best test row across its tabs); its HOTA
                                also appears in the README.md and docs/index.md BoT-SORT + ReID footnote
         Change any cell above -> update every listed location. -->

    Tuned configuration for each tracker. The ReID row uses `osnet_x1_0_sportsmot`, an OSNet x1.0 fine-tuned on SportsMOT train (see [encoders](../guides/reid.md#choosing-an-encoder)).

    ```yaml
    SORT:
      lost_track_buffer: 60
      track_activation_threshold: 0.9
      minimum_consecutive_frames: 2
      minimum_iou_threshold: 0.05

    ByteTrack:
      lost_track_buffer: 10
      track_activation_threshold: 0.9
      minimum_consecutive_frames: 1
      minimum_iou_threshold: 0.05
      high_conf_det_threshold: 0.7

    OC-SORT:
      lost_track_buffer: 60
      minimum_iou_threshold: 0.1
      minimum_consecutive_frames: 3
      direction_consistency_weight: 0.2
      high_conf_det_threshold: 0.6
      delta_t: 3

    BoT-SORT:
      lost_track_buffer: 30
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.1
      minimum_iou_threshold_second_assoc: 0.5
      minimum_iou_threshold_unconfirmed_assoc: 0.3
      high_conf_det_threshold: 0.7
      track_activation_threshold: 0.8
      enable_cmc: true
      cmc_method: sparseOptFlow

    C-BIoU:
      lost_track_buffer: 30
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.2
      minimum_iou_threshold_second_assoc: 0.5
      minimum_iou_threshold_unconfirmed_assoc: 0.3
      high_conf_det_threshold: 0.6
      track_activation_threshold: 0.7
      buffer_ratio_first: 0.3
      buffer_ratio_second: 0.5

    BoT-SORT + ReID:
      reid_model: osnet_x1_0_sportsmot
      reid_config.fusion: botsort
      reid_config.appearance_threshold: 0.3425
      reid_config.proximity_threshold: 0.9953
    ```

## [SoccerNet-tracking](https://arxiv.org/abs/2204.06918)

Long sequences with dense interactions and partial occlusions. Tests long-term ID consistency.

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/soccernet-ground-truth-poster.webp" aria-label="SoccerNet ground-truth annotations">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/datasets/SoccerNet-tracking_SNMOT-060-1280x720.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>Visualization of ground-truth annotations for SoccerNet.</small></p>

!!! info

    Parameters were tuned on the train set. Results are reported on the test set. SoccerNet-tracking has no validation split. This dataset provides oracle (ground-truth) detections. The BoT-SORT row is geometry and CMC only; BoT-SORT + ReID adds the encoder named under the table. The [ReID guide](../guides/reid.md#results) carries both fusion methods and the generic and fine-tuned encoders side by side.

=== "Default"

    Results using default tracker parameters, with the explicit McByte++ reference setup described above. The BoT-SORT + ReID row is BoT-SORT at library defaults with the default `fastreid_mot17_sbs50` encoder, BoT-SORT's own ReID model trained on MOT17 pedestrian crops (see [encoders](../guides/reid.md#choosing-an-encoder)).

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   81.6   |   76.2   |   95.1   |
    |    ByteTrack    |   84.0   |   78.1   | **97.8** |
    |     OC-SORT     |   78.4   |   72.6   |   94.1   |
    |     C-BIoU      |   82.6   |   76.6   |   97.0   |
    |    BoT-SORT     |   84.5   |   79.3   |   96.6   |
    | BoT-SORT + ReID |   84.3   |   79.1   |   96.5   |
    |     McByte      |   85.0   |   79.9   |   97.0   |
    |    McByte++     | **87.2** | **84.1** |   97.1   |

    <!-- BENCH-XREF canonical:this-table id=soccernet-default
         SORT row      -> docs/trackers/sort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         ByteTrack row -> docs/trackers/bytetrack.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         OC-SORT row   -> docs/trackers/ocsort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         BoT-SORT row  -> docs/trackers/botsort.md (table), docs/index.md (Algorithms table), README.md (Algorithms table), docs/trackers/mcbyte.md (BoT-SORT row, "SoccerNet" tab)
         C-BIoU row    -> docs/trackers/cbiou.md (table), docs/index.md (Algorithms table), README.md (Algorithms table)
         McByte row    -> docs/trackers/mcbyte.md (McByte row, "SoccerNet" tab), docs/index.md (Algorithms table + FAQ dataset-specific leader claim), README.md (Algorithms table)
         BoT-SORT + ReID row -> docs/index.md (Algorithms table), README.md (Algorithms table)
         Change any cell above -> update every listed location + re-check FAQ leader claim still true.
         McByte++ row -> docs/trackers/mcbytev2.md, docs/evaluations/mcbytev2.md (original-model row), docs/index.md and README.md (HOTA).
         -->

=== "Tuned"

    Results after grid search over tracker parameters.

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   84.2   |   78.2   |   98.2   |
    |    ByteTrack    |   84.0   |   78.1   |   98.2   |
    |     OC-SORT     |   82.9   |   77.9   |   96.8   |
    |     C-BIoU      |   85.7   |   80.0   | **99.3** |
    |    BoT-SORT     |   85.0   |   79.7   |   97.2   |
    | BoT-SORT + ReID | **88.4** | **84.4** | **99.3** |

    <!-- BENCH-XREF canonical:this-table id=soccernet-tuned
         BoT-SORT row        -> docs/guides/reid.md (Results, both tabs, BoT-SORT row, HOTA/IDF1/MOTA)
         BoT-SORT + ReID row <- copied FROM docs/guides/reid.md (best test row across its tabs); its HOTA
                                also appears in the README.md and docs/index.md BoT-SORT + ReID footnote
         Change any cell above -> update every listed location. -->

    Tuned configuration for each tracker. The ReID row uses `osnet_x1_0_soccernet`, an OSNet x1.0 fine-tuned on SoccerNet train (see [encoders](../guides/reid.md#choosing-an-encoder)).

    ```yaml
    SORT:
      lost_track_buffer: 30
      track_activation_threshold: 0.25
      minimum_consecutive_frames: 2
      minimum_iou_threshold: 0.05

    ByteTrack:
      lost_track_buffer: 30
      track_activation_threshold: 0.2
      minimum_consecutive_frames: 1
      minimum_iou_threshold: 0.05
      high_conf_det_threshold: 0.5

    OC-SORT:
      lost_track_buffer: 60
      minimum_iou_threshold: 0.1
      minimum_consecutive_frames: 3
      direction_consistency_weight: 0.2
      high_conf_det_threshold: 0.4
      delta_t: 1

    BoT-SORT:
      lost_track_buffer: 60
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.1
      minimum_iou_threshold_second_assoc: 0.6
      minimum_iou_threshold_unconfirmed_assoc: 0.2
      high_conf_det_threshold: 0.6
      track_activation_threshold: 0.7
      enable_cmc: true
      cmc_method: sparseOptFlow

    C-BIoU:
      lost_track_buffer: 43
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.05
      minimum_iou_threshold_second_assoc: 0.46
      minimum_iou_threshold_unconfirmed_assoc: 0.27
      high_conf_det_threshold: 0.40
      track_activation_threshold: 0.48
      buffer_ratio_first: 0.68
      buffer_ratio_second: 0.50

    BoT-SORT + ReID:
      reid_model: osnet_x1_0_soccernet
      reid_config.fusion: adaptive
      reid_config.appearance_weight: 0.75
      reid_config.adaptive_weight_cap: 0.5
      reid_config.proximity_threshold: 1.0
      reid_config.appearance_threshold: 0.1
    ```

!!! note "SoccerNet buffer ordering exception"

    This config uses `buffer_ratio_first: 0.68 > buffer_ratio_second: 0.50`, which reverses the general `b1 < b2` recommendation in the [C-BIoU docs](../trackers/cbiou.md#buffer-ordering). Optuna found this ordering yields higher HOTA on SoccerNet's dense, long-sequence scenarios. On most other datasets the `b1 < b2` default applies.

## [DanceTrack](https://arxiv.org/abs/2111.14690)

Group dancing tracking with uniform appearance, diverse motions, and extreme articulation. Tests motion-based association without relying on visual discrimination.

<video width="100%" style="aspect-ratio: 16/9;" controls muted loop preload="none" poster="../../assets/dancetrack-ground-truth-poster.webp" aria-label="DanceTrack ground-truth annotations">
  <source src="https://storage.googleapis.com/com-roboflow-marketing/trackers/docs/datasets/DanceTrack_dancetrack0052-1280x720.mp4" type="video/mp4">
</video>
<p align="center" style="margin-top: -0.4em;"><small>Visualization of ground-truth annotations for DanceTrack.</small></p>

!!! info

    Parameters were tuned on the validation set. Results are reported on the test set via [Codabench](https://www.codabench.org/competitions/14885/) submission. Detections come from a YOLOX model.

=== "Default"

    Results using default tracker parameters, with the explicit McByte++ reference setup described above. The BoT-SORT + ReID row is BoT-SORT at library defaults with the default `fastreid_mot17_sbs50` encoder, BoT-SORT's own ReID model trained on MOT17 pedestrian crops (see [encoders](../guides/reid.md#choosing-an-encoder)).

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   47.2   |   41.0   |   86.5   |
    |    ByteTrack    |   53.3   |   53.6   |   90.3   |
    |     OC-SORT     |   54.1   |   53.3   |   89.3   |
    |     C-BIoU      |   56.7   |   56.7   |   92.2   |
    |    BoT-SORT     |   57.8   |   57.9   |   92.2   |
    | BoT-SORT + ReID |   57.0   |   57.1   |   92.1   |
    |     McByte      | **67.2** |   68.6   | **92.5** |
    |    McByte++     |   66.7   | **70.6** | **92.5** |

    <!-- BENCH-XREF canonical:this-table id=dancetrack-default
         SORT/ByteTrack/OC-SORT/BoT-SORT rows -> docs/index.md (Algorithms table, HOTA col only), README.md (Algorithms table, HOTA col only).
         Note: docs/trackers/{sort,bytetrack,ocsort,botsort}.md intentionally have NO DanceTrack row — don't add one, that's existing scope not a gap.
         BoT-SORT row also -> docs/trackers/mcbyte.md (BoT-SORT row, "DanceTrack" tab)
         C-BIoU row    -> docs/trackers/cbiou.md (table, DanceTrack row), docs/index.md (Algorithms table), README.md (Algorithms table)
         McByte row    -> docs/trackers/mcbyte.md (McByte row, "DanceTrack" tab), docs/index.md (Algorithms table + FAQ dataset-specific leader claim), README.md (Algorithms table)
         BoT-SORT + ReID row -> docs/index.md (Algorithms table), README.md (Algorithms table)
         Change any cell above -> update every listed location + re-check FAQ leader claim still true.
         McByte++ row -> docs/trackers/mcbytev2.md, docs/evaluations/mcbytev2.md (original-model row), docs/index.md and README.md (HOTA).
         -->

=== "Tuned"

    Hyperparameter tuning, reporting the best tuned configuration per tracker evaluated on the test set (tuning performed on the valid split; if tuning did not outperform registry defaults, defaults are shown).

    |     Tracker     |   HOTA   |   IDF1   |   MOTA   |
    | :-------------: | :------: | :------: | :------: |
    |      SORT       |   54.3   |   53.4   |   89.5   |
    |    ByteTrack    |   55.3   |   55.2   |   89.9   |
    |     OC-SORT     |   54.1   |   53.3   |   89.3   |
    |     C-BIoU      |   57.7   |   58.7   | **92.4** |
    |    BoT-SORT     |   57.8   |   57.9   |   92.2   |
    | BoT-SORT + ReID | **60.8** | **61.6** |   91.7   |

    <!-- BENCH-XREF canonical:this-table id=dancetrack-tuned
         BoT-SORT row        -> docs/guides/reid.md (Results, both tabs, BoT-SORT row, HOTA/IDF1/MOTA)
         BoT-SORT + ReID row <- copied FROM docs/guides/reid.md (best test row across its tabs); its HOTA
                                also appears in the README.md and docs/index.md BoT-SORT + ReID footnote
         Change any cell above -> update every listed location. -->

    Best configuration for each tracker. The ReID row uses `osnet_x1_0_dancetrack`, an OSNet x1.0 fine-tuned on DanceTrack train (see [encoders](../guides/reid.md#choosing-an-encoder)).

    ```yaml
    SORT:
      lost_track_buffer: 91
      track_activation_threshold: 0.89
      minimum_consecutive_frames: 3
      minimum_iou_threshold: 0.21

    ByteTrack:
      lost_track_buffer: 76
      track_activation_threshold: 0.9
      minimum_consecutive_frames: 4
      minimum_iou_threshold: 0.33
      high_conf_det_threshold: 0.52

    OC-SORT:
      lost_track_buffer: 30
      minimum_iou_threshold: 0.3
      minimum_consecutive_frames: 3
      direction_consistency_weight: 0.2
      high_conf_det_threshold: 0.6
      delta_t: 3

    BoT-SORT:
      lost_track_buffer: 30
      minimum_consecutive_frames: 2
      minimum_iou_threshold_first_assoc: 0.2
      minimum_iou_threshold_second_assoc: 0.5
      minimum_iou_threshold_unconfirmed_assoc: 0.3
      high_conf_det_threshold: 0.6
      track_activation_threshold: 0.7
      enable_cmc: true
      cmc_method: sparseOptFlow

    C-BIoU:
      lost_track_buffer: 37
      track_activation_threshold: 0.71
      minimum_consecutive_frames: 3
      minimum_iou_threshold_first_assoc: 0.22
      minimum_iou_threshold_second_assoc: 0.70
      minimum_iou_threshold_unconfirmed_assoc: 0.26
      high_conf_det_threshold: 0.34
      buffer_ratio_first: 0.12
      buffer_ratio_second: 0.10

    BoT-SORT + ReID:
      reid_model: osnet_x1_0_dancetrack
      reid_config.fusion: botsort
      reid_config.appearance_threshold: 0.4716
      reid_config.proximity_threshold: 0.6802
    ```

!!! note "DanceTrack buffer ordering exception"

    This config uses `buffer_ratio_first: 0.12 > buffer_ratio_second: 0.10`, which reverses the general `b1 < b2` recommendation in the [C-BIoU docs](../trackers/cbiou.md#buffer-ordering). Optuna found this ordering on DanceTrack's validation split; the margin (0.02) is small and the `b1 < b2` default applies on most other datasets.

<!-- BENCH-XREF derived-claims: prose below asserts leaders/relative standings sourced from the 4 Default+Tuned table pairs above (e.g. "C-BIoU leads on SoccerNet when tuned", "McByte improves ... on all four datasets"). If any Default/Tuned cell changes, re-verify these sentences still hold — they are not auto-derived. -->

## When to Use Each Tracker

**SORT** is the right choice when speed is the primary constraint and scenes are not heavily occluded. Its Kalman filter plus Hungarian matching runs at hundreds of frames per second and produces clean, easy-to-debug results. Use SORT as a baseline before adding more complex trackers, or when deploying on edge devices with tight compute budgets.

**ByteTrack** is the default recommendation for most applications. It outperforms SORT on all four benchmarks by recovering low-confidence detections that SORT discards. The two-stage association adds almost no extra compute and consistently reduces missed tracks and identity switches. Use ByteTrack when your detector produces noisy or variable-confidence outputs — sports video, aerial footage, and crowded retail scenes all benefit.

**OC-SORT** is best when camera motion is significant or objects follow non-linear paths. Its observation-centric re-update mechanism and direction consistency cost reduce drift from the linear motion assumption. Use OC-SORT when SORT or ByteTrack loses tracks on fast turns, camera pans, or erratic motion — the benchmark edge on MOT17 reflects exactly these conditions.

**BoT-SORT** is the choice when camera ego-motion is strong and you need the most stable identities. It extends ByteTrack with camera motion compensation (CMC) and confidence-aware association, which reduces ID switches on panning or handheld footage. Use BoT-SORT for sports broadcasts, drone video, or any scene where the camera moves frequently. The CMC overhead is small relative to the detector, so the trade-off favors identity stability over raw speed.

**C-BIoU** targets fast or irregular motion when you want buffered, cascaded geometric matching without camera motion compensation. In these benchmarks it leads on SoccerNet among the motion-only trackers when tuned, and reaches the highest tuned IDF1 and MOTA on DanceTrack among the motion-only trackers. Use C-BIoU when BoT-SORT-style association is a good fit but CMC is unavailable or harmful, or when plain IoU matching is too strict. See [C-BIoU](../trackers/cbiou.md) for buffer scales **b1** and **b2**.

**BoT-SORT + ReID** adds an appearance encoder to BoT-SORT's association; enable it with `reid_model=`. Appearance helps where overlap alone cannot tell candidates apart. It can only relink a track that is still kept as lost, for `lost_track_buffer` frames (30 by default, about one second), and at the default `reid_config.proximity_threshold` it only scores pairs that already overlap. Recovering a target that leaves the frame takes a fully open gate and a buffer long enough to cover the absence, see [Choosing a proximity threshold](../guides/reid.md#choosing-a-proximity-threshold). The gain depends on how well the encoder separates your targets: largest with an encoder trained on footage like yours, smallest when targets look alike. Tune the ReID thresholds on your data with [`trackers tune`](../guides/tune.md#tune-reid-thresholds).

**McByte** is the choice when you want the highest identity stability and can afford optional SAM/Cutie mask dependencies. It extends BoT-SORT-style association with temporally propagated segmentation masks as an extra matching cue, requiring no per-video tuning. Reported against Trackers' BoT-SORT baseline (without re-identification) at default parameters, McByte improves HOTA and IDF1 on all four datasets in this comparison, with the largest gain on DanceTrack. Use McByte when identity consistency matters more than raw throughput or dependency footprint. See [McByte](../trackers/mcbyte.md) for setup and the mask-conditioning parameters.

**McByte++** adds streaming EdgeTAM masks, conditional CMC and optional long-term identity joining. It can reconnect a new tracklet to an identity whose earlier tracklet has already terminated, beyond the ordinary lost-track buffer. The original sports checkpoint and a common similarity threshold of 0.8 improve HOTA and IDF1 over McByte on SportsMOT and SoccerNet here; McByte retains higher HOTA on DanceTrack and MOT17. Model suitability and the frequency of genuine returns affect the benefit. See [McByte++](../trackers/mcbytev2.md) for complete-output buffering and the [McByte++ re-ID models and joining thresholds](mcbytev2.md) for alternative encoders.

## Metric Definitions

**HOTA** (Higher Order Tracking Accuracy) — the primary benchmark metric. HOTA decomposes tracking quality into detection accuracy (DetA) and association accuracy (AssA), then takes their geometric mean. It weights identity consistency equally with detection recall and precision, unlike older metrics that under-penalize fragmented tracks. Higher HOTA indicates both good detection and stable long-term identity.

**IDF1** (Identity F1) — measures how long the system correctly identifies each ground-truth object over its lifetime. IDF1 is the harmonic mean of identification precision and identification recall. High IDF1 means tracks stay on the correct identity; low IDF1 means frequent identity switches.

**MOTA** (Multiple Object Tracking Accuracy) — combines the count of false positives, missed detections, and identity switches into a single score relative to the total number of ground-truth objects. MOTA is dominated by detection recall and precision; a detector with near-perfect recall produces high MOTA even when identity switches are frequent.
