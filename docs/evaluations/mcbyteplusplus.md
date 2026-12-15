---
title: McByte++ re-ID models and joining thresholds
description: Compare McByte++ without re-ID, with the original sports model, and with dataset-trained encoders across SportsMOT, SoccerNet, DanceTrack, and MOT17.
---

# McByte++ re-ID models and joining thresholds

These experiments compare the long-term identity joining in [McByte++](../trackers/mcbyteplusplus.md). The [main tracker comparison](results.md) uses the **original sports model at minimum cosine similarity 0.8**, with one configuration across all four datasets. It does not choose a different threshold or combine different runs' best metric cells for each dataset.

[Original McByte++](https://github.com/tstanczyk95/McBytePlusPlus) was developed for tracking in sports. The [GTA-link sports checkpoint](https://github.com/sjc042/gta-link/blob/main/reid_checkpoints/sports_model.pth.tar-60) used by the original McByte++ was designed for soccer, basketball and volleyball. We reuse this one model across all four datasets. Its suitability can differ on DanceTrack and MOT17; MOT17 is included for reference, rather than as an original McByte++ benchmark.

## Compared configurations

All rows use EdgeTAM with 32-bit floating-point precision (FP32), a 200-image session bound, conditional sparse optical flow CMC at downscale 4, and **mask refreshing and exclusion enabled**. The effective lost-track budget is 30 frames. YOLOX detections supply boxes and confidences on SportsMOT, DanceTrack and MOT17; SoccerNet uses oracle boxes with confidence 1.0, without ground-truth identities. Results cover the complete test sets: 150 SportsMOT sequences, 49 SoccerNet sequences, 35 DanceTrack sequences, and seven distinct MOT17 videos.

- **Without re-ID:** no long-term identity joining or re-ID history; mask refreshing and exclusion remain enabled.
- **Original sports model:** `reid_model="mcbyteplusplus_sports"`, minimum similarity 0.8, historical buffering, and both pauses for re-ID feature extraction and pending identity decisions enabled: strong estimated camera motion and subject occlusion.
- **Roboflow dataset model:** the same tracking, buffering and pause configuration, changing only the re-ID model and the listed minimum similarity. Each dataset uses its corresponding pretrained OSNet x1.0 model.

McByte++ also supports domain-trained and custom re-ID models through the [supported encoder interface](../trackers/mcbyteplusplus.md#optional-long-term-re-identification). The original sports checkpoint is the reference model used for the main benchmark comparison.

Camera-motion pausing uses threshold 0.02 of the image diagonal; subject-occlusion filtering uses foreground-box overlap 0.6. Pauses skip new descriptors and extend pending decision time; existing descriptors can still support joins. Neither pauses box tracking, mask propagation or lost-track expiry. The common re-ID settings are a 10-step unpaused joining window, at least one successful sample per tracklet, a 5-step sampling gap, up to 50 descriptors per tracklet, and no cap on cumulative pending-decision pauses.

The re-ID reference configuration uses `frame_rate=30` and `lost_track_buffer=30`, giving a 30-frame lost-track budget.

!!! note "Interpreting the dataset-trained model results"

    The scores based on the Roboflow-trained models have **only an indicative character**. They illustrate the potential of McByte++ with a model adapted to the target data, including a user's custom model. They are not the headline reference configuration. The original sports model already supplies strong sports results without training a new model or tuning separately for each dataset. Custom models may benefit from validation and adjustment of the joining threshold; improvement is not guaranteed.

    Models are available in the [Re-ID pretrained-model guide](https://reid.roboflow.com/guides/loading/#pretrained-models). The threshold sweep below was evaluated on test sets and is descriptive, not an independently validated choice of a new default. The common default remains **0.8**. A larger minimum cosine similarity is stricter, allowing fewer joins. This is not BoT-SORT's appearance-distance threshold.

## Results

HOTA, IDF1 and MOTA are percentages (higher is better); ID switches are counts (lower is better). Scores are displayed to two decimal places; rounding does not add precision to the original evaluator output. **Bold** marks the best value in each metric column, including ties at the displayed precision. SoccerNet was evaluated with TrackEval; the other datasets were evaluated through their CodaBench servers. Each row is one complete run.

<!-- BENCH-XREF original-model rows copy HOTA/IDF1/MOTA from results.md Default tables at greater precision. Mirror one-decimal summaries in trackers/mcbyteplusplus.md, index.md, README.md. Other rows are supplementary model/threshold experiments. -->

### SportsMOT

Roboflow model: `osnet_x1_0_sportsmot`.

| Configuration          | Minimum similarity |    HOTA ↑ |    IDF1 ↑ |    MOTA ↑ | ID switches ↓ |
| :--------------------- | -----------------: | --------: | --------: | --------: | ------------: |
| Without re-ID          |                  — |     75.60 |     75.70 |     96.90 |         2,487 |
| Original sports model  |               0.80 |     79.79 |     83.48 |     97.01 |         1,874 |
| Roboflow dataset model |               0.65 |     80.05 |     84.44 | **97.02** |         1,735 |
| Roboflow dataset model |               0.70 |     80.40 |     84.88 | **97.02** |     **1,719** |
| Roboflow dataset model |               0.75 | **80.82** | **85.34** | **97.02** |         1,728 |
| Roboflow dataset model |               0.80 |     80.79 |     84.92 | **97.02** |         1,786 |
| Roboflow dataset model |               0.85 |     79.94 |     83.07 |     97.00 |         1,960 |
| Roboflow dataset model |               0.90 |     77.46 |     78.70 |     96.97 |         2,259 |

### SoccerNet-tracking

Roboflow model: `osnet_x1_0_soccernet`.

| Configuration          | Minimum similarity |    HOTA ↑ |    IDF1 ↑ |    MOTA ↑ | ID switches ↓ |
| :--------------------- | -----------------: | --------: | --------: | --------: | ------------: |
| Without re-ID          |                  — |     84.00 |     78.72 |     97.01 |         2,428 |
| Original sports model  |               0.80 |     87.22 |     84.13 |     97.07 |         2,140 |
| Roboflow dataset model |               0.65 |     87.33 |     84.93 | **97.08** |         2,067 |
| Roboflow dataset model |               0.70 |     88.18 |     85.90 | **97.08** |         2,052 |
| Roboflow dataset model |               0.75 |     88.83 | **86.55** | **97.08** |     **2,043** |
| Roboflow dataset model |               0.80 | **88.85** |     86.22 | **97.08** |         2,061 |
| Roboflow dataset model |               0.85 |     88.22 |     85.23 |     97.07 |         2,123 |
| Roboflow dataset model |               0.90 |     85.94 |     81.71 |     97.04 |         2,279 |

### DanceTrack

Roboflow model: `osnet_x1_0_dancetrack`.

| Configuration          | Minimum similarity |    HOTA ↑ |    IDF1 ↑ |    MOTA ↑ | ID switches ↓ |
| :--------------------- | -----------------: | --------: | --------: | --------: | ------------: |
| Without re-ID          |                  — |     66.50 |     68.50 | **92.50** |         1,471 |
| Original sports model  |               0.80 |     66.65 |     70.55 | **92.50** |     **1,433** |
| Roboflow dataset model |               0.65 |     67.01 | **71.31** | **92.50** |         1,434 |
| Roboflow dataset model |               0.70 |     66.97 |     71.13 | **92.50** |         1,436 |
| Roboflow dataset model |               0.75 |     66.93 |     71.07 | **92.50** |         1,435 |
| Roboflow dataset model |               0.80 |     66.86 |     70.75 | **92.50** |         1,435 |
| Roboflow dataset model |               0.85 | **67.21** |     70.98 | **92.50** |         1,445 |
| Roboflow dataset model |               0.90 |     67.00 |     69.91 | **92.50** |         1,454 |

### MOT17

Roboflow model: `osnet_x1_0_mot17`.

| Configuration          | Minimum similarity |    HOTA ↑ |    IDF1 ↑ |    MOTA ↑ | ID switches ↓ |
| :--------------------- | -----------------: | --------: | --------: | --------: | ------------: |
| Without re-ID          |                  — | **62.70** |     77.30 | **79.10** |         1,605 |
| Original sports model  |               0.80 |     61.50 |     75.40 | **79.10** |         1,563 |
| Roboflow dataset model |               0.65 |     61.00 |     73.90 | **79.10** |         1,569 |
| Roboflow dataset model |               0.70 |     61.70 |     75.40 | **79.10** |     **1,560** |
| Roboflow dataset model |               0.75 |     62.20 |     76.50 | **79.10** |         1,566 |
| Roboflow dataset model |               0.80 |     62.50 |     77.20 | **79.10** |         1,581 |
| Roboflow dataset model |               0.85 | **62.70** | **77.40** | **79.10** |         1,602 |
| Roboflow dataset model |               0.90 | **62.70** | **77.40** | **79.10** |         1,605 |

## Try a different model

Keep the reference settings and replace the encoder source:

```python
from trackers import McBytePlusPlusTracker

tracker = McBytePlusPlusTracker(
    enable_mask_manager=True,
    reid_model="osnet_x1_0_soccernet",
    cmc_method="sparseOptFlow",
)
```

The other dataset aliases are `osnet_x1_0_sportsmot`, `osnet_x1_0_dancetrack` and `osnet_x1_0_mot17`. A compatible exported model directory or encoder object can also be supplied. See [encoder loading](../trackers/mcbyteplusplus.md#optional-long-term-re-identification) and [the notebook](https://colab.research.google.com/github/roboflow/trackers/blob/develop/docs/cookbooks/how-to-track-objects-with-mcbyteplusplus-tracker.ipynb) for complete setup and output collection.

For a threshold experiment, pass `reid_joining_config=LongTermReIDConfig(minimum_cosine_similarity=0.75)` after importing `LongTermReIDConfig` from `trackers`. Keep the rest of the configuration and detector input fixed. Validate on a separate development split before choosing a threshold for deployment.

## Visual model comparison

The two SNMOT-196 examples use the same source frames, oracle boxes, tracking settings and minimum similarity 0.8. The only configured difference is the re-ID encoder. Compare the same people before and after an absence; identity numbers can differ between runs.

=== "Original sports model"

    <iframe src="https://www.youtube-nocookie.com/embed/0cRizikIn0w?rel=0"
      title="McByte++ on SNMOT-196: original sports re-ID model, finalized identities and masks"
      style="width: 100%; aspect-ratio: 16/9; border: 0;" loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="encrypted-media; picture-in-picture; web-share" allowfullscreen></iframe>

=== "SoccerNet-trained model"

    <iframe src="https://www.youtube-nocookie.com/embed/PYkS78tyzUs?rel=0"
      title="McByte++ on SNMOT-196: Roboflow re-ID model, finalized identities and masks"
      style="width: 100%; aspect-ratio: 16/9; border: 0;" loading="lazy"
      referrerpolicy="strict-origin-when-cross-origin"
      allow="encrypted-media; picture-in-picture; web-share" allowfullscreen></iframe>

These are completed-output views: historical pending observations have already received their final IDs. Tracking inaccuracies can still occur, depending on the re-ID model and joining threshold.
