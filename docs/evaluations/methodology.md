---
title: Benchmark Methodology
description: How Trackers' benchmark results are produced — detection sources, tuning procedure, and train/validation/test split usage.
---

# Methodology

### Detections

Each dataset uses one of two detection sources: oracle detections (ground-truth bounding boxes provided by the dataset) or model detections (produced by a YOLOX detector following the ByteTrack procedure). The source is noted per dataset on the [Results](results.md) page.

### Tuning

Best parameters per tracker and dataset were found via grid search (SORT, ByteTrack, OC-SORT, BoT-SORT) or Optuna (`n_trials=100`, objective HOTA, trial 0 = defaults for C-BIoU), selecting the configuration with the highest HOTA on the tune split. McByte is not tuned here: defaults with mask-conditioned association enabled are reported, matching the [McByte](../trackers/mcbyte.md) page (source: [PR #513](https://github.com/roboflow/trackers/pull/513)). Tuning and evaluation always use separate data splits to reflect real-world usage:

- Train + validation + test: tune on validation, report on test.
- Train + validation: tune on train, report on validation.
- Train + test: tune on train, report on test.

**McByte++** is reported with one common reference configuration across all four datasets, without per-dataset parameter tuning: the GTA-link sports re-ID model used by the original McByte++, similarity threshold 0.8, masks and both re-ID feature-extraction/deadline pause policies enabled. The [McByte++ re-ID configurations](mcbyteplusplus.md) page additionally compares pretrained model weights and joining thresholds to show their effect. Those test-set comparisons have **only an indicative character**; they are descriptive experiments, not separately validated tuning results or replacements for the common reference setup.
