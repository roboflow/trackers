---
description: Python API reference for SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, McByte, and McByte++ tracker classes in Roboflow Trackers. Complete method signatures, parameters, and usage examples.
---

# Trackers API

## SORT

::: trackers.core.sort.tracker.SORTTracker

## ByteTrack

::: trackers.core.bytetrack.tracker.ByteTrackTracker

## OC-SORT

::: trackers.core.ocsort.tracker.OCSORTTracker

## BoT-SORT

::: trackers.core.botsort.tracker.BoTSORTTracker

## C-BIoU

::: trackers.core.cbiou.tracker.CBIoUTracker

## McByte

::: trackers.core.mcbyte.tracker.McByteTracker

::: trackers.core.mcbyte.tracker.McByteMaskConfig

## McByte++ { #mcbytev2 }

**McByte++ (McByteV2)** is exposed as `McByteV2Tracker`; its module path is `trackers.core.mcbytev2`.

With optional long-term re-ID enabled, `update()` returns current detections with final IDs or pending `-1` IDs. **Historical buffering** retains pending observations until their identities resolve; `pop_finalized_results()` returns those earlier observations with final IDs, grouped by their original processing-frame references. Call `finish()` once after the frame loop to resolve remaining pending identities and retrieve unread history. These methods return detections; application code writes the files. The CLI commands collect this history automatically.

See the [McByte++ guide](../trackers/mcbytev2.md) for component selection, live and historical output, and reset/finish behavior. The [notebook](https://colab.research.google.com/github/roboflow/trackers/blob/develop/docs/cookbooks/how-to-track-objects-with-mcbytev2-tracker.ipynb) demonstrates the full output collection loop.

::: trackers.core.mcbytev2.tracker.McByteV2Tracker

::: trackers.core.mcbytev2.tracker.McByteV2MaskConfig

## Utilities

::: trackers.utils.converters.xyxy_to_xcycsr

::: trackers.utils.converters.xcycsr_to_xyxy
