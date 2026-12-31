---
title: Dynamic Frame Rate — Variable-Gap Tracking
description: Track with irregular frame timing by passing timestamps to tracker.update(). Scale Kalman prediction and lost-track pruning to real wall-clock gaps on SORT, ByteTrack, OC-SORT, BoT-SORT, C-BIoU, and McByte.
---

# Dynamic Frame Rate

Most tracking examples assume you call `update()` once per video frame, in order, at a steady FPS. That breaks when **frames are dropped** (you skip frame 2 but still call `update()` on frame 3) or when you **only process some frames**. Processing delay is fine, a frame that arrives late but with the right capture timestamp still has the correct gap to the previous frame you tracked. What matters is the **time between captured frames you actually update on**, not how long inference took.

Pass an optional **`timestamp`** (seconds) on `update()` so the tracker knows how much time actually passed. Prediction and pruning then follow the real gap. Omit `timestamp` and nothing changes: fixed-rate behaviour.

**What you'll learn:**

- How to use dynamic frame rate mode
- When it's worth to use it
- How fixed-rate and dynamic-rate modes differ

---

## Install

Get started by installing the package.

```text
pip install trackers
```

For more options, see the [install guide](install.md).

---

## When to Use It

Turn on timestamps when the **capture-time gap** between two `update()` calls is not always one frame period, we call that **dynamic frame rate**, and some cases where it happens are:

- **Dropped or skipped frames**: you process frame 100 after frame 97; the tracker should treat that as three frame periods of motion, not one
- **Sparse decode**: variable-FPS files or sampling every Nth frame, using the container or camera clock
- **Out-of-order completion**: workers may finish in any order, but you should call `update()` in **non-decreasing capture time** (sort by capture time or frame index before updating). A later frame must not be updated before an earlier one

Stick with the default when you process **every** frame in order at a steady rate. A normal `VideoCapture` loop that reads all frames does not need timestamps.

`SORTTracker`, `ByteTrackTracker`, `OCSORTTracker`, `BoTSORTTracker`, `CBIoUTracker`, and `McByteTracker` all accept `timestamp` on `update()`.

---

## Fixed Rate vs Dynamic Rate

|                     | Fixed rate (default)         | Dynamic rate                                 |
| ------------------- | ---------------------------- | -------------------------------------------- |
| `timestamp`         | `None` (omit)                | Monotonic seconds, e.g. video clock          |
| Kalman `frame_step` | `1.0` per call (frame units) | `elapsed_seconds × frame_rate` (frame units) |

**`lost_track_buffer` is always the same integer** — frames at a **30 FPS reference** (MOT-style tuning), not seconds you type in. The tracker converts it for you:

- **Fixed rate:** `maximum_frames_without_update = ceil(frame_rate / 30 × lost_track_buffer)`, rounded up so any positive buffer lasts at least one frame. A 60 FPS pipeline with `lost_track_buffer=30` keeps lost tracks for 60 frames (~1 s if you update every frame).
- **Dynamic rate:** `maximum_time_without_update = lost_track_buffer / 30` seconds since the track's last match. The same `lost_track_buffer=30` gives a **1.0 s** budget; that does **not** scale with `frame_rate`.

Set **`frame_rate`** on the tracker in both modes. In fixed mode it scales the frame budget above. When you pass `timestamp`, it also turns elapsed seconds into Kalman frame units (`elapsed_seconds × frame_rate`).

If the video is actually steady 25 FPS and you pass timestamps every frame, `frame_step` stays at `1.0` for Kalman purposes — dynamic mode lines up with fixed mode. It lands *near* `1.0` rather than on it, because `frame_step` comes out of a subtraction: a float clock is off by ~1e-12, `cv2.CAP_PROP_POS_MSEC` rounds to whole milliseconds, and capture jitter adds a couple more. The tolerance around `1.0` is a fixed **~4 ms of wall-clock slack**, scaled by your tracker's `frame_rate` into frame units — that keeps the tolerance the same physical size at any FPS, rather than a fixed percentage of a frame. A step within that budget counts as one nominal frame and runs the same process noise as fixed mode. A shorter step, for example a 60 FPS video with `frame_rate=30`, keeps the same position noise and raises only the velocity noise.

Two differences remain. `frame_step` still scales the transition matrix, so a clock reporting 1.02 frames does extrapolate 2% further — sub-pixel in practice. And lost-track pruning is not symmetric: dynamic mode drops time-expired tracks *before* association, fixed mode enforces its frame budget *after*, so a track whose budget runs out on the step where a detection would have re-matched it survives in fixed mode and not in dynamic mode. When the configured time budget is shorter than one nominal frame period, a track matched before the current prediction gets 1.5 nominal periods to associate. This lets a track survive a steady frame interval that exceeds a short budget. A longer timestamp gap can still expire it before matching, and tracks that have already gone through a prediction without a match use the configured time budget.

---

## What Happens on a Long Gap

On each predict, the filter adjusts how far it extrapolates and how uncertain it is:

- **Position** moves with constant velocity, scaled by the difference in timestamps scaled by the previous frame rate (`frame_step`).
- **Process noise** is rebuilt on longer gaps, and grows with the gap. Within the ~4 ms wall-clock tolerance of `frame_step = 1.0` (see above) you get the same as with default usage. Shorter steps keep the default position noise and divide the velocity noise by `frame_step²`, because velocity is stored per nominal frame. `frame_step` counts as at least 0.25 there. On bigger steps the library rebuilds the noise from the velocity noise, the way a constant-velocity model expects (stronger growth on position than velocity). For gaps of a few frames, position noise can be lower than the default.
- **Scale velocity** is frozen by `XCYCSRStateEstimator` (the OC-SORT default) if the projected area over the gap would go non-positive. The `XYXY` and `XCYCWH` estimators have no such clamp.

---

## Usage

Feed **`timestamp`** in seconds into `tracker.update()` alongside your detections. Use **capture time** of each frame in the video, or `frame_index / fps`.

=== "Python"

    Read the video clock from OpenCV and pass it to ByteTrack each frame. This example uses the `inference` package for detection; install it separately with `pip install inference` (it is not part of the base `trackers` install or any of its extras).

    ```python
    import cv2

    import supervision as sv
    from inference import get_model
    from trackers import ByteTrackTracker

    model = get_model("rfdetr-medium")
    tracker = ByteTrackTracker(frame_rate=30.0, lost_track_buffer=30)

    cap = cv2.VideoCapture("source.mp4")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

        result = model.infer(frame)[0]
        detections = sv.Detections.from_inference(result)
        detections = tracker.update(detections, timestamp=timestamp)
    ```

Call **`tracker.reset()`** when you switch videos so the last timestamp does not leak into the next file.

---

## Things to Know

**Do not mix modes within one sequence.** Mixing timestamped and non-timestamped `update()` calls is unsupported. A call without `timestamp` resets the internal timestamp anchor, so the next timestamped call counts as one nominal frame (`1 / frame_rate` seconds) and the real gap since the last timestamped call is lost.

**The first timestamped step is special.** The tracker does not use your absolute clock value as the first gap. It assumes `1 / frame_rate` seconds so the first Kalman predict still looks like one frame.

**Timestamps must not go backwards.** If `timestamp` is less than the previous call, `update()` **warns and skips the whole step** (tracks unchanged, output IDs are `-1`). Reorder by capture time and call again. **Duplicate** timestamps (same capture time twice) skip forward prediction. Association still runs, and an OC-SORT rematch can replay time already accumulated during a gap.

**Whole-millisecond timestamps are too coarse for `lost_track_buffer=0` at high frame rates.** With a zero buffer, a track seen on every frame should keep its ID, and one skipped frame should expire it. When timestamps are rounded to whole milliseconds, this holds only up to about 666 FPS, with exceptions near 500 FPS:

| `frame_rate`                            | Effect with `lost_track_buffer=0` and whole-millisecond timestamps                                                                                                                                                                                       |
| --------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| About 500 FPS                           | Frame times that start on a half millisecond can read 3 ms for one frame and for two, so a track can keep its ID after a skipped frame. Just above 500 FPS with large timestamps, such as Unix time, a track seen on every frame can rarely lose its ID. |
| Above about 666 FPS                     | One frame and two frames can read the same (2 ms for both at 800 FPS), so a track can keep its ID after a skipped frame.                                                                                                                                 |
| About 1000 FPS, and from about 2000 FPS | A rounded gap can exceed the limit for a track seen on every frame, so that track can lose its ID.                                                                                                                                                       |

Pass timestamps with a finer resolution at such rates. A `lost_track_buffer` of 1 or more does not have these limits: its budget of at least 1/30 s is longer than one frame above 30 FPS, and it allows for millisecond rounding.

**`frame_rate` should match your reference timeline.** If the file is 24 FPS but you set `frame_rate=30`, each step over-predicts motion. Same parameter already mattered for threshold scaling in fixed mode; it matters more when gaps are measured in seconds.

**OC-SORT:** when a lost track returns, ORU replays the whole elapsed gap in roughly one-frame steps. For sparse updates that span many nominal frames, it uses larger steps to limit replay work.

**McByte:** the optional mask pipeline (`enable_mask_manager=True`) propagates at most one step per `update()` call, and only when a frame is passed; timestamps scale Kalman prediction and lost-track pruning, not mask propagation. A repeated `timestamp` does not advance the masks: association reuses the previous mask output.

---

## Takeaway

Timestamps are optional on `update()`. Skip them when you track every frame in order. Use them when frames are **dropped or sparse**, pass **capture time** (not inference finish time), call `update()` in **time order**, set `frame_rate` to the FPS you tuned against, and `reset()` between videos.
