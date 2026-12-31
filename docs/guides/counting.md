---
title: Count Objects with Track IDs — Unique, Line and Zone Counting
description: Count objects with Roboflow Trackers and supervision. Count unique track IDs, count line crossings, count objects inside a zone, and run one tracker per camera.
---

# Count Objects

A tracker gives each object an ID that stays the same across frames, so you can count objects instead of detections. The examples use `supervision` zones and the `inference` package for detection (`pip install inference`).

Every example removes rows with `tracker_id == -1` first. These rows have no confirmed track yet, and several different objects share the value.

---

## Unique objects

Collect the IDs in a set. The size of the set is the number of tracks. It is higher than the number of real objects when a tracker gives an object a second ID; see [ID switches](troubleshooting.md#id-switches).

```python
import cv2

import supervision as sv
from inference import get_model
from trackers import ByteTrackTracker

model = get_model("rfdetr-nano")
tracker = ByteTrackTracker()
seen = set()

cap = cv2.VideoCapture("source.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = sv.Detections.from_inference(model.infer(frame)[0])
    tracked = tracker.update(detections)
    tracked = tracked[tracked.tracker_id != -1]
    seen.update(int(tracker_id) for tracker_id in tracked.tracker_id)

cap.release()
print(len(seen))
```

---

## Line crossings

`sv.LineZone` counts each time a track moves from one side of a line to the other, in two directions. Call `trigger()` on every frame. By default all four corners of the box must cross the line; this example uses the bottom center, which suits objects that stand on the ground. Swap `start` and `end` to swap `in_count` and `out_count`.

```python
import cv2

import supervision as sv
from inference import get_model
from trackers import ByteTrackTracker

model = get_model("rfdetr-nano")
tracker = ByteTrackTracker()
line = sv.LineZone(
    start=sv.Point(0, 360),
    end=sv.Point(1280, 360),
    triggering_anchors=[sv.Position.BOTTOM_CENTER],
)

cap = cv2.VideoCapture("source.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = sv.Detections.from_inference(model.infer(frame)[0])
    tracked = tracker.update(detections)
    line.trigger(tracked[tracked.tracker_id != -1])

cap.release()
print(line.in_count, line.out_count)
```

---

## Objects inside a zone

`sv.PolygonZone` reports which objects are inside a polygon. `current_count` is the number in the current frame. To count the visitors, collect the IDs of the confirmed tracks seen inside the zone. An object that is inside only before its track is confirmed is not counted; see [When an ID first appears](track.md#when-an-id-first-appears).

```python
import cv2
import numpy as np

import supervision as sv
from inference import get_model
from trackers import ByteTrackTracker

model = get_model("rfdetr-nano")
tracker = ByteTrackTracker()
zone = sv.PolygonZone(polygon=np.array([[100, 100], [600, 100], [600, 700], [100, 700]]))
visitors = set()

cap = cv2.VideoCapture("source.mp4")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = sv.Detections.from_inference(model.infer(frame)[0])
    tracked = tracker.update(detections)
    tracked = tracked[tracked.tracker_id != -1]
    inside = tracked[zone.trigger(tracked)]
    visitors.update(int(tracker_id) for tracker_id in inside.tracker_id)

cap.release()
print(zone.current_count, len(visitors))
```

---

## Several cameras

A tracker holds the state of one video. Create one tracker, and one line or zone, per camera. Never send frames of two cameras to the same tracker.

Each tracker numbers its tracks from `0`, so use the pair (camera, ID) as the key. The same object seen by two cameras gets two unrelated IDs: the trackers do not match objects across cameras.

```python
import cv2

import supervision as sv
from inference import get_model
from trackers import ByteTrackTracker

model = get_model("rfdetr-nano")
captures = {"entrance": cv2.VideoCapture("entrance.mp4"), "exit": cv2.VideoCapture("exit.mp4")}
trackers_by_camera = {name: ByteTrackTracker() for name in captures}
seen = set()

while captures:
    for name, capture in list(captures.items()):
        ret, frame = capture.read()
        if not ret:
            capture.release()
            del captures[name]
            continue

        detections = sv.Detections.from_inference(model.infer(frame)[0])
        tracked = trackers_by_camera[name].update(detections)
        tracked = tracked[tracked.tracker_id != -1]
        seen.update((name, int(tracker_id)) for tracker_id in tracked.tracker_id)

print(len(seen))
```

To keep IDs apart per object class as well, see [Several classes](track.md#several-classes).
