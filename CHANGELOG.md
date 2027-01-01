# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

<!--
Every released version is grouped by domain (Trackers, Re-ID, Motion & utilities, Evaluation, Tuning, CLI, I/O & datasets, Packaging & docs).
Inside a domain, bullets are ordered _Breaking:_, _Deprecated:_, untagged (new or changed behaviour), _Fixed:_, _Security:_; only the tagged kinds carry a label.
Each bullet opens with a bold headline, then " — " and the detail.
Every bullet links its PR, or its commit SHA when there was no PR.
[Unreleased] may stay unorganised until the release-prep stage, when it is regrouped the same way.
-->

## [Unreleased]

### Trackers

- _Fixed:_ **The missing-frame warning is no longer used up by an update that needs no frame** — with `enable_cmc=True`, `OCSORTTracker`, `BoTSORTTracker` and `McByteTracker` warn once when `update()` gets no `frame`. An update skipped for its timestamp, or one with neither tracks nor detections, gave that warning too, so a later update that did skip the compensation stayed silent ([#764](https://github.com/roboflow/trackers/pull/764)).

### Tuning

- _Fixed:_ **Whole-number `Decimal` bounds of a `randint` search range no longer warn** — `Decimal("30")` gave the deprecation warning for fractional bounds. `Decimal("30.5")` still does ([#764](https://github.com/roboflow/trackers/pull/764)).

## [2.7.3] — 2026-12-31

### Trackers

- _Deprecated:_ **`OCSORTTracker` state estimators without `get_state`, `set_state` or `bbox_to_measurement`** — they work as in 2.7.2, now with a `FutureWarning`, and raise an error from 2.10.0. For such an estimator a lost track is not replayed, so a missed frame or a return no longer stops the run; the exception is an `XCYCSRStateEstimator` subclass with its own `update()` that lacks only `bbox_to_measurement`, which is still replayed ([#734](https://github.com/roboflow/trackers/pull/734), [#752](https://github.com/roboflow/trackers/pull/752)).
- _Deprecated:_ **State estimator classes that refuse the sample box** — a `state_estimator_class` that takes a box but refuses the constructor's sample box `[0, 0, 10, 10]` works as before, now with a `FutureWarning`, and raises `TypeError` from 2.10.0 ([#734](https://github.com/roboflow/trackers/pull/734), [#749](https://github.com/roboflow/trackers/pull/749), [#751](https://github.com/roboflow/trackers/pull/751)).
- **Trackers check their constructor settings** — these values now raise `TypeError` during construction: a `state_estimator_class` that cannot accept a box, an estimator class that returns an invalid sample estimator, an `iou` that is a class whose methods need an instance, such as `GIoU` instead of `GIoU()`, and an `iou` without a `compute` method, or without `normalize_for_fusion` in `BoTSORTTracker` and `McByteTracker`. The constructor calls estimator classes once with the sample box `[0, 0, 10, 10]`; a class that accepts a box but refuses that one only gets a `FutureWarning`. A factory that is not a class, and a class with its own `__new__` or a metaclass with its own `__call__`, are first called when a track is created. The check does not catch every incomplete estimator: a subclass that sets a method such as `set_kf_covariances` to `None` still fails on its first track. Confidence thresholds outside 0 to 1, IoU thresholds above 1 and `minimum_consecutive_frames` below 1 give a `UserWarning` and are used as before. With adaptive ReID fusion, scores can go above 1, so `BoTSORTTracker` accepts first and unconfirmed association thresholds up to the highest possible score, 2.25 with the default `ReIDConfig` weights, without a warning. `McByteTracker` stays stricter: it still raises `ValueError` for a `high_conf_det_threshold` of 0.1 or below, and in `update()` when an association step runs with a threshold outside 0 to 1 ([#734](https://github.com/roboflow/trackers/pull/734), [#745](https://github.com/roboflow/trackers/pull/745), [#751](https://github.com/roboflow/trackers/pull/751), [#755](https://github.com/roboflow/trackers/pull/755)).
- **BoT-SORT and McByte warn when camera motion compensation gets no frame** — with `enable_cmc=True`, the default, `update()` without `frame` skipped compensation silently. It now warns once per tracker, as OC-SORT does. Pass `frame`, or set `enable_cmc=False` ([#734](https://github.com/roboflow/trackers/pull/734)).
- _Fixed:_ **BoT-SORT, C-BIoU and McByte keep active IDs on repeated timestamps** — a low-confidence detection can match an active track when prediction is skipped. It no longer revives a track missed on the preceding time step ([#728](https://github.com/roboflow/trackers/pull/728)).
- _Fixed:_ **`SORTTracker` and `ByteTrackTracker` restart the match count after a miss with a repeated timestamp** — a track without an ID survived such a miss with its earlier matches, so it could get an ID on the first match after it. It now needs `minimum_consecutive_frames` matches again, as after any other miss. Confirmed tracks keep their IDs ([#724](https://github.com/roboflow/trackers/pull/724)).
- _Fixed:_ **OC-SORT recovers lost tracks correctly after uneven time gaps** — when a lost track returned, its missed steps were replayed without their real time gaps. An object moving at 150 px/s could come back at about 64 px/s after gaps of 1, 1 and 8 frames. Replay uses the elapsed gap, including recovery on a repeated timestamp. Sparse gaps use larger replay steps to bound work. With camera motion compensation enabled, fixed-rate recovery can also change ([#741](https://github.com/roboflow/trackers/pull/741)).
- _Fixed:_ **OC-SORT keeps tracking when a lost track returns as a box without width or height** — the next `update()` raised `ValueError` about non-finite values. When a lost track returns, a box about `2e19` pixels wide or tall, but not both, no longer leaves the filter state non-finite either ([#748](https://github.com/roboflow/trackers/pull/748), [#751](https://github.com/roboflow/trackers/pull/751)).
- _Fixed:_ **Trackers keep their position noise when frames arrive faster than `frame_rate`** — with timestamps, a 60 FPS video and the default `frame_rate=30`, the Kalman filter lost most of its position noise, trusted its own predictions too much and switched IDs often. Steps shorter than one frame by more than a 4 ms timing tolerance now use the configured position noise and scale the velocity noise to the step; steps under a quarter frame are scaled like a quarter frame. The noise for longer steps and tracking without timestamps are unchanged ([#747](https://github.com/roboflow/trackers/pull/747)).
- _Fixed:_ **OC-SORT handles unsigned integer boxes when a lost track returns** — with `XYXYStateEstimator` or `XCYCWHStateEstimator`, unsigned corner differences wrapped when the box had moved left or up, so a uint16 box at x 190 could give a predicted x of about 36153. Float16 boxes are now interpolated in float32. The default `XCYCSRStateEstimator` was not affected ([#724](https://github.com/roboflow/trackers/pull/724)).
- _Fixed:_ **`OCSORTTracker` needs overlap in its second association pass** — that pass scores standard IoU but applied only `minimum_iou_threshold`, so with GIoU, DIoU or CIoU and a threshold of zero or below, an unmatched track could give its ID to a detection anywhere in the frame. A detection must now also overlap the last matched box of the track. Thresholds above 0 behave as before ([#724](https://github.com/roboflow/trackers/pull/724)).
- _Fixed:_ **BoT-SORT protects tracking boxes from in-place ReID preprocessing** — the encoder receives its own box array, so it cannot change the coordinates used by association ([#751](https://github.com/roboflow/trackers/pull/751)).
- _Fixed:_ **A failed ReID or mask call can be retried** — when the ReID encoder of `BoTSORTTracker` or the mask manager of `McByteTracker` raised, the frame count and timestamp were already used, and BoT-SORT had also moved its tracks. Both trackers now keep their own state, so the same `update()` call can be repeated. A custom mask manager with its own `get_updated_masks` has to accept the repeated call itself. A GPU out-of-memory error from the McByte mask pipeline does not raise: that frame is tracked with box overlap only, so do not repeat the call ([#734](https://github.com/roboflow/trackers/pull/734), [#745](https://github.com/roboflow/trackers/pull/745)).
- _Fixed:_ **`MaskManager` recovers when creating, removing or propagating masks fails** — it kept a half-applied update, so the next call could stop with `Cannot add masks for tracklets that already have Cutie objects`, also on the next frame after McByte had run out of GPU memory. It now resets the propagator and makes new masks on the next call. These masks start without Cutie's memory of earlier frames, and a track that is lost at that moment gets a new mask when it returns. An error in the mask generator keeps the existing masks ([#734](https://github.com/roboflow/trackers/pull/734)).
- _Fixed:_ **McByte handles tracks that end soon after their first mask** — with the long-term memory of Cutie, the default, `update()` raised `KeyError` when all objects that got their masks in the same frame ended before Cutie had memorized a second frame of them, also while other objects were still tracked ([#734](https://github.com/roboflow/trackers/pull/734)).
- _Fixed:_ **`McByteTracker.reset()` clears the objects of Cutie** — Cutie kept the object list of the last video, so the first mask update of the next video raised an error when it started with another number of objects ([#734](https://github.com/roboflow/trackers/pull/734)).

### Motion & utilities

- **`MotionAwareTraceAnnotator(maximum_unseen_frames=...)`** — sets after how many missed calls a trail is dropped, 300 by default ([#734](https://github.com/roboflow/trackers/pull/734)).
- _Fixed:_ **Wide integer box areas round once and exact overlap is faster** — `xyxy_to_xcycsr` multiplies exact integer extents before rounding the area to float64. IoU and IoA compute exact overlaps faster when wide integer boxes are paired with floating-point boxes whose coordinates are whole numbers ([#722](https://github.com/roboflow/trackers/pull/722)).
- _Fixed:_ **`xyxy_to_xywh` and `xywh` overlaps handle narrow and wide box types** — `xyxy_to_xywh` keeps the center of 64-bit integer boxes beyond `2**52` exact until it is rounded to float64, and batches of int16 or float16 boxes no longer overflow the width or round the center in the narrow type. `box_iou` and `box_ioa` widen object arrays of narrow NumPy integers before adding the width, so an int16 box ending above 32767 no longer scores 0 against itself ([#725](https://github.com/roboflow/trackers/pull/725)).
- _Fixed:_ **`MotionAwareTraceAnnotator` forgets finished tracks** — it kept a trail for every ID it had ever seen, so memory grew on long streams. An ID missing for more than `maximum_unseen_frames` calls (default 300) now loses its trail; `None` keeps all trails ([#734](https://github.com/roboflow/trackers/pull/734)).
- _Fixed:_ **`MotionAwareTraceAnnotator` does not need `resolve_color` from `supervision`** — that function is deprecated since `supervision` 0.32.0 and announced for removal in 0.35.0, which would have made `import trackers` fail. The trail colors are the same ([#734](https://github.com/roboflow/trackers/pull/734)).

### Evaluation

- _Breaking:_ **Evaluation rejects `seqmap` lines that leave the given folders** — a `seqmap` line with an absolute path or `..` that led out of `gt_dir` and `tracker_dir` made `trackers eval` and `evaluate_mot_sequences` score files outside them, and an error could print a line of such a file. Such a line, or one with a drive letter, now raises `ValueError` in `trackers eval`, `evaluate_mot_sequences`, `Tuner` and `trackers tune`. 2.7.2 accepted such a line, so pass folders that contain all sequences. Apart from `.` and `..`, a part made only of dots and spaces, such as `...` in `x/.../S1`, is rejected too, and so is a name that is just `.`. Names with a folder, such as `train/MOT17-02-FRCNN`, still work. The check is on the path text, so a symbolic link inside those folders is still followed ([#731](https://github.com/roboflow/trackers/pull/731), [#738](https://github.com/roboflow/trackers/pull/738), [#749](https://github.com/roboflow/trackers/pull/749), [#752](https://github.com/roboflow/trackers/pull/752)).
- _Deprecated:_ **`..` inside a sequence map name that stays in the folder** — a name such as `x/../S1` works as before, now with a `FutureWarning`, and raises `ValueError` from 2.10.0 ([#731](https://github.com/roboflow/trackers/pull/731), [#738](https://github.com/roboflow/trackers/pull/738), [#749](https://github.com/roboflow/trackers/pull/749)).
- _Fixed:_ **A corrupt frame number no longer makes evaluation run out of memory or never finish** — `trackers eval`, `trackers tune`, `trackers track` without `--source` and `extract_ground_truth_embeddings` visited every frame up to the last one in the MOT file, so one wrong frame number such as `900000000000` was enough. They and `trackers benchmark mcbyte` now stop with an error that names the file when the last frame is above 50 million, which is 2.4 days of video at 240 FPS. Evaluation also skips frames without rows, so long gaps cost neither time nor memory ([#726](https://github.com/roboflow/trackers/pull/726)).
- _Fixed:_ **Evaluation no longer skips sequences in a mixed ground-truth folder** — with `A.txt` beside `B/gt/gt.txt`, only `A` was scored and nothing said so. `evaluate_mot_sequences` and `trackers eval` now raise an error that names both layouts. A `seqmap` that selects sequences of one layout still works ([#731](https://github.com/roboflow/trackers/pull/731)).

### Tuning

- _Deprecated:_ **fractional `randint` search limits** — a limit such as `30.5` is cut to `30`, so the tuner can try and return a value outside the range. Such a `search_space` entry, in `Tuner` or in a tracker class, now gives a `FutureWarning` and raises `ValueError` from 2.10.0. `10.0` is still valid, and an infinite limit now raises `ValueError` with a clear message ([#731](https://github.com/roboflow/trackers/pull/731), [#749](https://github.com/roboflow/trackers/pull/749)).
- **`trackers tune` scores with a chosen class configuration** — `Tuner(class_config=...)` and `trackers tune --class_config` accept the same values as `trackers eval`: `mot17` (default), `mot20` or a custom `MOTClassConfig` ([#731](https://github.com/roboflow/trackers/pull/731)).
- _Fixed:_ **`trackers tune` can no longer overwrite its data files** — a `seqmap` line with the path of a detection file made the tuner write its predictions over that file. `Tuner` now raises `ValueError` for an absolute path, a drive letter or a `..` there that leads out of the folder, also when spaces or dots follow the `..`, which Windows ignores. Names with a folder, such as `train/MOT17-02-FRCNN`, still work. `trackers tune --output` is refused when it names a detection, ground-truth, `seqmap` or `--images_dir` frame file of the run ([#731](https://github.com/roboflow/trackers/pull/731), [#737](https://github.com/roboflow/trackers/pull/737), [#744](https://github.com/roboflow/trackers/pull/744), [#749](https://github.com/roboflow/trackers/pull/749)).
- _Fixed:_ **`Tuner` keeps the first trial inside a custom search range** — a tracker default outside the requested range was tried anyway and could be returned as the best value, and a `choice` list without the default stopped the run. That parameter is now sampled, with a warning ([#731](https://github.com/roboflow/trackers/pull/731)).

### CLI

- _Deprecated:_ **`--detection.confidence` with `--detection.mot_file` will filter the file's rows** — it is ignored for MOT files, as before, and now gives a `FutureWarning`. From 2.10.0 it drops rows below the value. A saved `--config` file that contains `confidence: 0.5` counts as set, so remove that line to keep every row. A detection model still uses 0.5 when the option is left out ([#732](https://github.com/roboflow/trackers/pull/732), [#749](https://github.com/roboflow/trackers/pull/749)).
- **`trackers track` warns when no output is requested** — without `--output.video`, `--output.mot_results` or `--display` it processed everything and discarded the results without saying so ([#732](https://github.com/roboflow/trackers/pull/732)).
- _Fixed:_ **`trackers track` writes only confirmed tracks to `--output.mot_results`** — unconfirmed boxes shared the ID `-1`, so TrackEval could reject a frame for duplicate IDs. Track ID `0` is kept ([#729](https://github.com/roboflow/trackers/pull/729)).
- _Fixed:_ **`trackers inspect mcbyte` reports missing dependencies as an error** — without PyTorch, SAM or Cutie it ended in a traceback. It now prints `Error: ...` and exits 1 before any run ([#726](https://github.com/roboflow/trackers/pull/726)).
- _Fixed:_ **Inspect rejects boxes too thin for float32** — a box such as `1000.00001,0,1000.00002,10` passed the size check and then reached SAM with zero width. `trackers inspect sam`, `cutie` and `mask-manager --mode manual` now reject it. An invalid `--add_at` box also exits 1 instead of ending in a traceback ([#726](https://github.com/roboflow/trackers/pull/726)).
- _Fixed:_ **A filter whose entries are all invalid stops `trackers track`** — a mistyped `--filters.classes` or `--filters.track_ids`, or a class name used with `--detection.mot_file`, tracked everything and exited 0. It now prints `Error: ...` and exits 1 before writing output. A partly valid list still warns and continues, and an empty list such as `--filters.classes=[]` still means no filter ([#732](https://github.com/roboflow/trackers/pull/732)).
- _Fixed:_ **`trackers track` reports a lost live source** — a webcam or network stream that stopped sending frames ended with a check mark and exit code 0. It now prints an error, keeps the output written so far and exits 1. Videos that report their length, also over HTTP, still end normally. If the network source yields at least one frame but fewer than reported, a warning gives both numbers and the exit code stays 0, because the reported number can be approximate. An HTTP(S) source without a reported length that ends after yielding frames also warns and exits 0, because the command cannot tell a finished recording from a lost camera. `rtmp://`, `rtsps://`, `udp://` and other network URLs now count as streams. A recording that gives no frame at all now exits 1 too, and an error of the model or tracker reads `(failed)`, not `(source lost)` ([#732](https://github.com/roboflow/trackers/pull/732), [#744](https://github.com/roboflow/trackers/pull/744), [#751](https://github.com/roboflow/trackers/pull/751)).
- _Fixed:_ **A missing source or an existing output no longer ends in a traceback** — `trackers track` prints `Error: ...` and exits 1, and a missing file is reported before the detection model loads. The same applies when reading a frame fails during the run, for example on a corrupt image in a folder, and output written so far is kept. An image folder without list permission and an output file path that is an existing folder give the same kind of error, while `--output.video` naming an existing folder still writes `output.mp4` inside it ([#732](https://github.com/roboflow/trackers/pull/732), [#744](https://github.com/roboflow/trackers/pull/744)).
- _Fixed:_ **`trackers track` no longer overwrites the video or detections it reads** — with `--output.overwrite`, an output path equal to `--source` or `--detection.mot_file` replaced that file, and the same path for `--output.video` and `--output.mot_results` lost one of the two results, also without the option. Both cases now print `Error: ...` and exit 1 before anything is written. An output that is an image in the `--source` folder is rejected too, except a `.webp` file in a folder source with other image types, which is not read as a frame. Links to the same file are recognized, and so are paths that differ only in letter case on a disk that ignores it, an image link in the source folder that points at the output, one output placed inside the other, and frames read through a pattern such as `frames/%d.png`. A pattern written with a `file:` prefix, or for an image type that image folders do not read, is not checked. A missing output folder with a dot in its name, such as `run.v1` or `out.mp4`, can still hold both outputs, and on Windows the file system decides whether two names that differ in case are one file. Other input files, such as `--config`, are not checked ([#732](https://github.com/roboflow/trackers/pull/732), [#737](https://github.com/roboflow/trackers/pull/737), [#744](https://github.com/roboflow/trackers/pull/744), [#751](https://github.com/roboflow/trackers/pull/751), [#755](https://github.com/roboflow/trackers/pull/755)).
- _Fixed:_ **No unused-frame warning in default `trackers track` runs** — frames are passed to a built-in tracker only when camera motion compensation, ReID or masks are enabled ([#732](https://github.com/roboflow/trackers/pull/732)).

### I/O & datasets

- _Deprecated:_ **Overwriting dataset files in a folder without write permission** — on Unix an existing file is still written in place there, now with a `FutureWarning`, and raises `PermissionError` from 2.10.0. The same applies, except on Windows, when the permission to replace a file is refused for another reason. An interrupted copy leaves that file incomplete. A file with a second hard link, which 2.7.2 overwrote, now raises `PermissionError` there, and a symbolic link is not written either ([#731](https://github.com/roboflow/trackers/pull/731), [#752](https://github.com/roboflow/trackers/pull/752), [#755](https://github.com/roboflow/trackers/pull/755)).
- **Image folders accept the same file types in more places** — `frames_from_source` and `trackers track` now also read a folder of `.webp` files, and `trackers inspect` and `trackers benchmark mcbyte` also read `.tif` and `.tiff`. For `frames_from_source` and `trackers track`, `.webp` files in a folder that also holds other image types are still skipped, so frame numbers do not change. `trackers inspect mask-manager --mode gt` reads these types as well, not only `.jpg`, and where `inspect` and `benchmark` look a frame up by its number, they pick the same file when a folder holds two for it ([#732](https://github.com/roboflow/trackers/pull/732), [#745](https://github.com/roboflow/trackers/pull/745), [#755](https://github.com/roboflow/trackers/pull/755)).
- _Fixed:_ **MOT loaders reject non-finite box values** — `load_mot_file` accepted `nan` and `inf` in the box columns. Depending on the metric, evaluation then scored the row or stopped with an error that named no file, and `trackers track` ended in a traceback. It now raises `ValueError` naming the file, frame and field. A non-finite confidence and the `-1` placeholders in later columns still load ([#726](https://github.com/roboflow/trackers/pull/726)).
- _Fixed:_ **An interrupted dataset extraction leaves each existing file complete** — `download_dataset` and `trackers download` emptied a file before writing its new copy. Each file is now replaced only when its new copy is complete. This holds for each file, not for the whole archive: after an interruption the folder can hold both new and old files, and running the command again completes it. A folder that refuses the replacement is the exception, see the deprecation above. A replaced file keeps its permission bits, without setuid and setgid, but not its owner, group, ACL or extended attributes, and other hard links to it keep the old content. On Unix, the temporary file for an existing file stays private until its content has been copied ([#731](https://github.com/roboflow/trackers/pull/731), [#745](https://github.com/roboflow/trackers/pull/745), [#751](https://github.com/roboflow/trackers/pull/751), [#755](https://github.com/roboflow/trackers/pull/755)).
- _Security:_ **Dataset extraction on Windows rejects paths that leave the output folder** — a ZIP member with a drive in a later part, such as `a/C:/x`, or an existing junction below the output folder could redirect a write. Extraction now stops with `ValueError` in both cases, and for any other colon in a member name. Each path is checked just before it is written, so a folder swapped at that moment is not detected ([#731](https://github.com/roboflow/trackers/pull/731)).
- _Security:_ **Video error messages no longer show camera passwords** — when a source could not be opened or read, the message printed the whole address, with any user name, password or token. It now shows only the protocol and host, such as `rtsp://camera.local:554/...`. OpenCV can still print the full address by itself when a stream fails to open, and an address too long to be checked as a file path still appears in full in the resulting `OSError` ([#743](https://github.com/roboflow/trackers/pull/743)).

### Packaging & docs

- **New docs pages: Count Objects and Troubleshooting** — plus sections on the detector threshold, several classes, when an ID first appears, track IDs in MOT results and moving from `sv.ByteTrack`. The guides also cover features and API names that were missing, and list options are now quoted, so they work in zsh ([#735](https://github.com/roboflow/trackers/pull/735), [#736](https://github.com/roboflow/trackers/pull/736), [#746](https://github.com/roboflow/trackers/pull/746)).
- **`trackers.__version__`** — gives the same version as `trackers --version` ([#734](https://github.com/roboflow/trackers/pull/734)).
- _Fixed:_ **The docs command builder uses each tracker's own defaults** — it showed SORT values for ByteTrack and left them out of the command, so choosing an activation threshold of 0.25 ran with 0.7. It now offers all six trackers with only the options each accepts, adds MOT output, camera motion and ReID, saves a video by default, quotes paths and lists for the shell, reports numbers out of range and an output path that equals the source or the other output, and labels every input. It also flags fewer values that the command line accepts ([#733](https://github.com/roboflow/trackers/pull/733), [#746](https://github.com/roboflow/trackers/pull/746)).
- _Fixed:_ **Guides match what the code does** — install notes name the packages that the examples need, webcam examples open the camera, and claims about thresholds, track IDs and command options are corrected ([#727](https://github.com/roboflow/trackers/pull/727), [#730](https://github.com/roboflow/trackers/pull/730), [#746](https://github.com/roboflow/trackers/pull/746)).

## [2.7.2] — 2026-12-29

### Trackers

- **`McByteTracker.update()` expects RGB frames with a mask manager and BGR frames without one** — with a mask manager, pass RGB; code that passes BGR frames, as the 2.7.1 guide showed, needs to convert them. The tracker converts to BGR for camera motion compensation ([#703](https://github.com/roboflow/trackers/pull/703), [#709](https://github.com/roboflow/trackers/pull/709)).
- _Fixed:_ **McByte commands pass the right channel order** — `trackers track` with a mask manager now gives SAM and Cutie RGB frames instead of BGR. `trackers benchmark mcbyte` and `trackers inspect mcbyte` with masks no longer give camera motion compensation swapped channels. `trackers inspect mcbyte` also gives its mask-free mode BGR frames when camera motion compensation is on ([#703](https://github.com/roboflow/trackers/pull/703), [#709](https://github.com/roboflow/trackers/pull/709)).
- _Fixed:_ **OC-SORT motion directions are correct for narrow and large-coordinate boxes** — box coordinates are widened before corner sums and displacements are computed, and large integer corners are subtracted before they are rounded. On 2.7.1, the direction could come out as zero for float16 boxes, was wrong for int16 and uint16 boxes when the corner sum of only one of the two compared boxes exceeded the type limit, and lost one-pixel moves between integer boxes above `2**53`; with float16 boxes two tracks could swap IDs. One-pixel moves of float32 boxes near `2**24` are now kept too. A one-pixel integer box above `2**53` could also lose its ID in the second association pass when another track held a box of another dtype ([#704](https://github.com/roboflow/trackers/pull/704), [#713](https://github.com/roboflow/trackers/pull/713), [#716](https://github.com/roboflow/trackers/pull/716), [#720](https://github.com/roboflow/trackers/pull/720)).
- _Fixed:_ **`OCSORTTracker` counts leading empty frames toward startup grace** — tracks first matched after startup grace need `minimum_consecutive_frames` consecutive matches before receiving an ID. A track confirmed during startup grace now keeps its ID visible as long as it continues matching; before, the ID could drop out for some frames after startup ([#702](https://github.com/roboflow/trackers/pull/702)).
- _Fixed:_ **`OCSORTTracker` restarts the match streak after a miss with a repeated timestamp** — it could give an ID on the first match after the miss ([#708](https://github.com/roboflow/trackers/pull/708)).
- _Fixed:_ **`tracked_objects` repairs crossed and coincident predicted box edges** — with `XYXYStateEstimator` (the SORT and ByteTrack default) or `XCYCWHStateEstimator`, a shrinking box can develop crossed edges when its object is lost. Each affected axis is returned near its predicted centre with a target size of 0.001 px. When float32 rounding would collapse the axis, the returned edges are one representable step apart. The filter state and `update()` output are unchanged ([#701](https://github.com/roboflow/trackers/pull/701)).
- _Fixed:_ **Timestamps work when one frame lasts longer than the lost-track budget** — all six trackers removed every track before association in that case, e.g. with `frame_rate=0.5` and the default `lost_track_buffer=30`, or at any frame rate with `lost_track_buffer=0`, so no ID was kept. Before matching, an active track gets 1.5 nominal frame periods when its configured budget is shorter than one period, so a skipped frame still expires it. At high frame rates only `lost_track_buffer=0` gives a budget that short. With timestamps rounded to milliseconds, one frame and two can then still read alike above about 666 FPS, and near 500 FPS on a half-millisecond boundary; at about 1000 FPS, from about 2000 FPS rarely just above 500 FPS and above about a million FPS on a Unix clock a track seen on every frame can expire. At hundreds of thousands of FPS on a Unix clock, timestamps can also be too coarse to hold the 1.5-period limit exactly. Tracks that have already missed a prediction step keep their configured budget ([#698](https://github.com/roboflow/trackers/pull/698), [#710](https://github.com/roboflow/trackers/pull/710), [#712](https://github.com/roboflow/trackers/pull/712), [#717](https://github.com/roboflow/trackers/pull/717), [#720](https://github.com/roboflow/trackers/pull/720)).
- _Fixed:_ **Timestamped tracks survive the full lost-track budget** — positive budgets allow for whole-millisecond rounding and floating-point error. Tracks outside that allowance expire before association ([#692](https://github.com/roboflow/trackers/pull/692)).

### Motion & utilities

- _Fixed:_ **GIoU, DIoU and CIoU are correct for narrow, mixed-type and large-coordinate boxes** — on 2.7.1, a float16 600 × 400 box or a float32 box `2**64` wide compared with itself gave `nan` GIoU and zero DIoU and CIoU, narrow integer boxes such as int16 600 × 400 could get a wrong GIoU, DIoU or CIoU, large integer boxes and float32 boxes near `2**24` could get a wrong DIoU or CIoU (and GIoU where a large integer box area overflowed its type), and a float32 box scored against the same box in float64 or int64 could score above 1. Float32 boxes about `2**-80` wide also scored 0 against themselves, and a float16 box beside a float32 box near the float32 limit gave `nan`. Coordinates are now widened to one type before areas and distances are computed, pairs with a float32 corner beyond `2**62` or a side below `2**-62` are computed in float64, and large integer corners are subtracted before they are rounded. Scores for ordinary boxes can differ in the last bits ([#696](https://github.com/roboflow/trackers/pull/696), [#710](https://github.com/roboflow/trackers/pull/710), [#713](https://github.com/roboflow/trackers/pull/713), [#716](https://github.com/roboflow/trackers/pull/716), [#718](https://github.com/roboflow/trackers/pull/718), [#720](https://github.com/roboflow/trackers/pull/720)).
- _Fixed:_ **OC-SORT box conversion keeps area and centre correct** — `xyxy_to_xcycsr` widens float16 and integer inputs before multiplying width by height, and takes the centre of a large 64-bit integer box from the exact sum of its corners ([#695](https://github.com/roboflow/trackers/pull/695), [#718](https://github.com/roboflow/trackers/pull/718)).

### Evaluation

- **Identity metrics are computed faster on sequences with many unique IDs** — the assignment is now solved directly on the match-count matrix instead of on two padded cost matrices. IDF1, IDTP, IDFN and IDFP are unchanged ([#705](https://github.com/roboflow/trackers/pull/705)).
- **CLEAR, HOTA and Identity require a `(num_gt, num_tracker)` matrix on every frame** — pass it also when one side is empty. Empty placeholders of shape `(0,)` or `(0, 0)`, accepted and scored correctly before, now raise `ValueError` unless that is the matching shape ([#699](https://github.com/roboflow/trackers/pull/699)).
- _Fixed:_ **IoU and IoA are correct for narrow and wide integer boxes** — narrow `xywh` coordinates are widened before widths and heights are added. 64-bit integer endpoints no longer wrap, and 64-bit integer corners beyond `2**52` are subtracted exactly before they are rounded to float64, for `xyxy` input and against floating-point boxes too. Exact arithmetic makes IoU, IoA, GIoU, DIoU and CIoU of 64-bit integer boxes beyond `2**52` much slower. On 2.7.1, an int64 `xywh` box ending at `2**63` scored 0 against itself, and int64 `xyxy` boxes at `2**60` with a true IoU of 0.3333 scored 0 ([#700](https://github.com/roboflow/trackers/pull/700), [#718](https://github.com/roboflow/trackers/pull/718), [#720](https://github.com/roboflow/trackers/pull/720), [#721](https://github.com/roboflow/trackers/pull/721)).
- _Fixed:_ **CLEAR, HOTA and Identity reject misaligned metric inputs** — direct metric calls raise `ValueError` when frame counts differ or a similarity matrix does not match the ground-truth and tracker ID counts for its frame. Before, a tracker output cut short could score 1.0 ([#699](https://github.com/roboflow/trackers/pull/699)).

### Tuning

- _Fixed:_ **`Tuner` skips indented comment lines in a `seqmap`** — a line such as `  # note` was kept as a sequence name, so the constructor looked for files for a sequence named `# note`. The tuner now strips each line before checking for `#` ([#691](https://github.com/roboflow/trackers/pull/691)).

### CLI

- _Fixed:_ **Inspect rejects non-finite box coordinates** — `trackers inspect sam` stops before SAM prediction, and the Cutie and MaskManager commands report a non-finite scheduled box before processing any frame. Selected ground-truth replay boxes are checked too, also outside the replayed frames. Infinite coordinates were previously clipped to the image edge and are now rejected ([#685](https://github.com/roboflow/trackers/pull/685), [#718](https://github.com/roboflow/trackers/pull/718)).

### I/O & datasets

- _Fixed:_ **MOT loaders reject non-finite frames and non-finite or out-of-range ids and classes** — `load_mot_file` (used by `trackers eval`, `trackers tune` and `trackers track`) raised `OverflowError` for an infinite frame number, and cast `nan`, `inf` or out-of-range ids and classes to an arbitrary integer with only a `RuntimeWarning`, so the bad rows were scored under a wrong id. It now raises `ValueError` naming the file and the bad field, and the frame for a bad id or class. A line the CSV reader rejects, such as one with an oversized field, raises `ValueError` too instead of `csv.Error`. Values are parsed as 64-bit floats, so the range check is not exact beyond `±2**53`. The detection-file reader used by `trackers benchmark mcbyte` and `trackers inspect mcbyte` reports a non-finite frame number as an unparsable line. Fractional values are still truncated, as TrackEval reads them ([#680](https://github.com/roboflow/trackers/pull/680), [#720](https://github.com/roboflow/trackers/pull/720)).
- _Fixed:_ **`trackers track` reports a bad MOT file as an error** — a missing or unreadable `--detection.mot_file`, or one the MOT loader rejects, ended in a traceback. It now prints `Error: ...` and exits 1 ([#720](https://github.com/roboflow/trackers/pull/720)).

## [2.7.1] — 2026-11-26

### Trackers

- **SORT and ByteTrack batch the Kalman correction across matched tracklets** — each frame's matched tracklets (ByteTrack high- and low-confidence stages, SORT) are corrected with one stacked linear-algebra pass instead of one small update per track. New helpers: `KalmanFilter.update_batch` (`trackers.utils.kalman_filter`), `BaseStateEstimator.update_batch` (`trackers.utils.state_representations`), `BaseTracklet.update_batch` and `BaseTracklet.mark_updated` (`trackers.utils.base_tracklet`). Falls back to per-tracklet `update()` for mixed estimator types, differing measurement models, or subclasses overriding `update`. Contributor-reported, not re-run for these notes: on the MOT17-val tracking stage ByteTrack gains 30.7% FPS and SORT 41.6% FPS, with identical IDs and boxes on 7,939 frames ([#657](https://github.com/roboflow/trackers/pull/657)).

### Re-ID

- _Fixed:_ **`extract_ground_truth_embeddings` skips hidden directories** when discovering ground-truth sequences ([#654](https://github.com/roboflow/trackers/pull/654)).

### Motion & utilities

- _Fixed:_ **CMC no longer swaps the corner velocities of a shrinking `XYXYStateEstimator` box** — `_warp_kalman_states` sorted XYXY velocities per axis, so with `BoTSORTTracker`, `McByteTracker` or `OCSORTTracker` on the non-default XYXY estimator, every CMC step, even an identity transform, swapped a shrinking box's velocities and the filter predicted it growing. Velocities are no longer sorted: each is mapped through the linear part and stays with the corner that becomes the new edge, so for an upright box a warped velocity equals the motion of the warped box as long as one step does not invert the box. ([#662](https://github.com/roboflow/trackers/pull/662))
- _Fixed:_ **`MotionAwareTraceAnnotator` preserves offscreen trajectory segments** — consecutive projected points are drawn as paths with gaps only for non-finite points, instead of dropping offscreen points and drawing shortcuts; far thick segments are clipped to the frame plus stroke margin ([#667](https://github.com/roboflow/trackers/pull/667)).
- _Fixed:_ **CMC propagates the `XYXYStateEstimator` covariance with the corner swap** — when an axis-aligned transform reflected the frame, or the stored box was inverted, the corner states and velocities were relabelled but the covariance stayed on the original indices, so variances sat on the wrong edge and the Kalman gain was off. The covariance is now propagated with the same corner relabelling. The XYXY update applies when both off-diagonal coefficients have magnitude at most 1e-6, including when a reflection swaps edges of an upright box. Larger cross-axis terms leave the covariance unchanged. Centre-based estimators retain their existing update ([#678](https://github.com/roboflow/trackers/pull/678)).

### Evaluation

- _Fixed:_ **MOT evaluation no longer silently drops ground-truth rows with a class below 1** — MOT15-style files, and the example in the evaluation docs, carry `-1` in column 8, which the loader reads as the class. Those rows matched no scored class, so they were dropped with no warning: predictions identical to an all `-1` file gave MOTA 0 and every prediction a false positive. `evaluate_mot_sequence` and `evaluate_mot_sequences` now raise `ValueError` when a row not marked ignored has a class below 1 that the class config does not name, and `trackers eval` exits 1 with that message. The message names the file and the classes, and gives a `class_config` value that scores those rows alongside the classes already scored. A file mixing class 1 with such rows used to return numbers for the class 1 rows only and now raises too. Classes of 1 and above, ignored rows and tracker files are not checked. `trackers tune` has no `class_config` option, so there the file has to be fixed ([#661](https://github.com/roboflow/trackers/pull/661)).
- _Fixed:_ **Evaluation tables no longer show uncomputed columns as zero** — unavailable or misspelled columns are skipped with a warning naming them. Valid requested columns remain visible, and if none are valid the table uses available default columns. `trackers eval --output` still saves computed results ([#660](https://github.com/roboflow/trackers/pull/660)).
- _Fixed:_ **`trackers eval` scores a results file with no rows as a tracker that output nothing** — a sequence where `trackers track` found no tracks writes such a file, and it used to raise `ValueError` and abort the whole benchmark. It now counts every scored ground-truth box as a miss and scores zero. A ground-truth file with no rows is still an error ([#659](https://github.com/roboflow/trackers/pull/659)).
- _Fixed:_ **`evaluate_mot_sequences(..., seqmap=...)` resolves the layout from the selected sequences** — a seqmap file stored inside `gt_dir` no longer forces the flat layout; the map file and aliases are excluded, and the other layout is used when only it contains every selected sequence ([#668](https://github.com/roboflow/trackers/pull/668)).
- _Fixed:_ **A byte order mark no longer breaks empty results files or seqmaps** — a results file holding only a UTF-8 byte order mark made `evaluate_mot_sequence` raise `No valid data found` instead of scoring the sequence as having no predictions, because the emptiness check and the loader decoded the same bytes differently. A seqmap starting with a byte order mark put the mark into its first entry, so a header row was not recognised and the first sequence was looked up under a name with the mark. Both ignore a leading UTF-8 mark. An empty ground-truth file still raises. Unmarked seqmaps use the runtime's text encoding and fall back to UTF-8 if needed ([#678](https://github.com/roboflow/trackers/pull/678)).

### Tuning

- _Fixed:_ **`Tuner` accepts MOT-layout ground truth** — `{seq}/gt/gt.txt` as well as flat `{seq}.txt`, using the same layout detection as evaluation. The `gt_dir` docs are updated, and the CI test job now installs `--extra tune` so tuner tests run ([#563](https://github.com/roboflow/trackers/pull/563)).
- _Fixed:_ **`Tuner` skips hidden files when discovering detection sequences** without a `seqmap`, such as macOS `._MOT17-02.txt` files ([#675](https://github.com/roboflow/trackers/pull/675)).
- _Fixed:_ **`Tuner` handles a seqmap kept in `gt_dir`** — a seqmap stored in the ground-truth folder under the name of a selected sequence was parsed as ground truth and aborted the study with `Invalid MOT format`. Preflight excludes the map and reports missing ground truth if no valid candidate exists. Trials use the sequence selection and ground-truth paths validated at construction, including when the map is edited or atomically saved. A leading UTF-8 byte order mark is ignored ([#678](https://github.com/roboflow/trackers/pull/678)).

### CLI

- _Fixed:_ **CLI help describes commands and their options** — `trackers --help` shows command summaries. Run `trackers <command> --help` (for example, `trackers track --help`) for option descriptions. The new runtime dependency `docstring-parser>=0.17` lets jsonargparse read these descriptions from docstrings. Previously, `track`, `eval`, `tune` and `download` displayed Python function representations, and dataclass options showed only their type and default ([#670](https://github.com/roboflow/trackers/pull/670)).

### I/O & datasets

- _Fixed:_ **Frames under non-ASCII paths on Windows** — image-folder sources, MOT `img1` frames and the `trackers inspect` commands failed to read or save images whose path had characters outside ASCII, such as an accented, Cyrillic or CJK folder name, because OpenCV reads Windows paths in the ANSI code page. These files are now read and written through NumPy and decoded or encoded with OpenCV ([#669](https://github.com/roboflow/trackers/pull/669)).
- _Fixed:_ **MOT and detection files saved with a UTF-8 byte order mark now load** — `load_mot_file` (used by `trackers eval`, `trackers track`, the tuner and ReID calibration) and the detection-file reader behind `trackers benchmark` and `trackers inspect` read the mark that Excel's "CSV UTF-8" export and some Windows editors put at the start of a file as part of the first frame number, so a valid `gt.txt` or `det.txt` failed with `Invalid frame number` or `Could not parse detection line 1`. Both readers now open files as `utf-8-sig`, which drops a leading mark and reads every other UTF-8 file unchanged ([#656](https://github.com/roboflow/trackers/pull/656)).
- _Fixed:_ **Downloads isolate and verify temporary payloads** — each download stages into its own temporary directory beside the destination, the MD5 is verified on the staged file, and the destination is then replaced atomically. Concurrent downloads no longer share a `.tmp` path, and a failed download no longer deletes an existing cached file first ([#674](https://github.com/roboflow/trackers/pull/674)).

### Packaging & docs

- **runtime dependency floor `pydeprecate>=0.12.0`** — was `>=0.8.0`; McByte deprecation shims now pass `message_template` ([#676](https://github.com/roboflow/trackers/pull/676)).
- _Fixed:_ **docs site structured data (JSON-LD) corrected** — docs-only, no package change ([#584](https://github.com/roboflow/trackers/pull/584)).
- _Fixed:_ **docs match current behaviour** — the tuning guide says ground-truth class values below 1 are rejected and no `-1` belongs there, the McByte rows describe mask-conditioned association as enabled only when the mask manager is on, `iou_variant` is documented as ignored by C-BIoU, `trackers eval` is documented as scoring CLEAR by default, and the evaluation guide covers skipped columns and empty results files. Docs-only, no package change ([#678](https://github.com/roboflow/trackers/pull/678)).

## [2.7.0] — 2026-11-05

### Trackers

- **`OCSORTTracker` camera motion compensation** — opt-in `enable_cmc` / `cmc_method` / `cmc_downscale`, as on BoT-SORT and McByte. With `enable_cmc=True` and the frame passed to `update()`, the shared `CMC` estimate warps every track's Kalman state, stored observations (OCM/OCR/velocity) and frozen ORU state before association. Off by default, so defaults and benchmark numbers are unchanged. Contributor-reported validation runs with YOLOX detections gain on MOT17 and SportsMOT and lose slightly on DanceTrack, so leave it off for static cameras ([#611](https://github.com/roboflow/trackers/pull/611)).
- **`BoTSORTTracker.update()` takes a keyword-only `cmc_transform`** — a per-frame 2x3 affine (previous to current frame, the `CMC.estimate()` convention) from external registration, applied in place of the internal estimate regardless of `enable_cmc`. Passing both `frame` and `cmc_transform`, or a malformed matrix (non-finite, 3x3, wrong shape), raises `ValueError` before any state change. `CBIoUTracker.update()` accepts it but ignores it with a `UserWarning` ([#610](https://github.com/roboflow/trackers/pull/610), [#609](https://github.com/roboflow/trackers/issues/609)).
- **McByte `cmc_downscale` now defaults to `6`** — median CMC latency halves versus `2` on the 45-clip 1280x720 SportsMOT validation split and passes the dataset-level mean/median quality criterion. Ground-truth detections, masks disabled; 9/45 clips regressed under the earlier strict per-clip gate. Pass `cmc_downscale=2` for the previous behavior. `CMCConfig` and `BoTSORTTracker` stay at `2` ([#538](https://github.com/roboflow/trackers/pull/538)).
- **McByte skips mask-only association work when mask evidence is unavailable** — clear-match locking and reduced assignment are kept ([#573](https://github.com/roboflow/trackers/pull/573)).
- **the mask stack (SAM generation, Cutie propagation, `MaskManager`) moved from `trackers.core.mcbyte.masks` to `trackers.core.masks`** — since it is not McByte-specific ([#543](https://github.com/roboflow/trackers/pull/543)).
- **`BoTSORTTracklet` and `McByteTracklet` share scale-aware noise code** in `trackers.utils.scale_aware_tracklet.ScaleAwareNoiseTracklet` (`_diagonal_matrix` moved to `trackers.utils.matrix`), and the BoT-SORT / C-BIoU / McByte noise refresh no longer decodes full boxes. No public API or output change ([#596](https://github.com/roboflow/trackers/pull/596)).
- _Deprecated:_ **package-level `MaskGenerator`, `MaskPropagator`, `MaskOutput`, `TrackletSnapshot` and `mask_manager.MaskManager` keep deprecation shims until 3.0** — import from `trackers.core.masks` or `trackers.core.masks.manager`. Deep modules `trackers.core.mcbyte.masks.{base,sam,cutie,dummy}` are removed without shims ([#543](https://github.com/roboflow/trackers/pull/543)).
- _Fixed:_ **OC-SORT observation-centric re-update (ORU) no longer corrupts `XCYCWHStateEstimator` tracks**. It replayed interpolated boxes into the Kalman filter as raw `[x1, y1, x2, y2]`, bypassing `bbox_to_measurement`, so re-acquisition after a miss left the posterior far from the detection (`[81.9, 38.1, 217.2, 200.0]` instead of `[140, 100, 190, 200]` for a 50x100 box after a two-frame miss) without an error. Virtual boxes are now encoded first. `XCYCSRStateEstimator` and `XYXYStateEstimator` output is bit-identical ([#614](https://github.com/roboflow/trackers/pull/614)).
- _Fixed:_ **`update()` validates detections before mutating state** — in all six trackers. A NaN/inf `xyxy` used to raise only after tracks were predicted and the timestamp anchor advanced (and, in ByteTrack, stage-1 matches applied and IDs allocated), leaving a retrying caller with aged or half-updated tracks. Low-confidence non-finite rows, silently ignored by OC-SORT, BoT-SORT, C-BIoU and McByte, now raise too ([#613](https://github.com/roboflow/trackers/pull/613)).
- _Fixed:_ **empty `update()` results keep the input's `data` keys, `mask`, `metadata` and dtypes** — instead of coming from `sv.Detections.empty()`; `result.data["class_name"]` no longer raises `KeyError` on empty frames. Non-empty results are unchanged ([#638](https://github.com/roboflow/trackers/pull/638)).
- _Fixed:_ **`BoTSORTTracker` positional constructor parameter order from 2.6.1 is restored** — correcting a development regression from #611 ([#658](https://github.com/roboflow/trackers/pull/658)).

### Re-ID

- **optional BoT-SORT appearance Re-ID** — `BoTSORTTracker(reid_model=..., reid_config=ReIDConfig(...))` takes an encoder object or model-source string. The `trackers[reid]` extra pins `reid==0.1.0` and includes Matplotlib. Embeddings augment the first and unconfirmed association stages; the low-confidence second stage stays geometry-only. Off by default, needs a BGR frame on every `update()`, BoT-SORT only ([#511](https://github.com/roboflow/trackers/pull/511), [#655](https://github.com/roboflow/trackers/pull/655)).
- **selectable fusion** — `ReIDConfig(fusion="botsort")` takes the better geometric/appearance score; opt-in `fusion="adaptive"` adds appearance with a capped best-versus-runner-up margin bonus, adapted from Deep OC-SORT's appearance weighting (not a new tracker). Both gate appearance by distance `0.5 * (1 - cosine)` (`appearance_threshold=0.25`) and standard-IoU proximity (`proximity_threshold=0.5`). Adaptive defaults: `appearance_weight=0.75`, `adaptive_weight_cap=0.5`. Its similarity can reach 2.25, so retune first/unconfirmed association thresholds when switching ([#511](https://github.com/roboflow/trackers/pull/511)).
- **tuning and analysis helpers in `trackers.reid`** — `ReIDEncoder`, `FeatureBank`, embedding extraction, appearance similarity, balanced same/different-identity sampling, acceptance rates, ROC AUC, frame-gap sweeps and plots. `Tuner` adds per-run `search_space`, `fixed_defaults` (overridden by `fixed_params`) and opt-in `cache_embeddings=False`; conditional nested `reid_config.*` search fields need a fixed encoder and `images_dir`. CLI `track` and `tune` accept `--reid.*`; `track` also `--tracker.reid_config.*` ([#511](https://github.com/roboflow/trackers/pull/511)).

### Evaluation

- **MOT ground-truth classes come from a `MOTClassConfig`** — the `mot17` default, a `mot20` preset that treats class 6 as a distractor, or a custom config. Accepted as `class_config` by `evaluate_mot_sequence` / `evaluate_mot_sequences` and as `--class_config` on `trackers eval`; a `UserWarning` fires when a MOT20 sequence is scored with `mot17`. Default MOT17 behavior is unchanged ([#597](https://github.com/roboflow/trackers/pull/597), [#598](https://github.com/roboflow/trackers/pull/598)).
- **lower evaluation and prediction overhead** — vectorized Identity ID remapping, fewer overlap temporaries and distractor-membership work, direct small diagonal covariance construction, and OC-SORT reuse of the predicted box. No fresh benchmark was run for these notes ([#574](https://github.com/roboflow/trackers/pull/574), [#576](https://github.com/roboflow/trackers/pull/576), [#577](https://github.com/roboflow/trackers/pull/577), [#578](https://github.com/roboflow/trackers/pull/578), [#579](https://github.com/roboflow/trackers/pull/579), [#580](https://github.com/roboflow/trackers/pull/580)).
- _Fixed:_ **unknown metric families are rejected before file I/O** — use `CLEAR`, `HOTA` or `Identity`. The single-sequence path no longer returns empty metrics for unsupported names ([#598](https://github.com/roboflow/trackers/pull/598)).
- _Fixed:_ **`evaluate_mot_sequences` no longer discovers hidden directories as MOT-layout sequences**. The filter tested `p.name`, always `gt.txt` in `<seq>/gt/gt.txt`, so a hidden backup copy of a sequence was evaluated and aborted the run with `FileNotFoundError: Tracker file not found: .../.MOT17-02-backup.txt`. It now tests the sequence directory name, so a MOT-layout directory whose own name starts with `.` is no longer discovered; list it in a `seqmap`. Layout detection also skips hidden files, so a hidden `.txt` at the root of a MOT-layout `gt_dir` no longer fails with `ValueError: No sequences found` ([#642](https://github.com/roboflow/trackers/pull/642)).
- _Fixed:_ **`trackers eval` names a `<seq>/gt/gt.txt` sequence `<seq>` instead of `gt`** in the results table, `SequenceResult.sequence` and the `--output` JSON (relative paths resolve against the working directory). Other ground-truth files keep their stem. Scripts matching the literal `gt` need updating ([#634](https://github.com/roboflow/trackers/issues/634), [#635](https://github.com/roboflow/trackers/pull/635)).

### CLI

- _Breaking:_ **`trackers.scripts` is removed** — use the `trackers` executable or `python -m trackers.cli`. Direct imports from the old implementation modules need migration ([#413](https://github.com/roboflow/trackers/pull/413), [#543](https://github.com/roboflow/trackers/pull/543)).
- _Deprecated:_ **legacy spellings** (renamed track/detection/output/show/filter flags, long `minimum_`/`maximum_` prefixes, old list forms, positional download dataset selection) warn and are removed in 2.10.0. Use the grouped interface and do not combine a legacy flag with its replacement. `--tracker NAME` stays as shorthand for `--tracker.name NAME` ([#413](https://github.com/roboflow/trackers/pull/413), [#552](https://github.com/roboflow/trackers/pull/552)).
- _Deprecated:_ **`trackers eval --tracker` / `--tracker_dir` are renamed `--predictions` / `--predictions_dir`** — old spellings emit `FutureWarning` and are removed in 2.10.0 ([#541](https://github.com/roboflow/trackers/pull/541)).
- **grouped CLI and YAML configuration** — `jsonargparse` replaces argparse, with `--config` and grouped `--detection.*`, `--filters.*`, `--output.*`, `--show.*` and tracker settings. The registry exposes IoU variants, state estimators and McByte mask configuration; hyphens/underscores normalize in option names and booleans accept explicit values. Python constructor parameter names are unchanged ([#413](https://github.com/roboflow/trackers/pull/413), [#552](https://github.com/roboflow/trackers/pull/552)).
- **`trackers benchmark mcbyte`** runs McByte over complete MOT17, DanceTrack, SportsMOT or SoccerNet-tracking test sets and writes MOTChallenge-format results. Flags cover dataset (`--dataset`), per-dataset detection/image roots (`--dataset_roots`), device, output location, CMC method/downscale, isolated mask matching, skip-existing and partial-result retention ([#541](https://github.com/roboflow/trackers/pull/541), [#543](https://github.com/roboflow/trackers/pull/543)).
- **`trackers inspect` group** for visual validation of the mask stack and McByte: `inspect sam`, `inspect cutie`, `inspect mask-manager` (from command-line boxes or a MOT ground-truth file) and `inspect mcbyte` (locked-IoU baseline against full mask-conditioned McByte). Each writes annotated frames into a timestamped run directory ([#543](https://github.com/roboflow/trackers/pull/543)).
- **CLI tracking initializes the tracker with a finite positive source FPS** unless `--tracker.frame_rate` is set, correcting buffer/lifetime behavior on non-30-FPS input. Pass `--tracker.frame_rate 30` for the previous setting ([#569](https://github.com/roboflow/trackers/pull/569)).

### Packaging & docs

- _Breaking:_ **dependency floor** — `supervision>=0.31.0` replaces `>=0.26.1`, and the base install adds `jsonargparse>=4.48.0,<5`. Python stays `>=3.10` ([#413](https://github.com/roboflow/trackers/pull/413), [#639](https://github.com/roboflow/trackers/pull/639)).
- **three cookbooks** linked from Tutorials: Re-ID with appearance-threshold analysis, BoT-SORT camera-motion compensation and McByte mask tracking. They target 2.7.0 and need the stated external models, datasets and optional dependencies ([#511](https://github.com/roboflow/trackers/pull/511), [#630](https://github.com/roboflow/trackers/pull/630)).
- **documentation reorganized into usage, tuning, developer and evaluation sections** — with CLI/migration, inspect and benchmark-runner guides, and the changelog and contribution guidance exposed on the site ([#548](https://github.com/roboflow/trackers/pull/548), [#549](https://github.com/roboflow/trackers/pull/549), [#551](https://github.com/roboflow/trackers/pull/551), [#553](https://github.com/roboflow/trackers/pull/553), [#565](https://github.com/roboflow/trackers/pull/565)).
- **development/documentation locks, pre-commit hooks and GitHub Actions updated** — build CI selects Python 3.12, a build-job choice and not a Python minimum increase ([#625](https://github.com/roboflow/trackers/pull/625), [#648](https://github.com/roboflow/trackers/pull/648)).

## [2.6.1] — 2026-09-25

### Trackers

- _Fixed:_ **`GIoU` no longer scores a malformed box above `0`**. `_compute_iou_and_enclosing` did not clamp box area, so a box inverted on both axes got a positive area, inflated the union past the enclosing area and turned GIoU's penalty into a bonus (over `+29` on random malformed input, far outside `[-1, 1]`). Extents are now clamped at zero like the intersection. Affects `GIoU` only, reachable with `iou=GIoU()`; `IoU`/`BIoU` do not use the helper and `DIoU`/`CIoU` are byte-identical. Well-formed boxes are bit-identical ([#589](https://github.com/roboflow/trackers/pull/589)).
- _Fixed:_ **OC-SORT returns detections below `high_conf_det_threshold` with `tracker_id=-1`** instead of dropping them, matching `SORTTracker` / `ByteTrackTracker` and the documented one-row-per-detection contract. Callers may see additional `tracker_id == -1` rows ([#566](https://github.com/roboflow/trackers/pull/566)).
- _Fixed:_ **McByte mask cleanup survives deferred delivery** — removed tracklet IDs stay queued until the mask pipeline receives them, across skipped frames, duplicate timestamps and recoverable CUDA out-of-memory failures, including tracks pruned early during timestamp updates ([#568](https://github.com/roboflow/trackers/pull/568)).
- _Fixed:_ **BoT-SORT and McByte refresh only the Kalman noise matrix the current step uses** — `Q` on prediction, `R` on measurement update ([#567](https://github.com/roboflow/trackers/pull/567)).

### Motion & utilities

- _Fixed:_ **batched `xcycsr_to_xyxy` decodes integer input to `float64`** — keeping fractional coordinates; `float32` stays `float32`. Convert explicitly if you relied on the truncated integer dtype ([#557](https://github.com/roboflow/trackers/pull/557)).

### I/O & datasets

- _Fixed:_ **image-directory frames use natural filename order** (`2.jpg` before `10.jpg`); zero-padded and non-numeric names keep their order ([#558](https://github.com/roboflow/trackers/pull/558)).

### Packaging & docs

- _Fixed:_ **Mike-deployed documentation URLs (canonical, Open Graph, structured data, sitemap) point at the `/latest/` alias** without nesting the numbered version ([#582](https://github.com/roboflow/trackers/pull/582)).
- **McByte benchmark and comparison tables** — tracker defaults, quickstart and evaluation guidance, dataset details, README terminology, search-result titles and video poster frames updated for this release ([#539](https://github.com/roboflow/trackers/pull/539), [#547](https://github.com/roboflow/trackers/pull/547), [#555](https://github.com/roboflow/trackers/pull/555), [#564](https://github.com/roboflow/trackers/pull/564), [#583](https://github.com/roboflow/trackers/pull/583), [#585](https://github.com/roboflow/trackers/pull/585), [#587](https://github.com/roboflow/trackers/pull/587)).

## [2.6.0] — 2026-08-06

### Trackers

- _Breaking:_ **invalid lost-track buffer settings raise `ValueError`** — `lost_track_buffer` must be non-negative and `frame_rate` finite and positive for `SORTTracker`, `ByteTrackTracker`, `OCSORTTracker`, `BoTSORTTracker` and `CBIoUTracker`. `lost_track_buffer=0` stays valid (no grace period) ([#420](https://github.com/roboflow/trackers/pull/420)).
- _Breaking:_ **confirmed tracks survive one additional missed frame** — all trackers changed from `time_since_update < maximum_frames_without_update` to `<=`, matching OC-SORT's earlier behavior. Expect small IDSW/HOTA shifts when comparing across this version ([#420](https://github.com/roboflow/trackers/pull/420)).
- **`McByteTracker`** — mask-conditioned ByteTrack with SAM box-mask generation and Cutie propagation, exported with `McByteMaskConfig` and CLI-discoverable. New `trackers[mask]` extra installs `torch`, `torchvision`, `rf-segment-anything` and `rf-cutie[inference]` (now from PyPI, not git). Device defaults to `"auto"` (CUDA → MPS → CPU). Cutie is tunable through `cutie_max_internal_size` (480), `cutie_mem_every` (10) and `cutie_use_long_term` (`True`); `cutie_channels_last`, `cutie_compile` and AMP are off by default; `minimum_mask_creation_frames` (3) defers SAM/Cutie encoding for short-lived tracklets. Frames are **RGB**, unlike the BGR the other trackers expect. Mask checkpoints load with `weights_only=True` (CWE-502 guard) ([#388](https://github.com/roboflow/trackers/pull/388), [#418](https://github.com/roboflow/trackers/pull/418), [#441](https://github.com/roboflow/trackers/pull/441), [#452](https://github.com/roboflow/trackers/pull/452), [#459](https://github.com/roboflow/trackers/pull/459), [#481](https://github.com/roboflow/trackers/pull/481), [#491](https://github.com/roboflow/trackers/pull/491), [#508](https://github.com/roboflow/trackers/pull/508), [#513](https://github.com/roboflow/trackers/pull/513), [#519](https://github.com/roboflow/trackers/pull/519), [#520](https://github.com/roboflow/trackers/pull/520), [#521](https://github.com/roboflow/trackers/pull/521), [#522](https://github.com/roboflow/trackers/pull/522), [#523](https://github.com/roboflow/trackers/pull/523), [#524](https://github.com/roboflow/trackers/pull/524), [#525](https://github.com/roboflow/trackers/pull/525), [#526](https://github.com/roboflow/trackers/pull/526), [#529](https://github.com/roboflow/trackers/pull/529), [#532](https://github.com/roboflow/trackers/pull/532)).
- **optional `timestamp=` on `BaseTracker.update()`** — all six trackers convert elapsed seconds into Kalman frame units and prune lost tracks on a seconds budget; without it, fixed-rate behavior is unchanged ([#446](https://github.com/roboflow/trackers/pull/446)).
- **bit-identical speedups** — ~38% lower BoT-SORT/C-BIoU predict cost from cached transition/noise matrices and deferred DWNA calibration, predicted boxes cached across association stages, fewer Kalman-estimator copies, tidier OC-SORT association ([#522](https://github.com/roboflow/trackers/pull/522), [#527](https://github.com/roboflow/trackers/pull/527), [#528](https://github.com/roboflow/trackers/pull/528)).
- _Fixed:_ **positive low-FPS `lost_track_buffer` values scale with `ceil(...)`** instead of collapsing to zero, and confirmed tracks survive exactly the scaled number of missed frames ([#420](https://github.com/roboflow/trackers/pull/420)).
- _Fixed:_ **BoT-SORT / C-BIoU first-frame tracks activated instantly are no longer dropped on a single miss** — sticky maturity triggers once a real `tracker_id` is assigned, as in ByteTrack, removing a default-config ID switch ([#478](https://github.com/roboflow/trackers/pull/478), [#504](https://github.com/roboflow/trackers/pull/504)).
- _Fixed:_ **ByteTrack / BoT-SORT / C-BIoU return unmatched detections between `high_conf_det_threshold` and `track_activation_threshold` with `tracker_id=-1`** instead of dropping them, matching the `update()` contract. Callers may see additional `tracker_id == -1` rows ([#475](https://github.com/roboflow/trackers/pull/475)).
- _Fixed:_ **signed IoU variants are clamped to `[0, 1]` before score fusion** — so CIoU's ~-1.5 floor no longer yields negative fused similarities; a no-op for GIoU/DIoU ([#476](https://github.com/roboflow/trackers/pull/476)).
- _Fixed:_ **OC-SORT Kalman scale stays positive across frame-step gaps** — `clamp_velocity` no longer lets it collapse negative over long timestamp gaps ([#509](https://github.com/roboflow/trackers/pull/509)).

### Motion & utilities

- **`KalmanMotionModel` in `trackers.utils.motion_models`** supplies the Kalman `F` and `Q` for a given `frame_step`: a constant-velocity `F` (`constant_velocity_F`) and `ScalableProcessNoise` for the tuned `Q`, DWNA-scaled on timestamp gaps ([#446](https://github.com/roboflow/trackers/pull/446)).
- **CMC sparse optical-flow status-mask filtering is vectorized** — ~24x faster for that operation, with bit-identical output ([#522](https://github.com/roboflow/trackers/pull/522)).
- _Fixed:_ **CMC handles mid-stream resolution changes** in optical-flow motion estimation with a re-sync/resize path ([#505](https://github.com/roboflow/trackers/pull/505)).
- _Fixed:_ **CMC no longer crashes in `cv2.resize` on tiny downscaled images** — dimensions clamp to `max(1, ...)`, covering 1x1, 1x3 and 3x1 ([#488](https://github.com/roboflow/trackers/pull/488)).
- _Fixed:_ **`xcycsr_to_xyxy` returns height `0` instead of `inf` on zero-aspect boxes** via an `r1 != 0` guard ([#485](https://github.com/roboflow/trackers/pull/485)).

### I/O & datasets

- _Fixed:_ **`VideoOutput` resizes frames to the writer's configured size** on mid-stream resolution change (`INTER_AREA` on downscale only) ([#514](https://github.com/roboflow/trackers/pull/514)).
- _Security:_ **ZIP extraction is hardened against Zip Slip / path traversal (CWE-22)** — archive members with absolute paths, traversal segments, empty names or Windows backslash paths are rejected, and validated archives cannot write outside the destination, including path-swap protection ([#495](https://github.com/roboflow/trackers/pull/495)).

### Packaging & docs

- **`pydeprecate` constraint raised from `>=0.7.0` to `>=0.8.0`** — build backend migrated from `hatchling` to `setuptools` with `src`-layout discovery and `py.typed` support ([#492](https://github.com/roboflow/trackers/pull/492)).
- _Fixed:_ **package builds for the `src` layout** — corrected `setuptools` discovery and `py.typed` support, plus release CI artifact handling and publish triggers ([#492](https://github.com/roboflow/trackers/pull/492)).

## [2.5.0] — 2026-06-24

### Trackers

- _Breaking:_ **internal tracklet ID counters are removed** — each tracker instance now allocates IDs. Internal `*Tracklet` subclassers should assign `tracklet.tracker_id` directly, using `self._allocate_tracker_id()` from `BaseTracker` in custom trackers ([#419](https://github.com/roboflow/trackers/pull/419)).
- _Deprecated:_ **`SORTTracker.trackers` is an alias for `.tracks`** — emits `FutureWarning` since 2.5 and is removed in 3.0. `SORTTracker` itself is not deprecated ([#460](https://github.com/roboflow/trackers/pull/460)).
- **pluggable IoU** — `iou=` on `SORTTracker`, `ByteTrackTracker`, `OCSORTTracker` and `BoTSORTTracker` accepts any `BaseIoU` subclass (`trackers.utils.iou`), with built-ins `IoU`, `GIoU`, `DIoU`, `CIoU` and `BIoU` (Buffered IoU). Subclass `BaseIoU` and override `_compute` for a custom metric. Signed variants override `normalize_for_fusion` to shift `[-1, 1]` to `[0, 1]` before BoT-SORT score fusion ([#403](https://github.com/roboflow/trackers/pull/403)).
- **`CBIoUTracker`** — Cascaded-Buffered IoU (Yang et al., WACV 2023): two-stage matching with independent `buffer_ratio_first` / `buffer_ratio_second` and BoT-SORT's ByteTrack-style low-confidence second pass ([#417](https://github.com/roboflow/trackers/pull/417)).
- _Fixed:_ **BoT-SORT score fusion multiplied raw negative GIoU/DIoU/CIoU values by confidence and inverted track ranking** — similarity is now normalized first ([#403](https://github.com/roboflow/trackers/pull/403)).
- _Fixed:_ **non-finite box coordinates no longer reach `linear_sum_assignment`** — `BaseIoU.compute` raises `ValueError` for NaN/inf ([#403](https://github.com/roboflow/trackers/pull/403)).
- _Fixed:_ **OC-SORT observation-centric recovery uses standard `IoU` per the paper** — independent of the configured `iou=` ([#403](https://github.com/roboflow/trackers/pull/403)).
- _Fixed:_ **the IoU helper uses lazy `np.divide(..., where=...)`** instead of eager `np.where`, suppressing `RuntimeWarning` on zero-area boxes under strict NumPy error settings ([#403](https://github.com/roboflow/trackers/pull/403)).
- _Fixed:_ **ByteTrack produced no tracks when detections lacked confidence** — the default fill is `np.ones`, as in SORT / OC-SORT / BoT-SORT ([#415](https://github.com/roboflow/trackers/pull/415)).
- _Fixed:_ **tracker instances no longer share ID counters** — so resetting one instance cannot reset another's allocator or duplicate live IDs in multi-camera, class-specific or parallel workflows ([#419](https://github.com/roboflow/trackers/pull/419)).

### Motion & utilities

- **`CMC`, `CMCConfig` and `CMCMethod` moved to `trackers.utils.cmc`** and are re-exported from `trackers` (`from trackers import CMC`). `BoTSORTTracklet.apply_cmc` delegates to `CMC.apply_batch`, so per-track and batch paths share code; behavior is unchanged ([#414](https://github.com/roboflow/trackers/pull/414)).
- **`CMC.apply_batch` raises `TypeError` immediately on a tracklet list with mixed state-estimator types** — preventing silent state corruption ([#414](https://github.com/roboflow/trackers/pull/414)).
- _Deprecated:_ **removed in 3.0** ([#414](https://github.com/roboflow/trackers/pull/414)):
    - `trackers.core.botsort.cmc` re-exports with `DeprecationWarning`; use `trackers.utils.cmc`.
    - `BoTSORTTracker.apply_cmc_batch`; use `CMC.apply_batch(H, tracker.tracks)`.
    - `CMCTMethod`; use `CMCMethod`.
    - `CMC.apply_to_xyxy`, renamed `CMC.warp_xyxy_corners` and kept as a forwarding wrapper.

### Evaluation

- _Fixed:_ **the HOTA per-frame alpha loop is vectorized** — so large evaluations run significantly faster with unchanged numeric output ([#462](https://github.com/roboflow/trackers/pull/462)).
- _Fixed:_ **ground-truth preprocessing applies distractor class filtering consistent with TrackEval** — correcting reported metrics on MOT17 and similar datasets ([#466](https://github.com/roboflow/trackers/pull/466)).

### Tuning

- **`Tuner` gains `enqueue_defaults`** (default `True`, evaluates a baseline trial from each param's `__init__` default before Optuna samples), `fixed_params` (held constant across trials), `images_dir` (frame loading for CMC-enabled trackers) and `seed` (reproducible TPE sampling) ([#427](https://github.com/roboflow/trackers/pull/427)).

### CLI

- _Fixed:_ **`iou=` is excluded from argparse auto-discovery** — so the `BaseIoU` parameter no longer crashes the CLI; set the variant programmatically ([#403](https://github.com/roboflow/trackers/pull/403)).

### Packaging & docs

- **`py.typed` marker (PEP 561)** — so IDEs and type checkers treat the package as typed without `--ignore-missing-imports` ([`f93c0b0a`](https://github.com/roboflow/trackers/commit/f93c0b0a)).

## [2.4.0] — 2026-05-07

### Trackers

- _Breaking:_ **`SORTTracker.update()` no longer mutates its input `sv.Detections`** and returns a fresh indexed copy, like ByteTrack and OC-SORT. Read `tracker_id` from the returned object ([#360](https://github.com/roboflow/trackers/pull/360)).
- _Breaking:_ **per-frame spawn order is deterministic across SORT, ByteTrack and OC-SORT** — IDs for same-frame spawns no longer depend on CPython set order. A recorded run reproduces across machines but may differ from a 2.3.0 baseline ([#361](https://github.com/roboflow/trackers/pull/361)).
- _Breaking:_ **internal tracklets (notably `OCSORTTracklet`) no longer accept `update(None)` for unmatched tracks** — missed-association logic lives in `predict()` and `_get_alive_tracklets`. Affects subclassers of internal `*Tracklet` classes only, not the public `update()` API ([#383](https://github.com/roboflow/trackers/pull/383), [#376](https://github.com/roboflow/trackers/pull/376)).
- **`BoTSORTTracker`** — camera motion compensation (CMC) with `orb`, `sift`, `sparseOptFlow` and `ecc`, and ByteTrack-style score-fused association ([#386](https://github.com/roboflow/trackers/pull/386)).
- **`BaseTracker.update(detections, frame=None)`**. Required by BoT-SORT when CMC is on; ignored with a `UserWarning` by SORT, ByteTrack and OC-SORT. The `track` CLI passes the frame automatically ([#386](https://github.com/roboflow/trackers/pull/386)).
- **`tracked_objects` on `BaseTracker` and all trackers** exposes every alive track with its Kalman-predicted box, including occluded or detector-missed tracks. The `update()` return value is unchanged ([#373](https://github.com/roboflow/trackers/pull/373), [#105](https://github.com/roboflow/trackers/issues/105)).
- **`TrackletProtocol` in `trackers.core.base`** — the structural contract for tracklets stored in `BaseTracker.tracks`, and a `search_space` ClassVar on every tracker consumed by `Tuner` and validated for unknown keys and bad types ([#373](https://github.com/roboflow/trackers/pull/373), [#301](https://github.com/roboflow/trackers/pull/301)).
- **one shared Kalman implementation backed by `BaseStateEstimator`** replaces per-tracklet filters; `SORTTracklet`, `ByteTrackTracklet`, `OCSORTTracklet` and `BoTSORTTracklet` handle association and lifecycle only. ByteTrack tracklets count `number_of_successful_consecutive_updates` instead of `number_of_updates`, as in the reference ([#310](https://github.com/roboflow/trackers/pull/310)).
- _Fixed:_ **ByteTrack prunes unmatched tracks after the Kalman refactor** — `time_since_update` advances and `_get_alive_tracklets` expires them after `lost_track_buffer` empty frames ([#376](https://github.com/roboflow/trackers/pull/376)).

### Motion & utilities

- **swappable Kalman state estimators** in `trackers.utils.state_representations`: `BaseStateEstimator`, `XCYCSRStateEstimator`, `XCYCWHStateEstimator` and `XYXYStateEstimator`, selected with `state_estimator_class=` ([#310](https://github.com/roboflow/trackers/pull/310)).
- **`xyxy_to_xywh` and `xywh_to_xyxy`** in `trackers.utils.converters` for center-width-height format ([#310](https://github.com/roboflow/trackers/pull/310), [#386](https://github.com/roboflow/trackers/pull/386)).

### Evaluation

- **`evaluate_mot_sequence` and `evaluate_mot_sequences` load lazily through `__getattr__`** to avoid circular imports ([#230](https://github.com/roboflow/trackers/pull/230)).

### Tuning

- **`trackers.tune.Tuner`** — Optuna-based hyperparameter optimisation over each tracker's `search_space`, with HOTA / MOTA / IDF1 objectives on MOT-format ground truth and precomputed detections ([#301](https://github.com/roboflow/trackers/pull/301)).
- **`trackers tune` CLI subcommand** to select tracker, ground-truth directory, detections directory, objective and `--n-trials` ([#374](https://github.com/roboflow/trackers/pull/374)).

### I/O & datasets

- **`load_mot_file` (was `_load_mot_file`) is public** in `trackers.io.mot` for custom tuning and evaluation scripts ([#301](https://github.com/roboflow/trackers/pull/301), [#374](https://github.com/roboflow/trackers/pull/374)).

### Packaging & docs

- **modern Python 3.10+ type hints** across the public surface ([#302](https://github.com/roboflow/trackers/pull/302)).
- **BoT-SORT user guide, state-estimator guide and a DanceTrack section** on the comparison page ([#386](https://github.com/roboflow/trackers/pull/386), [#310](https://github.com/roboflow/trackers/pull/310)).
- **landing page, install guide, evaluate guide, ByteTrack page and comparison page rewritten** — with DanceTrack tuned defaults added; documentation index ByteTrack entry corrected ([#371](https://github.com/roboflow/trackers/pull/371)).

## [2.3.0] — 2026-03-16

### Trackers

- **`OCSORTTracker`** with swappable state estimators (`XCYCSRStateEstimator`, `XYXYStateEstimator`), direction-consistency batch calculations and full tracklet lifecycle; registered in the CLI and public API ([#207](https://github.com/roboflow/trackers/pull/207)).
- **SORT and ByteTrack ship tuned DanceTrack defaults** ([#299](https://github.com/roboflow/trackers/pull/299)).

### Motion & utilities

- **`xcycsr_to_xyxy` and `xyxy_to_xcycsr` are restructured for the single-box case** — cutting per-frame overhead in tight tracking loops ([#296](https://github.com/roboflow/trackers/pull/296)).

### Evaluation

- **regression tests against TrackEval** for SORT, ByteTrack and OC-SORT on oracle detections from SportsMOT and DanceTrack, checking HOTA, MOTA, IDF1 and IDSW in CI ([#298](https://github.com/roboflow/trackers/pull/298)).
- _Fixed:_ **distractor filtering corrected** in the comparison numbers ([#322](https://github.com/roboflow/trackers/pull/322)).

### CLI

- **`trackers download`** fetches MOT17 and SportsMOT to a persistent cache (`~/.cache/trackers`) with MD5 verification and Rich progress output, backed by type-safe `Dataset`, `DatasetSplit` and `DatasetAsset` enums ([#262](https://github.com/roboflow/trackers/pull/262)).

### Packaging & docs

- **tracker comparison page with Default / Tuned tabs** and grid-search configs for SportsMOT, SoccerNet, MOT17 and DanceTrack as copyable YAML ([#309](https://github.com/roboflow/trackers/pull/309)).
- **landing page, install guide and evaluate pages rewritten** — comparison page gains dataset videos, paper links and a DanceTrack section ([#322](https://github.com/roboflow/trackers/pull/322)).
- **repository adopts a `release`/`stable` branching model** ([#275](https://github.com/roboflow/trackers/pull/275)).
- _Fixed:_ **`pypa/gh-action-pypi-publish` pinned to the real v1.13.0 commit SHA** ([#294](https://github.com/roboflow/trackers/pull/294)).

## [2.2.0] — 2026-02-18

### Trackers

- **`BaseTracker.__init_subclass__`** registers every subclass and extracts parameter metadata from `__init__` docstrings (`TrackerInfo`, `ParameterInfo`), so the CLI discovers trackers without a hard-coded list ([#230](https://github.com/roboflow/trackers/pull/230)).

### Motion & utilities

- **`MotionAwareTraceAnnotator`** applies homography-based CMC to keep trace paths stable on moving-camera footage ([#263](https://github.com/roboflow/trackers/pull/263)).

### Evaluation

- **HOTA, CLEAR (MOTA / MOTP / IDSW / MT / PT / ML) and Identity (IDF1 / IDP / IDR)** in `trackers.eval`, with public `evaluate_mot_sequence` and `evaluate_mot_sequences` ([#210](https://github.com/roboflow/trackers/pull/210), [#212](https://github.com/roboflow/trackers/pull/212), [#223](https://github.com/roboflow/trackers/pull/223), [#224](https://github.com/roboflow/trackers/pull/224), [#226](https://github.com/roboflow/trackers/pull/226)).

### CLI

- **`trackers eval`** runs a tracker over a MOT-format ground-truth directory and prints HOTA / MOTA / IDF1, with tracker arguments given as JSON ([#215](https://github.com/roboflow/trackers/pull/215)).

### I/O & datasets

- **`load_mot_file` and `save_mot_file`** in `trackers.io.mot` read and write MOT-format `.txt` annotations ([#214](https://github.com/roboflow/trackers/pull/214)).

### Packaging & docs

- **SORT and ByteTrack HOTA / MOTA / IDF1 benchmarks** on the docs site, and runnable Colab notebooks linked from the index ([#193](https://github.com/roboflow/trackers/pull/193), [#199](https://github.com/roboflow/trackers/pull/199)).
- **Apache 2.0 license headers** on all source files via a pre-commit hook ([#282](https://github.com/roboflow/trackers/pull/282)).
- **the `bandit` hook is replaced by Ruff's built-in `S` rule set** ([#188](https://github.com/roboflow/trackers/pull/188)).
- **unused optional extras are removed** — shrinking the install footprint ([#192](https://github.com/roboflow/trackers/pull/192)).

## [2.1.0] — 2026-01-28

### Trackers

- _Breaking:_ **`DeepSortTracker` and all REID infrastructure are removed** from the package, docs, tests and CI. Pin `<2.1.0` to keep using DeepSort ([#161](https://github.com/roboflow/trackers/pull/161)).
- **`ByteTrackTracker`** — two-stage low-score / high-score association with a ByteTrack-specific Kalman box tracker, full API docs and unit tests, registered in the CLI and public API ([#174](https://github.com/roboflow/trackers/pull/174)).

### Packaging & docs

- _Breaking:_ **Python 3.9 is dropped** — the minimum is 3.10 and the public API uses built-in generics (`list[...]`, `dict[...]`) ([#200](https://github.com/roboflow/trackers/pull/200)).
- _Fixed:_ **documentation build pins `mkdocstrings-python<2.0.0`** to fix docs generation ([`0dd757ec`](https://github.com/roboflow/trackers/commit/0dd757ec)).

<!-- Reference links -->

[2.1.0]: https://github.com/roboflow/trackers/releases/tag/2.1.0
[2.2.0]: https://github.com/roboflow/trackers/compare/2.1.0...2.2.0
[2.3.0]: https://github.com/roboflow/trackers/compare/2.2.0...2.3.0
[2.4.0]: https://github.com/roboflow/trackers/compare/2.3.0...2.4.0
[2.5.0]: https://github.com/roboflow/trackers/compare/2.4.0...2.5.0
[2.6.0]: https://github.com/roboflow/trackers/compare/2.5.0...2.6.0
[2.6.1]: https://github.com/roboflow/trackers/compare/2.6.0...2.6.1
[2.7.0]: https://github.com/roboflow/trackers/compare/2.6.1...2.7.0
[2.7.1]: https://github.com/roboflow/trackers/compare/2.7.0...2.7.1
[2.7.2]: https://github.com/roboflow/trackers/compare/2.7.1...2.7.2
[2.7.3]: https://github.com/roboflow/trackers/compare/2.7.2...2.7.3
