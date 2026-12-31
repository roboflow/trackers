# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from trackers.io._image import IMAGE_EXTENSIONS, _frame_images, _read_image
from trackers.io.paths import _resolve_video_output_path

logger = logging.getLogger("trackers.io.video")

_DEFAULT_OUTPUT_FPS = 30.0
# Start of a URL other than `file:`. A scheme has at least two characters here, so a Windows drive letter never matches.
# At the start of a source one slash is enough, because `Path` merges the two of a URL. Further in, two are needed, so
# that a folder whose name ends in a colon is not read as a URL.
_URL_AT_START = re.compile(r"(?!file:)([a-z0-9+.-]{2,}):([/\\]+)", re.IGNORECASE)
_URL_INSIDE = re.compile(r"(?<![a-z0-9+.-])(?!file:)([a-z0-9+.-]{2,}):([/\\]{2,})", re.IGNORECASE)
# A user name after a single slash, as in a message that quotes a URL that went through `Path`.
_URL_USER = re.compile(r"(?<![a-z0-9+.-])(?!file:)[a-z0-9+.-]{2,}:[/\\]+[^\s/\\]*@", re.IGNORECASE)
_URL_HOST = re.compile(r"(\[[\w:.%]+\]|[\w.-]+)(:\d+)?")


def frames_from_source(
    source: str | Path | int,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield numbered BGR frames from video files, webcams, network streams, or image directories.

    Args:
        source: Video file path, RTSP/HTTP stream URL, webcam index, or path to a
            directory containing images (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`,
            `.tif`, `.tiff`). `.webp` files are read only when the directory has no image of
            another type. Directory entries are ordered naturally, so unpadded numeric names
            such as `2.jpg` and `10.jpg` are read in numeric order.

    Returns:
        Iterator of `(frame_id, frame)` tuples where `frame_id` is 1-based and `frame`
        is a `np.ndarray` in BGR format.

    Raises:
        ValueError: Source cannot be opened or directory contains no supported images.
        OSError: Image file exists but cannot be decoded / read.
        RuntimeError: Capture read failure after successful open.
    """
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        yield from _iter_image_folder_frames(Path(source))
    else:
        yield from _iter_capture_frames(_open_capture(source), source)


def _display_source(src: str | int | Path) -> str:
    """Return the form of a source used in messages.

    Args:
        src: Source accepted by `frames_from_source`.

    Returns:
        Scheme and host for a source that contains a URL, such as `'rtsp://camera.local:554/...'`, or only the scheme
        when the host is unclear. The `repr` of `src` for every other source.
    """
    # `str.__str__` gives the value of a `str` subclass, such as a `str` enum, which its own `__str__` can hide.
    text = str.__str__(src) if isinstance(src, str) else str(src)
    url = _URL_AT_START.match(text) or _URL_INSIDE.search(text)
    if url is None:
        return repr(src)
    authority, *rest = re.split(r"[/\\?#]", text[url.end() :], maxsplit=1)
    host = authority.rpartition("@")[2]
    # An "@" after the first separator leaves open which part is the host.
    # Three or more slashes leave the host empty, so what follows them is a path.
    is_clear = len(url[2]) <= 2 and _URL_HOST.fullmatch(host) is not None and "@" not in "".join(rest)
    return repr(f"{url[1]}://{host}/..." if is_clear else f"{url[1]}://...")


def _safe_cause(error: Exception) -> Exception:
    """Return `error`, or a stand-in without its text when that text holds a URL."""
    if _URL_INSIDE.search(str(error)) is None and _URL_USER.search(str(error)) is None:
        return error
    return RuntimeError(f"{type(error).__name__}: text left out because it holds a URL")


def _open_capture(src: str | int | Path) -> cv2.VideoCapture:
    """Open a video file, webcam, or network stream.

    Raises:
        ValueError: Source cannot be opened.
    """
    # Convert numeric strings to int for webcam indices
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    cap = cv2.VideoCapture(str(src) if isinstance(src, Path) else src)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video/capture source: {_display_source(src)}")
    return cap


def _iter_capture_frames(
    cap: cv2.VideoCapture,
    src: str | int | Path,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield numbered frames from an open capture until a read fails, then release it."""
    frame_id = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            yield frame_id, frame
    except Exception as e:
        raise RuntimeError(f"Failed while reading from capture source {_display_source(src)}") from _safe_cause(e)
    finally:
        cap.release()


def _natural_sort_key(path: Path) -> tuple[str | int, ...]:
    """Build a sort key that orders embedded digit runs by value rather than as text.

    Plain lexicographic sorting puts `10.jpg` before `2.jpg`, which silently feeds an image sequence to a tracker in
    the wrong temporal order. Splitting the name into alternating text and digit runs and comparing digit runs as
    integers restores numeric order for unpadded names, while leaving zero-padded and non-numeric names unaffected.

    Args:
        path: Image file path; only the file name participates in the key.

    Returns:
        Tuple of alternating text and integer parts. `re.split` with a capturing group always yields text at even
        positions and digits at odd ones, so keys compare position-wise without mixing types.
    """
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name))


def _iter_image_folder_frames(
    folder: Path,
    *,
    extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
) -> Iterator[tuple[int, np.ndarray]]:
    images = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions]
    images = sorted(_frame_images(images), key=_natural_sort_key)

    if not images:
        raise ValueError(f"No supported image files found in directory: {folder}")

    for frame_id, path in enumerate(images, start=1):
        frame = _read_image(path, cv2.IMREAD_COLOR)
        if frame is None:
            raise OSError(f"Failed to read image: {path}")
        yield frame_id, frame


class _VideoOutput:
    """Context manager for lazy video file writing."""

    def __init__(self, path: Path | None, *, fps: float = _DEFAULT_OUTPUT_FPS) -> None:
        self.path = path
        self.fps = fps
        self._writer: cv2.VideoWriter | None = None
        self._frame_size: tuple[int, int] | None = None
        self._size_mismatch_logged = False

    def write(self, frame: np.ndarray) -> bool:
        """Write a frame to the video file; initializes writer on first call.

        The writer is bound to the first frame's resolution, and a video file
        cannot hold frames of mixed sizes. A later frame of a different size
        (e.g. a mid-stream resolution change from an RTSP renegotiation) is
        resized to the writer's resolution so it is kept in the output stream
        rather than being silently dropped by the codec. This guarantee only
        covers height/width mismatches: the writer is opened with `isColor=True`
        and channel count is not reconciled, so a mid-stream frame with a
        different number of channels (e.g. single-channel grayscale) can still
        be silently dropped by the codec.

        Returns:
            True if write succeeded or path is None, False on failure.
        """
        if self.path is None:
            return True
        if self._writer is None:
            self._writer = self._create_writer(frame)
            if self._writer is None:
                return False
        frame = self._match_writer_size(frame)
        self._writer.write(frame)
        return True

    def _create_writer(self, frame: np.ndarray) -> cv2.VideoWriter | None:
        if self.path is None:
            return None

        resolved = _resolve_video_output_path(self.path)
        resolved.parent.mkdir(parents=True, exist_ok=True)

        height, width = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
        writer = cv2.VideoWriter(str(resolved), fourcc, self.fps, (width, height))

        if not writer.isOpened():
            raise OSError(f"Failed to open video writer for '{resolved}'")

        self._frame_size = (width, height)
        return writer

    def _match_writer_size(self, frame: np.ndarray) -> np.ndarray:
        """Resize a frame to the writer's resolution, warning once on mismatch.

        `cv2.VideoWriter.write` silently discards frames whose size differs from the one the writer was opened with, so
        a resolution change mid-stream would drop frames from the output without any error. Resizing keeps the stream
        contiguous; the mismatch is logged once to avoid per-frame spam. The resize stretches the frame to the writer's
        exact dimensions without preserving the source aspect ratio (aspect ratio may be distorted). `cv2.INTER_AREA` is
        used only when downscaling (both writer dimensions are smaller than the source frame's), since it degrades
        toward nearest-neighbor quality when upscaling; `cv2.INTER_LINEAR` is used for upscaling or mixed-direction
        resizes.
        """
        height, width = frame.shape[:2]
        if self._frame_size is None or self._frame_size == (width, height):
            return frame
        if not self._size_mismatch_logged:
            logger.warning(
                "Video frame size %s differs from the writer size %s; resizing "
                "to keep the output stream contiguous (aspect ratio may be "
                "distorted).",
                (width, height),
                self._frame_size,
            )
            self._size_mismatch_logged = True
        target_width, target_height = self._frame_size
        is_downscale = target_width < width and target_height < height
        interpolation = cv2.INTER_AREA if is_downscale else cv2.INTER_LINEAR
        return cv2.resize(frame, self._frame_size, interpolation=interpolation)

    def __enter__(self) -> _VideoOutput:
        return self

    def __exit__(self, *_: object) -> None:
        if self._writer is not None:
            self._writer.release()


class _DisplayWindow:
    """Context manager for OpenCV display window with resizable output."""

    def __init__(self, window_name: str = "Tracking") -> None:
        self.window_name = window_name
        self._quit_requested = False
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

    def show(self, frame: np.ndarray) -> bool:
        """Display a frame and check for quit key (q or ESC).

        Returns:
            True if quit was requested, False otherwise.
        """
        cv2.imshow(self.window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            self._quit_requested = True
        return self._quit_requested

    @property
    def quit_requested(self) -> bool:
        """Return True if user pressed quit key."""
        return self._quit_requested

    def __enter__(self) -> _DisplayWindow:
        return self

    def __exit__(self, *_: object) -> None:
        cv2.destroyWindow(self.window_name)
