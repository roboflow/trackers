#!/usr/bin/env python
# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import itertools
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
from rich.console import Console
from rich.live import Live
from rich.text import Text

from trackers.io._image import IMAGE_EXTENSIONS, _frame_images
from trackers.io.video import _open_capture

_SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
# Any URL OpenCV may open over a network, such as `rtsp://`, `rtmp://`, `udp://` or `https://`. A scheme has at
# least two characters here, so a Windows drive letter never matches.
_NETWORK_URL = re.compile(r"(?!file:)[a-z][a-z0-9+.-]+://", re.IGNORECASE)
# Sources whose reported frame rate is not read; the tracker keeps its default for them.
_UNPROBED_PREFIXES = ("rtsp://", "http://", "https://")
_ICON_OK = "✓"
_ICON_FAIL = "✗"


@dataclass
class _SourceInfo:
    """Metadata about a frame source used to drive progress display.

    Attributes:
        source_type: Kind of source (`video`, `image_dir`, `webcam`,
            `stream`).
        total_frames: Total frame count when known, `None` for unbounded
            sources such as webcams and network streams.
        fps: Source frame-rate when known, `None` otherwise.
        error: Why a file or directory cannot be read, `None` when it can.
            A live source that cannot be opened is reported when frames are read, so theirs is always `None`.
    """

    source_type: Literal["video", "image_dir", "webcam", "stream"]
    total_frames: int | None = None
    fps: float | None = None
    error: str | None = None

    @property
    def is_live(self) -> bool:
        """Whether frames come from a webcam or over the network rather than from a file or directory."""
        return self.source_type in ("webcam", "stream")


class _FrameReadError(Exception):
    """The source failed while its frames were read, unlike an error of the model or tracker that got them."""


def _probe_fps(url: str) -> float | None:
    """Return the frame rate a network source reports, or `None` when it cannot be opened or reports none."""
    try:
        cap = _open_capture(url)
    except ValueError:
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        return fps if fps and math.isfinite(fps) and fps > 0 else None
    finally:
        cap.release()


def _classify_source(source: str | Path | int) -> _SourceInfo:
    """Classify a frame source and extract metadata.

    The function inspects *source* without consuming any frames so it can be
    called before the main processing loop.

    Args:
        source: The same value accepted by `frames_from_source`.

    Returns:
        A `_SourceInfo` describing the source.
    """
    if isinstance(source, int):
        return _SourceInfo(source_type="webcam")

    source_str = str(source)

    if _NETWORK_URL.match(source_str):
        fps = None if source_str.lower().startswith(_UNPROBED_PREFIXES) else _probe_fps(source_str)
        return _SourceInfo(source_type="stream", fps=fps)

    path = Path(source_str)
    try:
        if path.is_dir():
            images = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            count = len(_frame_images(images))
            return _SourceInfo(
                source_type="image_dir",
                total_frames=count if count > 0 else None,
                error=None if count > 0 else f"No supported image files found in directory: {path}",
            )
    except OSError as e:  # for example, no permission to list the directory
        return _SourceInfo(source_type="image_dir", error=f"Cannot read source {path}: {e.strerror or e}")

    # Checked after directories, because `frames_from_source` reads an existing directory named `0` as images.
    if isinstance(source, str) and source.isdigit():
        return _SourceInfo(source_type="webcam")

    try:
        cap = _open_capture(source_str)
    except ValueError as e:
        return _SourceInfo(source_type="video", error=str(e))

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        return _SourceInfo(
            source_type="video",
            total_frames=total if total > 0 else None,
            fps=fps if fps and fps > 0 else None,
        )
    finally:
        cap.release()


def _format_time(seconds: float) -> str:
    """Format `seconds` as `H:MM:SS` or `M:SS`."""
    if seconds < 0:
        return "--"
    minutes, seconds_remainder = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds_remainder:02d}"
    return f"{minutes}:{seconds_remainder:02d}"


class _TrackingProgress:
    """Context-manager that renders a single live progress line.

    Args:
        source_info: Source metadata returned by `_classify_source`.
        console: Optional `Console` instance (useful for testing with a
            `StringIO` file).
    """

    def __init__(
        self,
        source_info: _SourceInfo,
        console: Console | None = None,
    ) -> None:
        self._source_info = source_info
        self._console = console or Console()
        self._frames_processed = 0
        self._start_time: float = 0.0
        self._spinner = itertools.cycle(_SPINNER_FRAMES)
        self._live: Live | None = None
        self._interrupted = False
        self._source_lost = False

    def update(self) -> None:
        """Record one processed frame and refresh the display."""
        self._frames_processed += 1
        icon = next(self._spinner)
        if self._live is not None:
            self._live.update(self._build_line(icon))

    def complete(self, *, interrupted: bool = False, source_lost: bool = False) -> None:
        """Signal that the processing loop has ended.

        Must be called before leaving the `with` block so that `__exit__`
        can render the correct final state.

        Args:
            interrupted: `True` when the loop was terminated early (e.g.
                display-quit).
            source_lost: `True` when a live source stopped delivering frames.
        """
        self._interrupted = interrupted
        self._source_lost = source_lost

    def __enter__(self) -> _TrackingProgress:
        self._start_time = time.monotonic()
        self._live = Live(
            self._build_line("⠋"),
            console=self._console,
            refresh_per_second=12,
            transient=True,
        )
        self._live.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        if self._live is not None:
            self._live.__exit__(None, None, None)

        icon, suffix = self._resolve_final_state(exc_type)
        final = self._build_line(icon, show_eta=False, suffix=suffix)
        self._console.print(final)

    @property
    def _is_bounded(self) -> bool:
        """Whether the source has a known total frame count."""
        return self._source_info.total_frames is not None

    def _resolve_final_state(self, exc_type: type[BaseException] | None) -> tuple[str, str]:
        """Return `(icon, suffix)` for the final printed line."""
        if self._source_lost or (exc_type is not None and issubclass(exc_type, _FrameReadError)):
            return (_ICON_FAIL, "(source lost)")

        if exc_type is not None and not issubclass(exc_type, KeyboardInterrupt):
            return (_ICON_FAIL, "(failed)")

        was_stopped_early = exc_type is not None or self._interrupted

        if was_stopped_early and self._is_bounded:
            return (_ICON_FAIL, "(interrupted)")

        return (_ICON_OK, "")

    def _build_line(
        self,
        icon: str,
        *,
        show_eta: bool = True,
        suffix: str = "",
    ) -> Text:
        """Compose the single-line progress string."""
        elapsed = time.monotonic() - self._start_time
        fps = self._frames_processed / elapsed if elapsed > 0 else 0.0
        total = self._source_info.total_frames

        if total is not None:
            total_str = str(total)
            frames_part = f"{self._frames_processed:>{len(total_str)}} / {total_str}"
        else:
            frames_part = f"{self._frames_processed} / --"

        if total is not None and total > 0:
            percentage = self._frames_processed / total * 100
            percentage_part = f"{percentage:>3.0f}%"
        else:
            percentage_part = "  --"

        fps_part = f"{fps:>.1f} fps"
        elapsed_part = f"{_format_time(elapsed)} elapsed"

        parts = [
            f"{icon} Tracking",
            f"{frames_part} frames",
            percentage_part,
            fps_part,
            elapsed_part,
        ]

        if show_eta:
            if total is not None and fps > 0:
                remaining = (total - self._frames_processed) / fps
                parts.append(f"eta {_format_time(remaining)}")
            else:
                parts.append("eta --")

        if suffix:
            parts.append(suffix)

        return Text("   ".join(parts))
