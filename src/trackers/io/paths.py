# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Path validation and resolution utilities."""

from __future__ import annotations

import os
from pathlib import Path

from trackers.io._image import IMAGE_EXTENSIONS


def _is_same_file(first: Path, second: Path) -> bool:
    """Return whether two paths lead to the same file, also through symbolic or hard links.

    Neither path has to exist, so two outputs can be compared before they are written.
    """
    if os.path.normcase(os.path.realpath(first)) == os.path.normcase(os.path.realpath(second)):
        return True
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _is_image_in_folder(path: Path, folder: Path) -> bool:
    """Return whether a path is an image of a folder that is read as frames, also through symbolic or hard links.

    A path that does not exist yet counts by its name, because the folder may be listed after the file is created.
    """
    target = Path(os.path.realpath(path))
    if target.suffix.lower() in IMAGE_EXTENSIONS and _is_same_file(target.parent, folder):
        return True
    if not path.exists():
        return False
    images = (image for image in folder.iterdir() if image.suffix.lower() in IMAGE_EXTENSIONS and image.is_file())
    return any(os.path.samefile(path, image) for image in images)


def _resolve_video_output_path(path: Path) -> Path:
    """Resolve video output path, handling directories.

    If path is an existing directory, generates 'output.mp4' inside it. If path has no extension, adds '.mp4'.
    """
    if path.is_dir():
        return path / "output.mp4"
    if not path.suffix:
        return path.with_suffix(".mp4")
    return path


def _validate_output_path(path: Path, *, overwrite: bool = False) -> None:
    """Validate output path and create parent directories if needed.

    Args:
        path: Output file path to validate.
        overwrite: If True, allow overwriting existing files.

    Raises:
        FileExistsError: If path exists and overwrite is False.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(f"Output file '{path}' already exists. Use --output.overwrite to replace.")
