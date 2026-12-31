# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""Path validation and resolution utilities."""

from __future__ import annotations

import os
import tempfile
import unicodedata
from pathlib import Path

from trackers.io._image import IMAGE_EXTENSIONS
from trackers.io.frames import resolve_mot_frame_path


def _is_same_file(first: Path, second: Path) -> bool:
    """Return whether two paths lead to the same file, also through symbolic or hard links.

    Neither path has to exist, so two outputs can be compared before they are written.

    Raises:
        OSError: If the paths differ only in case or Unicode form and their folder cannot be written to.
    """
    first_target, second_target = os.path.realpath(first), os.path.realpath(second)
    # Paths that differ in case are left to the file system, because a folder on Windows can be case-sensitive too.
    if first_target == second_target:
        return True
    try:
        return os.path.samefile(first, second)
    except OSError:
        return _is_same_missing_file(Path(first_target), Path(second_target))


def _is_same_missing_file(first: Path, second: Path) -> bool:
    """Return whether two resolved paths would lead to the same file once the missing one, or both, are created."""
    first_folder, first_name = _split_at_existing_folder(first)
    second_folder, second_name = _split_at_existing_folder(second)
    if not os.path.samefile(first_folder, second_folder):
        return False
    if first_name == second_name:
        return True
    return _fold_name(first_name) == _fold_name(second_name) and _names_one_file(first_folder, first_name, second_name)


def _split_at_existing_folder(path: Path) -> tuple[Path, str]:
    """Split a path into its longest existing part and the missing rest, which is `.` when nothing is missing."""
    existing = next((part for part in (path, *path.parents) if os.path.exists(part)), path)
    return existing, str(path.relative_to(existing))


def _fold_name(name: str) -> str:
    """Return a name without its case and Unicode form, which some file systems ignore."""
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())


def _names_one_file(folder: Path, first: str, second: str) -> bool:
    """Ask the file system of a folder whether two relative names are one file, as `a.mp4` and `A.mp4` on most Macs.

    Only a created entry gives a reliable answer, so the first name is created in a temporary folder, which is removed.
    """
    with tempfile.TemporaryDirectory(prefix=".trackers-", dir=folder) as probe:
        os.makedirs(os.path.join(probe, first))
        return os.path.exists(os.path.join(probe, second))


def _is_inside(path: Path, folder: Path) -> bool:
    """Return whether a path lies below another one, which then has to be a folder.

    Neither has to exist.
    """
    return any(_is_same_file(parent, folder) for parent in Path(os.path.realpath(path)).parents)


def _images_in_folder(folder: Path, by_mot_name: bool) -> list[Path]:
    """Return the images of a folder.

    With `by_mot_name`, for a caller that reads frames by their numbered MOT names, a folder that can be entered but not
    listed gives those frames. Otherwise the listing error is raised, because other names could be read.
    """
    try:
        return [image for image in folder.iterdir() if image.suffix.lower() in IMAGE_EXTENSIONS]
    except PermissionError:
        if not by_mot_name:
            raise
        frames: list[Path] = []
        while (frame := resolve_mot_frame_path(folder, len(frames) + 1)) is not None:
            frames.append(frame)
        return frames


def _is_image_in_folder(path: Path, folder: Path, by_mot_name: bool = False, skips_webp: bool = False) -> bool:
    """Return whether a path is an image of a folder that is read as frames, also through symbolic or hard links.

    A path that does not exist yet counts by its name, or when an image link of the folder already points to it, because
    the folder may be listed after the file is created. With `skips_webp`, for a folder that is read as a whole, `.webp`
    files beside other images are no frames.
    """
    target = Path(os.path.realpath(path))
    named_as_frame = target.suffix.lower() in IMAGE_EXTENSIONS and _is_same_file(target.parent, folder)
    if named_as_frame and not (skips_webp and target.suffix.lower() == ".webp"):
        return True
    images = _images_in_folder(folder, by_mot_name)
    if skips_webp and any(image.is_file() and image.suffix.lower() != ".webp" for image in images):
        images = [image for image in images if image.suffix.lower() != ".webp"]
    elif named_as_frame:
        return True
    # `target`, because a `..` after a folder that does not exist yet hides an existing file from `path.exists()`.
    if target.exists():
        return any(image.is_file() and os.path.samefile(target, image) for image in images)
    dangling_links = (image for image in images if image.is_symlink() and not image.exists())
    return any(_is_same_file(path, link) for link in dangling_links)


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
        IsADirectoryError: If path is an existing folder, which cannot be overwritten.
        FileExistsError: If path exists and overwrite is False.
    """
    if path.is_dir():
        raise IsADirectoryError(f"Output path '{path}' is a folder. Use a file path.")
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and not overwrite:
        raise FileExistsError(f"Output file '{path}' already exists. Use --output.overwrite to replace.")
