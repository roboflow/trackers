# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import stat
import tempfile
import warnings
import zipfile
from contextlib import closing, suppress
from pathlib import Path, PurePosixPath, PureWindowsPath

import requests
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TransferSpeedColumn,
)

_CHUNK_SIZE_BYTES = 8192
_DEFAULT_TIMEOUT_SECONDS = 30


def _compute_md5(file_path: Path) -> str:
    """Compute MD5 hex digest of a file."""
    hash_md5 = hashlib.md5(usedforsecurity=False)
    with open(file_path, "rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(_CHUNK_SIZE_BYTES), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def _download_file(
    url: str,
    destination: Path,
    *,
    md5: str | None = None,
    timeout: int = _DEFAULT_TIMEOUT_SECONDS,
) -> bool:
    """Download a file with a progress bar and optional MD5 verification.

    If `destination` already exists and `md5` is provided, the existing
    file's checksum is verified. The download is skipped when the
    checksum matches.

    Each download owns a temporary directory on the destination filesystem.
    The destination is replaced only after the complete payload passes the
    optional checksum; failed or cancelled downloads leave it untouched.

    Returns:
        `True` if the file was downloaded, `False` if a cached version
        was used.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and md5 is not None:
        if _compute_md5(destination) == md5:
            return False

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".trackers-") as temp_directory:
        # The umask can remove owner access needed to create the staged payload.
        os.chmod(temp_directory, stat.S_IRWXU)
        temp_path = Path(temp_directory) / destination.name
        with closing(requests.get(url, stream=True, timeout=timeout)) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            progress = Progress(
                TextColumn("[bold]{task.description}"),
                BarColumn(),
                DownloadColumn(),
                TransferSpeedColumn(),
            )
            with open(temp_path, "wb") as file_handle, progress:
                task = progress.add_task(destination.name, total=total or None)
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE_BYTES):
                    if chunk:
                        file_handle.write(chunk)
                        progress.update(task, advance=len(chunk))

        if md5 is not None:
            actual = _compute_md5(temp_path)
            if actual != md5:
                raise RuntimeError(f"MD5 checksum mismatch for {destination.name}: expected {md5}, got {actual}")

        temp_path.replace(destination)

    return True


def _safe_zip_member_parts(member_name: str, *, windows: bool = False) -> tuple[str, ...]:
    """Return sanitized ZIP path parts for a member.

    ZIP member names are treated as forward-slash paths. Backslashes and Windows drive-rooted forms are rejected so the
    extraction contract is consistent across platforms.

    Args:
        member_name: Member name stored in the archive.
        windows: Whether the parts will be joined to a Windows path. A later part such as `C:` would then replace the
            output directory, and `name:stream` would write to a hidden stream, so any colon is rejected. Elsewhere a
            colon is an ordinary character in a file name.

    Raises:
        ValueError: If the name is empty, can lead out of the output directory, or has a colon while `windows` is set.
            Other names that Windows does not allow, such as `file?.txt`, are not checked.
    """
    if not member_name:
        raise ValueError("ZIP archive contains an empty member name")

    if "\\" in member_name:
        raise ValueError(f"ZIP member path escapes output directory: {member_name}")

    posix_path = PurePosixPath(member_name)
    windows_path = PureWindowsPath(member_name)
    if posix_path.is_absolute() or windows_path.drive or windows_path.root:
        raise ValueError(f"ZIP member path escapes output directory: {member_name}")

    parts = posix_path.parts
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"ZIP member path escapes output directory: {member_name}")
    if windows and ":" in member_name:
        raise ValueError(f"ZIP member path is not valid on Windows: {member_name}")

    return parts


def _open_child_directory(parent_fd: int, directory_name: str) -> int:
    """Open a child directory below `parent_fd`, creating it if needed."""
    with suppress(FileExistsError):
        os.mkdir(directory_name, mode=0o777, dir_fd=parent_fd)

    directory_fd = os.open(
        directory_name,
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        dir_fd=parent_fd,
    )
    try:
        if not stat.S_ISDIR(os.fstat(directory_fd).st_mode):
            raise NotADirectoryError(directory_name)
    except Exception:
        os.close(directory_fd)
        raise
    return directory_fd


def _open_directory_path(root_fd: int, directory_parts: tuple[str, ...]) -> int:
    """Open a directory path below `root_fd`, creating missing levels."""
    directory_fd = os.dup(root_fd)
    try:
        for directory_name in directory_parts:
            next_fd = _open_child_directory(directory_fd, directory_name)
            os.close(directory_fd)
            directory_fd = next_fd
        return directory_fd
    except Exception:
        os.close(directory_fd)
        raise


def _overwrite_in_place(zip_file: zipfile.ZipFile, zip_info: zipfile.ZipInfo, target_fd: int) -> None:
    """Write a member into an open existing file, which is deprecated.

    Args:
        zip_file: Open archive.
        zip_info: File member to write.
        target_fd: Descriptor of the existing file, open for writing. It is closed.

    Raises:
        PermissionError: If the file is not a regular file or has more than one link.
    """
    with os.fdopen(target_fd, "wb") as existing:
        status = os.fstat(existing.fileno())
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            raise PermissionError(f"Cannot replace {zip_info.filename!r}: its folder does not allow it.")
        warnings.warn(
            f"Overwriting {zip_info.filename!r} in place, because its folder does not allow replacing it, is "
            "deprecated since 2.7.3 and raises PermissionError from 2.10.0. Use a folder where you can create and "
            "replace files.",
            FutureWarning,
            stacklevel=2,
        )
        with zip_file.open(zip_info, "r") as source:
            os.ftruncate(existing.fileno(), 0)
            shutil.copyfileobj(source, existing, length=_CHUNK_SIZE_BYTES)


def _open_for_overwrite(target: Path, flags: int, dir_fd: int | None) -> int:
    """Open an existing file for writing in place.

    `O_CREAT` is set as in `open(path, "wb")`: Linux then refuses a file of another user in a shared sticky folder where
    `fs.protected_regular` is on.
    """
    return os.open(target, flags | os.O_CREAT, 0o666, dir_fd=dir_fd)


def _write_zip_member(
    zip_file: zipfile.ZipFile, zip_info: zipfile.ZipInfo, target: Path, dir_fd: int | None = None
) -> None:
    """Write a member to a temporary file beside `target`, then move it into place.

    An interrupted or failed copy leaves an existing `target` as it was. A target that cannot be opened for writing is
    refused, including a symlink where the platform has `O_NOFOLLOW`.

    An existing file is replaced by a new one, not written in place. Only its mode bits are kept, without setuid and
    setgid, which a write in place clears too. Owner, group, ACL and extended attributes are those that a file newly
    created there gets.

    A folder without write permission takes no temporary file, and one with the sticky bit does not let it replace a
    file of another user. Where the platform has `O_NOFOLLOW`, an existing regular file with one link is then written
    in place, with a `FutureWarning`: this is deprecated, and an interrupted copy leaves it incomplete. Any other
    target is left as it was.

    Args:
        zip_file: Open archive.
        zip_info: File member to write.
        target: Destination, relative to `dir_fd` when that is given.
        dir_fd: Open directory that anchors `target`.
    """
    # Without O_BINARY, Windows would translate line endings in the extracted bytes.
    flags = os.O_WRONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    existing_mode: int | None = None
    with suppress(FileNotFoundError):
        existing_fd = os.open(target, flags, dir_fd=dir_fd)
        existing_mode = stat.S_IMODE(os.fstat(existing_fd).st_mode)
        os.close(existing_fd)
    # Without O_NOFOLLOW, writing through a link could change a file outside the output folder.
    can_overwrite = existing_mode is not None and hasattr(os, "O_NOFOLLOW")

    # The name does not contain the member's own, which may already be as long as the filesystem allows.
    temp_path = target.with_name(f".trackers-{secrets.token_hex(8)}")
    temp_mode = 0o666 if existing_mode is None else 0o600
    try:
        temp_fd = os.open(temp_path, flags | os.O_CREAT | os.O_EXCL, temp_mode, dir_fd=dir_fd)
    except PermissionError:
        if not can_overwrite:
            raise
        _overwrite_in_place(zip_file, zip_info, _open_for_overwrite(target, flags, dir_fd))
        return
    try:
        with os.fdopen(temp_fd, "wb") as staged, zip_file.open(zip_info, "r") as source:
            shutil.copyfileobj(source, staged, length=_CHUNK_SIZE_BYTES)
            # Finish writing buffered bytes before the restored mode can let other users read the staging file.
            # Windows has only the read-only flag, and a read-only target was refused above.
            if existing_mode is not None and os.name != "nt":
                staged.flush()
                os.chmod(temp_fd, existing_mode & ~(stat.S_ISUID | stat.S_ISGID))
        try:
            os.replace(temp_path, target, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except PermissionError:
            if not can_overwrite:
                raise
            with suppress(OSError):
                os.unlink(temp_path, dir_fd=dir_fd)
            _overwrite_in_place(zip_file, zip_info, _open_for_overwrite(target, flags, dir_fd))
    except BaseException:
        with suppress(OSError):
            os.unlink(temp_path, dir_fd=dir_fd)
        raise


def _extract_zip_member(zip_file: zipfile.ZipFile, zip_info: zipfile.ZipInfo, root_fd: int) -> None:
    """Extract a single ZIP member relative to `root_fd`."""
    member_parts = _safe_zip_member_parts(zip_info.filename)

    if zip_info.is_dir():
        directory_fd = _open_directory_path(root_fd, member_parts)
        os.close(directory_fd)
        return

    parent_fd = _open_directory_path(root_fd, member_parts[:-1])
    try:
        _write_zip_member(zip_file, zip_info, Path(member_parts[-1]), dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _extract_zip_member_by_path(
    zip_file: zipfile.ZipFile,
    zip_info: zipfile.ZipInfo,
    output_dir: Path,
) -> None:
    """Extract a single ZIP member using validated paths.

    Windows does not expose the dir-fd primitives used by the Unix path, so the fallback keeps the same member
    validation and writes to resolved absolute paths.

    Raises:
        ValueError: If the member name is not safe, or an existing junction or symlink leads out of `output_dir`.
    """
    member_parts = _safe_zip_member_parts(zip_info.filename, windows=True)
    directory_parts = member_parts if zip_info.is_dir() else member_parts[:-1]

    # Resolve before creating anything, because `mkdir` would follow an existing junction too.
    output_dir = output_dir.resolve()
    directory = output_dir.joinpath(*directory_parts).resolve()
    if not directory.is_relative_to(output_dir):
        raise ValueError(f"ZIP member path escapes output directory: {zip_info.filename}")

    directory.mkdir(parents=True, exist_ok=True)
    if not zip_info.is_dir():
        _write_zip_member(zip_file, zip_info, directory / member_parts[-1])


def _extract_zip(zip_path: Path, output_dir: Path) -> None:
    """Extract a ZIP archive into `output_dir`.

    On Unix, extraction is anchored to the directory opened before members are
    written, so a path swap after validation cannot redirect writes outside
    `output_dir`. On Windows, the fallback keeps the member validation but uses
    resolved absolute paths because dir-fd containment is unavailable. It checks
    each path just before writing, so a swap at that moment is not detected.

    The guarantee is per file, not for the whole archive. Each file is replaced
    only after its new content is complete, so after an interruption the files
    already reached are new and the others are as they were. Extracting again
    completes the directory. If the folder does not allow replacing an existing file,
    that file is written in place instead, which is deprecated and has no such
    guarantee.

    A replaced file keeps its mode bits except setuid and setgid, but not its owner,
    group, ACL or extended attributes. It gets the ones of a new file, as described
    in `_write_zip_member`.

    Raises:
        ValueError: If any member has an empty name, would extract outside
            `output_dir`, or has a colon in its name when running on Windows.
    """
    on_windows = os.name == "nt"
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zip_file:
        member_infos = zip_file.infolist()
        for zip_info in member_infos:
            _safe_zip_member_parts(zip_info.filename, windows=on_windows)

        if on_windows:
            for zip_info in member_infos:
                _extract_zip_member_by_path(zip_file, zip_info, output_dir)
            return

        root_fd = os.open(
            output_dir,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0),
        )
        try:
            for zip_info in member_infos:
                _extract_zip_member(zip_file, zip_info, root_fd)
        finally:
            os.close(root_fd)
