# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import errno
import os
import stat
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import IO

import pytest

from trackers.utils import downloader
from trackers.utils.downloader import _extract_zip, _extract_zip_member_by_path, _safe_zip_member_parts


def _write_zip(zip_path: Path, members: list[tuple[str | zipfile.ZipInfo, str]]) -> None:
    """Write a ZIP archive containing the provided text members."""
    with zipfile.ZipFile(zip_path, "w") as zip_file:
        for member, contents in members:
            zip_file.writestr(member, contents)


def _raw_zip_info(filename: str) -> zipfile.ZipInfo:
    """Create a ZIP member name without platform separator normalization."""
    zip_info = zipfile.ZipInfo("placeholder")
    zip_info.filename = filename
    return zip_info


def _extract_zip_by_path(zip_path: Path, output_dir: Path) -> None:
    """Extract every member with the path-based fallback that `_extract_zip` selects on Windows."""
    with zipfile.ZipFile(zip_path) as zip_file:
        for zip_info in zip_file.infolist():
            _extract_zip_member_by_path(zip_file, zip_info, output_dir)


def _refuse_replacement(*args: object, **kwargs: object) -> None:
    """Stand in for `os.replace` in a folder that does not allow it."""
    raise PermissionError(errno.EPERM, "Operation not permitted")


_EXTRACTORS = [
    pytest.param(_extract_zip, id="platform-default"),
    pytest.param(_extract_zip_by_path, id="by-path"),
]


def test_extract_zip_extracts_safe_members(tmp_path: Path) -> None:
    """Safe members are extracted beneath the requested output directory."""
    zip_path = tmp_path / "archive.zip"
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    _write_zip(
        zip_path,
        [
            ("nested/file.txt", "payload"),
            ("root.txt", "top"),
        ],
    )

    _extract_zip(zip_path, output_dir)

    assert (output_dir / "nested" / "file.txt").read_text() == "payload"
    assert (output_dir / "root.txt").read_text() == "top"


@pytest.mark.parametrize(
    ("member_name", "message"),
    [
        ("../escape.txt", "escapes output directory"),
        ("/escape.txt", "escapes output directory"),
        ("nested/../../escape.txt", "escapes output directory"),
        pytest.param(
            _raw_zip_info("nested\\escape.txt"),
            "escapes output directory",
            marks=pytest.mark.skipif(
                os.name == "nt",
                reason="zipfile normalizes backslash member names while reading on Windows",
            ),
        ),
        ("C:escape.txt", "escapes output directory"),
        ("C:/escape.txt", "escapes output directory"),
        (zipfile.ZipInfo(""), "empty member name"),
    ],
)
def test_extract_zip_rejects_unsafe_members(
    tmp_path: Path,
    member_name: str | zipfile.ZipInfo,
    message: str,
) -> None:
    """Unsafe member names fail before any files are extracted."""
    zip_path = tmp_path / "archive.zip"
    output_dir = tmp_path / "output"
    outside_target = tmp_path / "escape.txt"
    output_dir.mkdir()
    outside_target.write_text("sentinel")
    _write_zip(
        zip_path,
        [
            ("safe.txt", "safe"),
            (member_name, "evil"),
        ],
    )

    with pytest.raises(ValueError, match=message):
        _extract_zip(zip_path, output_dir)

    assert list(output_dir.iterdir()) == []
    assert outside_target.read_text() == "sentinel"


def test_safe_zip_member_parts_rejects_raw_backslash() -> None:
    """Raw ZIP member validation rejects backslash separators."""
    with pytest.raises(ValueError, match="escapes output directory"):
        _safe_zip_member_parts("nested\\escape.txt")


def _link_directory(link: Path, target: Path) -> None:
    """Link a directory with a junction on Windows, which needs no extra rights, and with a symlink elsewhere."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


class TestWindowsExtraction:
    """The path-based route used on Windows keeps every write inside the output directory."""

    @pytest.mark.parametrize(
        "member_name",
        [
            pytest.param("a/C:/x.txt", id="drive-root"),
            pytest.param("a/C:x.txt", id="drive-relative"),
            pytest.param("a/file.txt:stream", id="alternate-data-stream"),
        ],
    )
    def test_colon_is_rejected_before_extraction(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, member_name: str
    ) -> None:
        """A later part with a drive or a stream name stops the extraction before the first file is written.

        Joining the part `C:` to a Windows path discards everything before it, so the output directory would be lost.
        """
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        _write_zip(zip_path, [("safe.txt", "safe"), (member_name, "evil")])

        with monkeypatch.context() as patched:
            patched.setattr(downloader.os, "name", "nt")
            with pytest.raises(ValueError, match="not valid on Windows"):
                _extract_zip(zip_path, output_dir)

        assert list(output_dir.iterdir()) == []

    @pytest.mark.skipif(os.name == "nt", reason="Windows does not allow a colon in a file name")
    def test_colon_in_later_part_is_extracted_on_unix(self, tmp_path: Path) -> None:
        """A name with a colon after the first folder is an ordinary file name outside Windows."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        _write_zip(zip_path, [("a/12:30.txt", "payload"), ("a/C:/x.txt", "payload")])

        _extract_zip(zip_path, output_dir)

        assert (output_dir / "a" / "12:30.txt").read_text() == "payload"
        assert (output_dir / "a" / "C:" / "x.txt").read_text() == "payload"

    @pytest.mark.parametrize("member_name", ["link/file.txt", "link/new/file.txt", "link/new/"])
    def test_linked_directory_cannot_redirect_writes(self, tmp_path: Path, member_name: str) -> None:
        """A junction or symlink below the output directory that leads outside stops the member, folders included."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        outside_dir = tmp_path / "outside"
        output_dir.mkdir()
        outside_dir.mkdir()
        _link_directory(output_dir / "link", outside_dir)
        _write_zip(zip_path, [(member_name, "")])

        with pytest.raises(ValueError, match="escapes output directory"):
            _extract_zip_by_path(zip_path, output_dir)

        assert list(outside_dir.iterdir()) == []

    def test_linked_output_directory_is_usable(self, tmp_path: Path) -> None:
        """An output directory that is itself a link receives the files in the folder it points to."""
        zip_path = tmp_path / "archive.zip"
        target_dir = tmp_path / "target"
        target_dir.mkdir()
        _link_directory(tmp_path / "output", target_dir)
        _write_zip(zip_path, [("nested/file.txt", "payload")])

        _extract_zip_by_path(zip_path, tmp_path / "output")

        assert (target_dir / "nested" / "file.txt").read_text() == "payload"


@pytest.mark.skipif(os.name == "nt", reason="fd-anchored swap probe is Unix-only")
def test_extract_zip_survives_output_dir_swap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A path swap after opening `output_dir` does not redirect writes."""
    zip_path = tmp_path / "archive.zip"
    output_dir = tmp_path / "output"
    backup_dir = tmp_path / "output-real"
    outside_dir = tmp_path / "outside"
    output_dir.mkdir()
    outside_dir.mkdir()
    _write_zip(zip_path, [("payload.txt", "payload")])

    original_open = downloader.os.open
    swapped = False

    def open_wrapper(
        path: os.PathLike[str] | str,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal swapped
        if dir_fd is None:
            fd = original_open(path, flags, mode)
        else:
            fd = original_open(path, flags, mode, dir_fd=dir_fd)

        if not swapped and dir_fd is None:
            output_dir.rename(backup_dir)
            output_dir.symlink_to(outside_dir, target_is_directory=True)
            swapped = True

        return fd

    monkeypatch.setattr(downloader.os, "open", open_wrapper)

    _extract_zip(zip_path, output_dir)

    assert (backup_dir / "payload.txt").read_text() == "payload"
    assert not (outside_dir / "payload.txt").exists()


class TestExtractZipReplacesFiles:
    """Extraction swaps complete files into place on both the dir-fd and the path-based route."""

    @pytest.mark.parametrize("extract", _EXTRACTORS)
    @pytest.mark.parametrize(
        "existing", [pytest.param({"file.txt": "old payload"}, id="existing-file"), pytest.param({}, id="new-file")]
    )
    def test_interrupted_copy_leaves_the_directory_as_it_was(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extract: Callable[[Path, Path], None],
        existing: dict[str, str],
    ) -> None:
        """An extraction interrupted halfway keeps an existing file and leaves no partial or temporary one."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        _write_zip(zip_path, [("file.txt", "new payload")])
        for name, content in existing.items():
            (output_dir / name).write_text(content)

        def copy_part_then_interrupt(source: IO[bytes], target: IO[bytes], length: int = 0) -> None:
            target.write(source.read(3))
            target.flush()
            raise KeyboardInterrupt

        monkeypatch.setattr(downloader.shutil, "copyfileobj", copy_part_then_interrupt)

        with pytest.raises(KeyboardInterrupt):
            extract(zip_path, output_dir)

        assert {path.name: path.read_text() for path in output_dir.iterdir()} == existing

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permission bits")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    @pytest.mark.parametrize(
        ("existing_mode", "kept_mode"),
        [
            pytest.param(None, None, id="new"),
            pytest.param(0o640, 0o640, id="0640"),
            pytest.param(0o4755, 0o755, id="setuid"),
            pytest.param(0o2755, 0o755, id="setgid"),
        ],
    )
    def test_file_mode_matches_a_direct_write(
        self,
        tmp_path: Path,
        extract: Callable[[Path, Path], None],
        existing_mode: int | None,
        kept_mode: int | None,
    ) -> None:
        """A new file gets the usual mode, and an overwritten one keeps its own without setuid and setgid."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        _write_zip(zip_path, [("file.txt", "new payload")])
        direct_write = tmp_path / "direct.txt"
        direct_write.write_text("reference")
        expected_mode = stat.S_IMODE(direct_write.stat().st_mode)
        extracted = output_dir / "file.txt"
        if existing_mode is not None and kept_mode is not None:
            extracted.write_text("old payload")
            extracted.chmod(existing_mode)
            if stat.S_IMODE(extracted.stat().st_mode) != existing_mode:
                pytest.skip("The system does not let this user set the mode")
            expected_mode = kept_mode

        extract(zip_path, output_dir)

        assert extracted.read_text() == "new payload"
        assert stat.S_IMODE(extracted.stat().st_mode) == expected_mode

    @pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix permission bits")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    @pytest.mark.parametrize(
        ("existing_mode", "created_mode"), [pytest.param(None, 0o644, id="new"), pytest.param(0o640, 0o600, id="0640")]
    )
    def test_temporary_file_is_private_until_it_gets_the_old_mode(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extract: Callable[[Path, Path], None],
        existing_mode: int | None,
        created_mode: int,
    ) -> None:
        """Other users cannot open the copy of a file they may not read, while a new file has the usual mode at once."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        _write_zip(zip_path, [("file.txt", "new payload")])
        if existing_mode is not None:
            (output_dir / "file.txt").write_text("old payload")
            (output_dir / "file.txt").chmod(existing_mode)
        original_open = downloader.os.open
        original_chmod = downloader.os.chmod
        created_modes: list[int] = []
        staged_path: Path | None = None
        restored: list[tuple[int, bytes]] = []

        def recording_open(
            path: os.PathLike[str] | str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
        ) -> int:
            nonlocal staged_path
            fd = original_open(path, flags, mode, dir_fd=dir_fd)
            if flags & os.O_CREAT:
                staged_path = output_dir / Path(path).name
                created_modes.append(stat.S_IMODE(os.fstat(fd).st_mode))
            return fd

        def recording_chmod(path: int, mode: int) -> None:
            if staged_path is None:
                raise RuntimeError("The replacement must be staged before its mode is restored")
            restored.append((stat.S_IMODE(os.fstat(path).st_mode), staged_path.read_bytes()))
            original_chmod(path, mode)

        monkeypatch.setattr(downloader.os, "open", recording_open)
        monkeypatch.setattr(downloader.os, "chmod", recording_chmod)
        previous_mask = os.umask(0o022)
        try:
            extract(zip_path, output_dir)
        finally:
            os.umask(previous_mask)

        assert created_modes == [created_mode]
        assert restored == ([] if existing_mode is None else [(0o600, b"new payload")])
        assert stat.S_IMODE((output_dir / "file.txt").stat().st_mode) == (
            created_mode if existing_mode is None else existing_mode
        )

    @pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="Only checked for Unix users without root access")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    def test_folder_without_write_permission_overwrites_file_as_deprecated(
        self, tmp_path: Path, extract: Callable[[Path, Path], None]
    ) -> None:
        """2.7.2 wrote into the existing file, so this still works and warns."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        existing = output_dir / "file.txt"
        existing.write_text("old and longer payload")
        existing.chmod(0o640)
        _write_zip(zip_path, [("file.txt", "new payload")])

        output_dir.chmod(0o500)
        try:
            with pytest.warns(FutureWarning, match="folder does not allow replacing it"):
                extract(zip_path, output_dir)
        finally:
            output_dir.chmod(0o700)

        assert {path.name: path.read_text() for path in output_dir.iterdir()} == {"file.txt": "new payload"}
        assert stat.S_IMODE(existing.stat().st_mode) == 0o640

    @pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="Only checked for Unix users without root access")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    @pytest.mark.parametrize("member", ["new.txt", "shared.txt"], ids=["new-file", "file-with-second-name"])
    def test_folder_without_write_permission_refuses_other_targets(
        self, tmp_path: Path, extract: Callable[[Path, Path], None], member: str
    ) -> None:
        """A new file cannot be created, and a file that has a second name is not written through."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("sentinel")
        (output_dir / "shared.txt").hardlink_to(outside)
        _write_zip(zip_path, [(member, "new payload")])

        output_dir.chmod(0o500)
        try:
            with pytest.raises(PermissionError):
                extract(zip_path, output_dir)
        finally:
            output_dir.chmod(0o700)

        assert outside.read_text() == "sentinel"
        assert [path.name for path in output_dir.iterdir()] == ["shared.txt"]

    @pytest.mark.skipif(os.name == "nt", reason="O_NOFOLLOW is Unix-only")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    def test_refused_replacement_overwrites_file_as_deprecated(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extract: Callable[[Path, Path], None]
    ) -> None:
        """A sticky folder takes a new file but does not let it replace the one of another user."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        existing = output_dir / "file.txt"
        existing.write_text("old and longer payload")
        existing.chmod(0o640)
        _write_zip(zip_path, [("file.txt", "new payload")])
        monkeypatch.setattr(downloader.os, "replace", _refuse_replacement)

        with pytest.warns(FutureWarning, match="folder does not allow replacing it"):
            extract(zip_path, output_dir)

        assert {path.name: path.read_text() for path in output_dir.iterdir()} == {"file.txt": "new payload"}
        assert stat.S_IMODE(existing.stat().st_mode) == 0o640

    @pytest.mark.skipif(os.name == "nt", reason="O_NOFOLLOW is Unix-only")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    def test_refused_replacement_keeps_system_protected_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extract: Callable[[Path, Path], None]
    ) -> None:
        """Linux refuses an `O_CREAT` open of another user's file in a shared sticky folder, so extraction fails."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        (output_dir / "file.txt").write_text("old")
        _write_zip(zip_path, [("file.txt", "new payload")])
        real_open = os.open

        def protected_open(path: str, flags: int, *args: int, **kwargs: int) -> int:
            if Path(path).name == "file.txt" and flags & os.O_CREAT:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(downloader.os, "replace", _refuse_replacement)
        monkeypatch.setattr(downloader.os, "open", protected_open)

        with pytest.raises(PermissionError):
            extract(zip_path, output_dir)

        assert {path.name: path.read_text() for path in output_dir.iterdir()} == {"file.txt": "old"}

    @pytest.mark.parametrize("extract", _EXTRACTORS)
    @pytest.mark.parametrize("has_second_name", [True, False], ids=["file-with-second-name", "no-link-protection"])
    def test_refused_replacement_leaves_unsafe_target(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        extract: Callable[[Path, Path], None],
        has_second_name: bool,
    ) -> None:
        """A file with a second name, or on a platform without `O_NOFOLLOW`, is not written in place."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        existing = output_dir / "file.txt"
        existing.write_text("sentinel")
        if has_second_name:
            (tmp_path / "outside.txt").hardlink_to(existing)
        else:
            monkeypatch.delattr(downloader.os, "O_NOFOLLOW", raising=False)
        _write_zip(zip_path, [("file.txt", "new payload")])
        monkeypatch.setattr(downloader.os, "replace", _refuse_replacement)

        with pytest.raises(PermissionError):
            extract(zip_path, output_dir)

        assert {path.name: path.read_text() for path in output_dir.iterdir()} == {"file.txt": "sentinel"}

    @pytest.mark.skipif(os.name == "nt", reason="O_NOFOLLOW is Unix-only")
    @pytest.mark.parametrize("extract", _EXTRACTORS)
    def test_symlinked_target_is_refused(self, tmp_path: Path, extract: Callable[[Path, Path], None]) -> None:
        """A symlink in place of a member is neither followed nor replaced."""
        zip_path = tmp_path / "archive.zip"
        output_dir = tmp_path / "output"
        output_dir.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("sentinel")
        (output_dir / "file.txt").symlink_to(outside)
        _write_zip(zip_path, [("file.txt", "new payload")])

        with pytest.raises(OSError, match=r"file\.txt"):
            extract(zip_path, output_dir)

        assert outside.read_text() == "sentinel"
        assert [path.name for path in output_dir.iterdir()] == ["file.txt"]
