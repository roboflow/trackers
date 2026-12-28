# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

# docs/ is not on pythonpath, so load the hook module directly from disk.
_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("contributing_links", _ROOT / "docs" / "hooks" / "contributing_links.py")
assert _spec is not None and _spec.loader is not None
contributing_links = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(contributing_links)

_BLOB = "https://github.com/roboflow/trackers/blob/develop"


@pytest.mark.parametrize(
    ("link", "expected"),
    [
        pytest.param("CODE_OF_CONDUCT.md", f"{_BLOB}/.github/CODE_OF_CONDUCT.md", id="same-directory"),
        pytest.param("../AGENTS.md", f"{_BLOB}/AGENTS.md", id="parent-directory"),
        pytest.param("../AGENTS.md#core-api", f"{_BLOB}/AGENTS.md#core-api", id="file-with-anchor"),
        pytest.param("#cla-signing", "#cla-signing", id="in-page-anchor"),
        pytest.param("https://pre-commit.com/", "https://pre-commit.com/", id="url"),
    ],
)
def test_absolutize_links_rewrites_only_repository_paths(link: str, expected: str) -> None:
    """Paths relative to `.github/` become GitHub URLs; anchors and URLs stay as they are."""
    result = contributing_links.absolutize_links(f"See [x]({link}).", _ROOT / ".github", _ROOT)

    assert result == f"See [x]({expected})."


def test_absolutize_links_rejects_missing_file() -> None:
    """A link to a file that does not exist fails the docs build instead of shipping a dead link."""
    with pytest.raises(FileNotFoundError, match=r"no-such-file\.md"):
        contributing_links.absolutize_links("[x](no-such-file.md)", _ROOT / ".github", _ROOT)
