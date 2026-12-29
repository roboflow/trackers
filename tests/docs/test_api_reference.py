# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import re
from importlib import import_module
from pathlib import Path

import pytest

DOCS = Path(__file__).parents[2] / "docs"
# The IoU guide holds the API reference of the IoU classes.
API_PAGES = [*sorted((DOCS / "api").glob("*.md")), DOCS / "guides" / "iou.md"]

# Public names that deliberately have no page entry of their own.
UNDOCUMENTED = {
    "CMCTMethod",  # old alias of CMCMethod, kept for compatibility
}


def _rendered_paths() -> list[str]:
    """Return the object paths of all mkdocstrings `:::` directives outside fenced code blocks."""
    paths = []
    for page in API_PAGES:
        text = re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.MULTILINE | re.DOTALL)
        paths += re.findall(r"^::: +([\w.]+)", text, flags=re.MULTILINE)
    return paths


def _resolve(path: str) -> object:
    """Import the object a directive points at, as `module.attribute`."""
    module, _, name = path.rpartition(".")
    return getattr(import_module(module), name)


@pytest.mark.parametrize("package_name", ["trackers", "trackers.eval", "trackers.reid", "trackers.tune"])
def test_every_public_name_is_on_an_api_page(package_name: str) -> None:
    """Each name in `__all__` has a directive on an API page that renders that same object."""
    package = import_module(package_name)
    paths = _rendered_paths()

    missing = [
        name
        for name in package.__all__
        if name not in UNDOCUMENTED
        and not any(
            path.rpartition(".")[2] == name and _resolve(path) is getattr(package, name) for path in paths
        )
    ]

    assert missing == []
