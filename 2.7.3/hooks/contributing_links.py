# ------------------------------------------------------------------------
# Trackers
# Copyright (c) 2026 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

"""MkDocs hook to include `.github/CONTRIBUTING.md` with working repository links.

The guide links repository files relative to `.github/`, which works on GitHub but not on the docs site. This hook
expands the include in `docs/contributing.md` itself and points those links at the files on GitHub.
"""

import re
from pathlib import Path

_PAGE = "contributing.md"
_SOURCE = ".github/CONTRIBUTING.md"
_INCLUDE = f'--8<-- "{_SOURCE}"'
_BLOB_URL = "https://github.com/roboflow/trackers/blob/develop"
# Inline link target that is neither an in-page anchor nor a URL with a scheme.
_RELATIVE_LINK = re.compile(r"\]\((?!#|[a-z][a-z0-9+.-]*:)([^)#\s]+)(#[^)\s]*)?\)")


def absolutize_links(markdown: str, source_dir: Path, repo_root: Path) -> str:
    """Point links relative to `source_dir` at the same files on GitHub.

    Args:
        markdown: Text with links to rewrite.
        source_dir: Directory the links are relative to.
        repo_root: Root directory of the repository.

    Returns:
        The text with absolute links. Anchors and URLs are unchanged.

    Raises:
        FileNotFoundError: If a link points to a path that does not exist.
    """
    root = repo_root.resolve()

    def replace(match: re.Match[str]) -> str:
        target = (source_dir / match.group(1)).resolve()
        if not target.exists():
            raise FileNotFoundError(f"{_SOURCE} links to a missing file: {match.group(1)}")
        return f"]({_BLOB_URL}/{target.relative_to(root).as_posix()}{match.group(2) or ''})"

    return _RELATIVE_LINK.sub(replace, markdown)


def on_page_markdown(markdown: str, page, config, **kwargs) -> str:
    """Replace the include on the contributing page with the rewritten guide."""
    if page.file.src_uri != _PAGE:
        return markdown
    if _INCLUDE not in markdown:
        raise ValueError(f"docs/{_PAGE} no longer includes {_SOURCE}")
    root = Path(config.config_file_path).parent
    source = root / _SOURCE
    guide = absolutize_links(source.read_text(encoding="utf-8"), source.parent, root)
    return markdown.replace(_INCLUDE, guide)
