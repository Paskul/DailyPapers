"""A short fingerprint of the page's files, so an open page can tell that the server was upgraded.

The session answer carries it as `page_version` (docs/DASHBOARD_API.md). It is a hash of public files and nothing
else, so every viewer may see it, also at `viewer_access = "none"`.
"""

from __future__ import annotations

import hashlib
from importlib import resources
from importlib.resources.abc import Traversable

PAGE_VERSION_LENGTH = 16


def _files_under(directory: Traversable, prefix: str = "") -> list[tuple[str, Traversable]]:
    found: list[tuple[str, Traversable]] = []
    for entry in directory.iterdir():
        name = f"{prefix}{entry.name}"
        if entry.is_dir():
            if entry.name != "__pycache__":
                found.extend(_files_under(entry, f"{name}/"))
        else:
            found.append((name, entry))
    return found


def compute_page_version(static_directory: Traversable | None = None) -> str:
    """The first 16 hex digits of a SHA-256 over the names and bytes of every file under `static/`, in name order."""
    root = static_directory or resources.files("paperwatch.interfaces.dashboard").joinpath("static")
    digest = hashlib.sha256()
    for name, entry in sorted(_files_under(root), key=lambda item: item[0]):
        content = entry.read_bytes()
        digest.update(f"{name}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()[:PAGE_VERSION_LENGTH]
