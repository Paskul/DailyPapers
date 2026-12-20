"""The page's fingerprint: stable for unchanged files, different when any file's name or bytes change."""

from __future__ import annotations

from paperwatch.interfaces.dashboard.page_version import PAGE_VERSION_LENGTH, compute_page_version


def _page(directory):
    (directory / "js").mkdir()
    (directory / "index.html").write_text("<p>page</p>")
    (directory / "js" / "main.js").write_text("export const one = 1;")
    return directory


def test_the_fingerprint_is_stable_for_unchanged_files(tmp_path):
    root = _page(tmp_path / "static_a") if (tmp_path / "static_a").mkdir() is None else None
    assert compute_page_version(root) == compute_page_version(root)
    assert len(compute_page_version(root)) == PAGE_VERSION_LENGTH
    assert compute_page_version() == compute_page_version()


def test_the_fingerprint_changes_when_a_files_bytes_or_name_change(tmp_path):
    (tmp_path / "static").mkdir()
    root = _page(tmp_path / "static")
    before = compute_page_version(root)
    (root / "js" / "main.js").write_text("export const one = 2;")
    changed = compute_page_version(root)
    assert changed != before
    (root / "js" / "main.js").rename(root / "js" / "other.js")
    assert compute_page_version(root) not in (before, changed)
