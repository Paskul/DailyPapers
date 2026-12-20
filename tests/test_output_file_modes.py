"""Reports and notes are readable by the shared group (core/file_output.py)."""

from __future__ import annotations

import stat

from paperwatch.core.file_output import OUTPUT_FILE_MODE, write_output_file_atomically


def test_reports_and_notes_are_readable_by_the_shared_group(tmp_path):
    report_path = tmp_path / "daily" / "2026-11-22.md"
    write_output_file_atomically(report_path, b"# report\n", containing_dir=tmp_path)
    assert stat.S_IMODE(report_path.stat().st_mode) == OUTPUT_FILE_MODE == 0o640
