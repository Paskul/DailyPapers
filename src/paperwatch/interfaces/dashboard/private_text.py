"""The last clean-up before a response leaves for a viewer who is not a signed-in operator.

What a viewer may read is decided before this, by `[dashboard] viewer_access` (viewer_access.py) and by each view,
which leaves private fields out. This module only tidies what remains:
* An exact copy of a topic question (any revision's) is replaced wherever it appears. This is NOT a privacy control:
  model output written to answer a question (report syntheses, comparisons, reasons) can restate or paraphrase it,
  and no replacement catches that. Operators who must keep their questions from viewers set viewer_access to
  "status" or "none".
* A private seed or example paper (storage.dashboard_private_papers) is left out of every list of papers, and a
  phrase or exclusion that names one loses that reference.
* Every path under a directory of this installation (the home, its state, output and source directories, and the
  account's home directory) is cut down to its file name, wherever it appears: a field or an error message.
* Who made a change from the dashboard (`dashboard:<login>`, a Tailscale login is an e-mail address) becomes
  `dashboard:operator`: a viewer may see that the operator asked, not who the operator is.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from paperwatch.config import AppConfig

PRIVATE_TEXT_PLACEHOLDER = "[private]"
MINIMUM_REDACTED_CHARACTERS = 8  # shorter "questions" would blank ordinary words; they tell nothing anyway
LOCAL_PATH_PLACEHOLDER = "[path]"
MINIMUM_DIRECTORY_CHARACTERS = 2  # never treat "/" as a private directory
DASHBOARD_AUTHOR_PREFIX = "dashboard:"
ANONYMOUS_DASHBOARD_AUTHOR = "dashboard:operator"
AUTHOR_KEYS = frozenset({"requested_by", "created_by", "decided_by", "given_by"})
LISTED_PAPER_KEYS = ("paper_id", "other_paper_id")  # a list item naming a private paper is left out
# a reference to a private paper is cleared, with the text that comes with it
PAPER_REFERENCE_KEYS = {"suggested_from_paper_id": ("suggested_from_title",), "related_paper_id": ()}
# A path continues until white space, a quote, or punctuation that ends a path in a sentence.
PATH_CONTINUATION = r"(?P<rest>/[^\s\"'<>(),;:\[\]{}]*)?(?![\w.-])"


def without_private_text(value: Any, private_texts: list[str]) -> Any:
    """`value` (JSON-ready data) with every occurrence of each private text replaced, longest text first."""
    texts = sorted(
        {text.strip() for text in private_texts if len(text.strip()) >= MINIMUM_REDACTED_CHARACTERS},
        key=len,
        reverse=True,
    )
    if not texts:
        return value
    return _redact(value, texts)


def _redact(value: Any, texts: list[str]) -> Any:
    if isinstance(value, str):
        for text in texts:
            if text in value:
                value = value.replace(text, PRIVATE_TEXT_PLACEHOLDER)
        return value
    if isinstance(value, dict):
        return {_redact(key, texts): _redact(item, texts) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_redact(item, texts) for item in value]
    return value


def without_private_papers(value: Any, private_paper_ids: frozenset[str]) -> Any:
    """`value` without list items that name a private paper, and with references to one cleared: the known
    reference keys with the text that comes with them, and any other value that is exactly a private paper id
    (a list entry is left out, any other value becomes null)."""
    if not private_paper_ids:
        return value
    if isinstance(value, str):
        return None if value in private_paper_ids else value
    if isinstance(value, list | tuple):
        return [
            without_private_papers(item, private_paper_ids)
            for item in value
            if not (isinstance(item, dict) and any(item.get(key) in private_paper_ids for key in LISTED_PAPER_KEYS))
            and not (isinstance(item, str) and item in private_paper_ids)
        ]
    if isinstance(value, dict):
        shown = {key: without_private_papers(item, private_paper_ids) for key, item in value.items()}
        for reference_key, companion_keys in PAPER_REFERENCE_KEYS.items():
            if value.get(reference_key) in private_paper_ids:
                shown[reference_key] = None
                for companion_key in companion_keys:
                    if companion_key in shown:
                        shown[companion_key] = None
        return shown
    return value


def local_directories(app_config: AppConfig) -> list[str]:
    """The directories whose paths a viewer must not see: the installation's, and the account's home directory."""
    candidates: list[Path] = [
        app_config.home_dir,
        app_config.state_dir,
        app_config.output_dir,
        app_config.local_sources_dir,
        app_config.embedding_model_dir,
        app_config.collector_credentials_path.parent,
    ]
    try:
        candidates.append(Path.home())
    except RuntimeError:  # no home directory for this account
        pass
    directories: set[str] = set()
    for candidate in candidates:
        for form in (candidate, _resolved(candidate)):
            text = str(form).rstrip("/")
            if len(text) >= MINIMUM_DIRECTORY_CHARACTERS:
                directories.add(text)
    return sorted(directories, key=len, reverse=True)


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def without_local_paths(value: Any, directories: Iterable[str]) -> Any:
    """`value` with each path under one of `directories` replaced by its file name (or LOCAL_PATH_PLACEHOLDER for the
    directory itself), and each dashboard author replaced by ANONYMOUS_DASHBOARD_AUTHOR."""
    ordered = sorted({directory for directory in directories if directory}, key=len, reverse=True)
    pattern = None
    if ordered:
        alternatives = "|".join(re.escape(directory) for directory in ordered)
        pattern = re.compile(f"(?:{alternatives}){PATH_CONTINUATION}")
    return _without_paths(value, pattern, key=None)


def _file_name_of(match: re.Match[str]) -> str:
    rest = (match.group("rest") or "").rstrip("/")
    file_name = rest.rsplit("/", 1)[-1]
    return file_name or LOCAL_PATH_PLACEHOLDER


def _without_paths(value: Any, pattern: re.Pattern[str] | None, *, key: str | None) -> Any:
    if isinstance(value, str):
        if key in AUTHOR_KEYS and value.startswith(DASHBOARD_AUTHOR_PREFIX):
            return ANONYMOUS_DASHBOARD_AUTHOR
        return pattern.sub(_file_name_of, value) if pattern is not None else value
    if isinstance(value, dict):
        return {
            _without_paths(item_key, pattern, key=None): _without_paths(item, pattern, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [_without_paths(item, pattern, key=key) for item in value]
    return value


def snapshot_for_viewer(snapshot: dict[str, Any]) -> dict[str, Any]:
    """The dashboard snapshot without the fields that only make sense on the machine itself: the home directory, and
    the report file's path (its file name stays)."""
    shown = dict(snapshot)
    meta = shown.get("meta")
    if isinstance(meta, dict):
        shown["meta"] = {key: item for key, item in meta.items() if key != "home"}
    now = shown.get("now")
    report = now.get("report") if isinstance(now, dict) else None
    latest = report.get("latest") if isinstance(report, dict) else None
    if isinstance(now, dict) and isinstance(report, dict) and isinstance(latest, dict):
        output_path = latest.get("output_path")
        shown_latest = {
            **latest,
            "output_path": Path(output_path).name if isinstance(output_path, str) and output_path else None,
        }
        shown["now"] = {**now, "report": {**report, "latest": shown_latest}}
    return shown
