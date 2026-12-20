"""The relevance hashes of a topic: what makes a stored score or topic assessment current or stale.

A revision's `relevance_sha256` covers what the revision defines about relevance: the private question and the seed
sources. A topic's effective relevance hash (`ActiveTopic.relevance_sha256`) adds what is stored beside revisions
and still changes what the model is told: the approved phrases of a topic without a written question (they stand in
for the question), and the papers the user marked as seeds. Search-only inputs (arXiv categories, the phrases of a
topic that has a question) do not change relevance, so changing them never rescores or re-assesses anything.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from paperwatch.core.text_normalization import collapse_whitespace


def compute_revision_relevance_sha256(
    question: str, zotero_collections: tuple[str, ...], csl_json_files: tuple[str, ...]
) -> str:
    relevance_fields = {
        "question": collapse_whitespace(question),
        "zotero_collections": sorted(zotero_collections),
        "csl_json_files": sorted(csl_json_files),
    }
    return _sha256_of_fields(relevance_fields)


def compute_topic_relevance_sha256(
    revision_relevance_sha256: str,
    *,
    has_written_question: bool,
    approved_phrases: tuple[str, ...],
    example_paper_identifiers: tuple[str, ...],
) -> str:
    relevance_fields: dict[str, Any] = {"revision": revision_relevance_sha256}
    if not has_written_question and approved_phrases:
        relevance_fields["phrases_in_place_of_question"] = sorted(phrase.lower() for phrase in approved_phrases)
    if example_paper_identifiers:
        relevance_fields["example_paper_identifiers"] = sorted(example_paper_identifiers)
    if len(relevance_fields) == 1:
        return revision_relevance_sha256
    return _sha256_of_fields(relevance_fields)


def _sha256_of_fields(fields: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
