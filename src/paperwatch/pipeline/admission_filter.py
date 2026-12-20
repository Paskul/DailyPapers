"""Which provider records are left out at admission: works a provider states to be of an excluded type, or in a
language not admitted ([collection] excluded_work_types, languages). Unknown values always pass.

Applied by pipeline/page_ingestion.py to records that would create a NEW paper, on every provider route (feeds,
searches, historical plans, citing works, semantic search, related works, recommendations, references). Seeds and
example papers are catalogued by storage/seed_store.py and topics/seeds/example_lookup.py, never through this filter.
A paper already in the catalog is never deleted for its type; storage/admission_rules.not_promotable_condition()
keeps it from promotion instead.
"""

from __future__ import annotations

from dataclasses import dataclass

from paperwatch.config.sections.collection import CollectionSettings
from paperwatch.core.paper_records import CollectedPaperRecord
from paperwatch.core.work_kinds import normalized_settings_list


@dataclass(frozen=True)
class AdmissionFilter:
    excluded_work_types: frozenset[str]
    languages: frozenset[str]  # empty: every language

    @classmethod
    def from_settings(cls, collection_settings: CollectionSettings) -> AdmissionFilter:
        return cls(
            frozenset(normalized_settings_list(collection_settings.excluded_work_types)),
            frozenset(normalized_settings_list(collection_settings.languages)),
        )

    def reason_left_out(self, record: CollectedPaperRecord) -> str | None:
        """'dataset', 'language sv', ...; None when the record is admitted."""
        if record.work_type is not None and record.work_type.lower() in self.excluded_work_types:
            return record.work_type.lower()
        if self.languages and record.language is not None and record.language.lower() not in self.languages:
            return f"language {record.language.lower()}"
        return None


ADMIT_EVERYTHING = AdmissionFilter(frozenset(), frozenset())


def describe_left_out(left_out_by_reason: dict[str, int]) -> str:
    """'12 left out: 9 dataset, 2 language sv, 1 paratext' (most frequent first); '' when nothing was left out."""
    total = sum(left_out_by_reason.values())
    if not total:
        return ""
    reasons = sorted(left_out_by_reason.items(), key=lambda item: (-item[1], item[0]))
    return f"{total} left out: " + ", ".join(f"{count} {reason}" for reason, count in reasons)
