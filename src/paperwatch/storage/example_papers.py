"""A topic's example papers as seeds (tables `topic_seed_papers`, `paper_aliases`, `paper_editions`,
`paper_withdrawals`; read-only).

An example paper is named by identifier ('arxiv:...', 'doi:...'). It is a seed of its topic once the catalog holds a
paper with that identifier: the preferred edition's title and abstract are its matching text (title only when there
is no abstract). Until then it is not a seed. A withdrawn or retracted paper is never a seed.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from enum import StrEnum

from paperwatch.core.errors import SourceInputError
from paperwatch.core.scholarly_identifiers import normalize_identifier
from paperwatch.core.seed_records import MATCHING_TEXT_TITLE_AND_ABSTRACT, MATCHING_TEXT_TITLE_ONLY, build_seed_id
from paperwatch.core.topic_records import ActiveTopic
from paperwatch.storage.catalog import find_paper_id_by_undisputed_identifier, is_paper_withdrawn, load_paper
from paperwatch.storage.reading_queue import select_edition_to_read
from paperwatch.storage.seed_store import StoredSeed

EXAMPLE_SEED_SOURCE = "example"  # seed ids are 'example:<identifier>'


class ExamplePaperStatus(StrEnum):
    SEED = "seed"  # in the catalog with title and abstract
    TITLE_ONLY_SEED = "title_only_seed"  # in the catalog, no abstract: matched by title only
    NOT_IN_CATALOG = "not_in_catalog"  # no catalogued paper has this identifier yet
    WITHDRAWN = "withdrawn"  # withdrawn or retracted: never a seed


@dataclass(frozen=True)
class ExamplePaperState:
    identifier: str
    status: ExamplePaperStatus
    paper_id: str | None = None

    @property
    def is_seed(self) -> bool:
        return self.status in (ExamplePaperStatus.SEED, ExamplePaperStatus.TITLE_ONLY_SEED)


def resolve_example_papers(
    connection: sqlite3.Connection, topic: ActiveTopic
) -> tuple[list[StoredSeed], list[ExamplePaperState]]:
    """The topic's example papers that are seeds now, and the state of every one, in identifier order."""
    seeds: list[StoredSeed] = []
    states: list[ExamplePaperState] = []
    for identifier_text in topic.example_paper_identifiers:
        scheme, _, value = identifier_text.partition(":")
        paper_id = find_paper_id_by_undisputed_identifier(connection, normalize_identifier(scheme, value))
        edition = select_edition_to_read(connection, paper_id) if paper_id is not None else None
        if paper_id is None or edition is None:
            states.append(ExamplePaperState(identifier_text, ExamplePaperStatus.NOT_IN_CATALOG))
            continue
        if is_paper_withdrawn(connection, paper_id):
            states.append(ExamplePaperState(identifier_text, ExamplePaperStatus.WITHDRAWN, paper_id))
            continue
        has_abstract = bool(edition.abstract and edition.abstract.strip())
        first_published_date = load_paper(connection, paper_id).first_published_date
        metadata_sha256 = hashlib.sha256(
            json.dumps([identifier_text, edition.title, edition.abstract], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        seeds.append(
            StoredSeed(
                seed_id=build_seed_id(EXAMPLE_SEED_SOURCE, identifier_text),
                seed_source=EXAMPLE_SEED_SOURCE,
                seed_item_key=identifier_text,
                paper_id=paper_id,
                title=edition.title,
                authors=tuple(json.loads(edition.authors_json)),
                abstract=edition.abstract if has_abstract else None,
                publication_year=int(first_published_date[:4]) if first_published_date else None,
                matching_text_kind=MATCHING_TEXT_TITLE_AND_ABSTRACT if has_abstract else MATCHING_TEXT_TITLE_ONLY,
                metadata_sha256=metadata_sha256,
                stated_identifiers=(identifier_text,),
            )
        )
        states.append(
            ExamplePaperState(
                identifier_text,
                ExamplePaperStatus.SEED if has_abstract else ExamplePaperStatus.TITLE_ONLY_SEED,
                paper_id,
            )
        )
    return seeds, states


def load_example_paper_title(connection: sqlite3.Connection, identifier_text: str) -> str | None:
    """The catalog title of an example paper, or None while it is not catalogued."""
    scheme, _, value = identifier_text.partition(":")
    try:
        paper_id = find_paper_id_by_undisputed_identifier(connection, normalize_identifier(scheme, value))
    except SourceInputError:  # a damaged seed id names no paper
        return None
    edition = select_edition_to_read(connection, paper_id) if paper_id is not None else None
    return None if edition is None else edition.title
