"""GET /api/v1/papers and /api/v1/papers/<paper id> (docs/DASHBOARD_API.md).

Titles, abstracts, passages and model output are untrusted: they are returned as JSON strings and nothing else.
Links to arXiv and doi.org are built here only from identifiers that match strict patterns, percent-encoded, on a
fixed https origin, so the page never has to build a link from paper data.

A viewer who is not signed in never learns which papers are the user's private seeds or examples: those papers are
left out of the list and answer 404 (storage.dashboard_private_papers), and seed discovery routes, `seed` verdicts
and the example papers a score or an exclusion names are left out of every other paper's answer.
"""

from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import asdict
from datetime import date, timedelta
from typing import Any

from paperwatch.core.discovery_routes import RouteKind, classify_discovery_route
from paperwatch.interfaces.dashboard.api_triage import current_relevance_json
from paperwatch.interfaces.dashboard.api_values import (
    PAPER_ID_PATTERN,
    REVIEW_ID_PATTERN,
    ApiRequest,
    bad_parameter,
    encode_cursor,
    not_found,
    page_of,
    parsed_json,
    require_table_cursor,
)
from paperwatch.pipeline.screening.title_only_notes import describe_note_reason, describe_title_only_comparison
from paperwatch.storage.catalog import load_paper
from paperwatch.storage.dashboard_paper_queries import (
    NOTED_STATE,
    PaperListItem,
    PaperListQuery,
    PaperOrder,
    TopicAssessmentRecord,
    TriageFilter,
    load_discovery_route_names,
    load_paper_citation_counts,
    load_paper_discoveries,
    load_paper_editions,
    load_paper_feedback,
    load_paper_identifiers,
    load_paper_jobs,
    load_paper_page,
    load_paper_possible_matches,
    load_paper_report_appearances,
    load_paper_review_summaries,
    load_paper_source_texts,
    load_paper_withdrawal,
    load_review,
    load_review_comparisons,
    load_review_evidence_passages,
    load_review_topic_assessments,
)
from paperwatch.storage.dashboard_private_papers import load_private_seed_paper_ids
from paperwatch.storage.dashboard_triage_queries import (
    PaperTriageRating,
    is_noted_paper_still_without_text,
    load_paper_triage,
)
from paperwatch.storage.promotion_exclusions import Unpromotable, load_stored_exclusion
from paperwatch.storage.ranking_store import (
    StoredPromotionExplanation,
    load_pair_explanations,
    load_promotion_explanation,
)
from paperwatch.storage.title_only_notes import StoredTitleOnlyNote, load_note
from paperwatch.storage.topic_store import load_topic, load_unarchived_topic_by_key

# The paper statuses, and `noted` (relevant by title, noted instead of read), which the list filters on as well.
PAPER_STATUSES = ("screened_out", "waiting_input", "queued", "reviewing", "complete", "failed", NOTED_STATE)
PAPER_ORDERS = tuple(order.value for order in PaperOrder)
TRIAGE_FILTERS = tuple(triage.value for triage in TriageFilter)
MAXIMUM_JOBS_PER_PAPER = 50
NEW_ARXIV_ID_PATTERN = re.compile(r"^\d{4}\.\d{4,5}$")
OLD_ARXIV_ID_PATTERN = re.compile(r"^[a-z][a-z-]*(\.[A-Z]{2})?/\d{7}$")
DOI_PATTERN = re.compile(r"^10\.\d{4,9}/[\x21-\x7e]{1,200}$")


def paper_links(arxiv_id: str | None, doi: str | None) -> dict[str, str]:
    """Links to the paper's public pages, only from identifiers of the expected shape."""
    links = {}
    if arxiv_id and (NEW_ARXIV_ID_PATTERN.match(arxiv_id) or OLD_ARXIV_ID_PATTERN.match(arxiv_id)):
        links["arxiv"] = "https://arxiv.org/abs/" + urllib.parse.quote(arxiv_id, safe="./")
    if doi and DOI_PATTERN.match(doi):
        links["doi"] = "https://doi.org/" + urllib.parse.quote(doi, safe="./")
    return links


def resolve_topic_id(request: ApiRequest, parameter_name: str = "topic") -> str | None:
    """A topic named by its id (tpc_...) or by the key of a topic that is not archived."""
    reference = request.single(parameter_name)
    if reference is None:
        return None
    if reference.startswith("tpc_"):
        topic = load_topic(request.connection, reference)
    else:
        topic = load_unarchived_topic_by_key(request.connection, reference)
    if topic is None:
        raise bad_parameter(parameter_name, "no such topic")
    return topic.topic_id


def _title_pattern(search_text: str) -> str:
    escaped = search_text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _day_start(day_text: str, parameter_name: str, *, days_later: int = 0) -> str:
    """The UTC timestamp at the start of a day (`until` is inclusive: the list stops at the next day's start)."""
    try:
        day = date.fromisoformat(day_text) + timedelta(days=days_later)
    except ValueError:
        raise bad_parameter(parameter_name, "not a calendar date") from None
    return f"{day.isoformat()}T00:00:00Z"


def is_seed_route(route: str) -> bool:
    return classify_discovery_route(route) is RouteKind.SEED_LIBRARY


def hidden_paper_ids(request: ApiRequest) -> frozenset[str]:
    """The papers this viewer may not see: the private seeds and examples, unless the viewer is the operator."""
    return frozenset() if request.viewer.is_operator else load_private_seed_paper_ids(request.connection)


def build_paper_list(request: ApiRequest) -> dict[str, Any]:
    limit = request.page_size()
    hidden = hidden_paper_ids(request)
    order = PaperOrder(request.choice("sort", PAPER_ORDERS) or PaperOrder.DISCOVERED.value)
    topic_id = resolve_topic_id(request)
    if order is not PaperOrder.DISCOVERED and topic_id is None:
        raise bad_parameter("sort", "a score order needs a topic")
    discovered_from = request.date("from")
    discovered_until = request.date("until")
    search_text = request.single("q")
    triage = request.choice("triage", TRIAGE_FILTERS)
    cursor_type: type = {PaperOrder.DISCOVERED: str, PaperOrder.TRIAGE_RATING: int}.get(order, float)
    cursor = require_table_cursor(request.cursor(), cursor_type, str)
    query = PaperListQuery(
        order=order,
        status=request.choice("status", PAPER_STATUSES),
        topic_id=topic_id,
        route=request.name("route"),
        discovered_from=_day_start(discovered_from, "from") if discovered_from else None,
        discovered_before=_day_start(discovered_until, "until", days_later=1) if discovered_until else None,
        title_pattern=_title_pattern(search_text) if search_text else None,
        triage=TriageFilter(triage) if triage else None,
        current_relevance_json=current_relevance_json(request.connection),
        cursor_sort_value=cursor[0] if cursor else None,
        cursor_paper_id=cursor[1] if cursor else None,
        limit=limit,
        hidden_paper_ids_json=json.dumps(sorted(hidden)),
    )
    rows, has_more = page_of(load_paper_page(request.connection, query), limit)
    return {
        "items": [_list_item_json(item) for item in rows],
        "next_cursor": encode_cursor([rows[-1].sort_value, rows[-1].paper_id]) if has_more else None,
        "limit": limit,
        "routes": [
            route
            for route in load_discovery_route_names(request.connection)
            if request.viewer.is_operator or not is_seed_route(route)
        ],
    }


def _list_item_json(item: PaperListItem) -> dict[str, Any]:
    item_json = asdict(item)
    item_json.pop("sort_value")
    item_json["links"] = paper_links(item.arxiv_id, item.doi)
    return item_json


def build_paper_detail(request: ApiRequest) -> dict[str, Any]:
    paper_id = request.path_parameter or ""
    if not PAPER_ID_PATTERN.match(paper_id):
        raise not_found("no such paper")
    connection = request.connection
    hidden = hidden_paper_ids(request)
    if paper_id in hidden:
        raise not_found("no such paper")
    try:
        paper = load_paper(connection, paper_id)
    except LookupError:
        raise not_found("no such paper") from None
    identifiers = load_paper_identifiers(connection, paper_id)
    identifier_values = {identifier.scheme: identifier.value for identifier in identifiers}
    review_summaries = load_paper_review_summaries(connection, paper_id)
    wanted_review_id = request.single("review_id")
    if wanted_review_id is not None and not REVIEW_ID_PATTERN.match(wanted_review_id):
        raise bad_parameter("review_id", "not a review id")
    shown_review_id = wanted_review_id or (review_summaries[0].review_id if review_summaries else None)
    promotion = load_promotion_explanation(connection, paper_id)
    is_operator = request.viewer.is_operator
    return {
        "paper": {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "authors": parsed_json(paper.authors_json) or [],
            "abstract": paper.abstract,
            "first_published_date": paper.first_published_date,
            "latest_revision_date": paper.latest_revision_date,
            "source_version": paper.source_version,
            "origin_route": paper.origin_route,
            "discovered_at": paper.discovered_at,
            "status": paper.status,
            "updated_at": paper.updated_at,
            "work_type": paper.work_type,
            "language": paper.language,
        },
        "identifiers": [asdict(identifier) for identifier in identifiers],
        "links": paper_links(identifier_values.get("arxiv"), identifier_values.get("doi")),
        "editions": [asdict(edition) for edition in load_paper_editions(connection, paper_id)],
        "discoveries": [
            asdict(discovery)
            for discovery in load_paper_discoveries(connection, paper_id)
            if is_operator or not is_seed_route(discovery.route)
        ],
        "citation_counts": [asdict(count) for count in load_paper_citation_counts(connection, paper_id)],
        "withdrawal": _optional_asdict(load_paper_withdrawal(connection, paper_id)),
        "possible_matches": [
            asdict(match)
            for match in load_paper_possible_matches(connection, paper_id)
            if match.other_paper_id not in hidden
        ],
        "scores": [
            {
                "topic_id": score.topic_id,
                "topic_key": score.topic_key,
                "topic_status": score.topic_status,
                "raw_score": score.unnormalized_score,
                "signals": score.signal_values,
                "fused_score": score.fused_score,
                "fusion": score.fusion,
                "ranked_at": score.ranked_at,
                "scored_at": score.scored_at,
                "matched_phrases": list(score.matched_phrases),
                "title_only": score.title_only,
                "title_only_comparison": describe_title_only_comparison(score.title_only_candidates_in_pool)
                if score.title_only
                else None,
                # The example papers a candidate resembles name the topic's private seed set.
                **({"closest_seed_ids": list(score.closest_seed_ids)} if is_operator else {}),
            }
            for score in load_pair_explanations(connection, paper_id)
        ],
        "triage": [
            _triage_json(rating, is_operator)
            for rating in load_paper_triage(connection, paper_id, current_relevance_json(connection))
        ],
        "promotion": None if promotion is None else _promotion_json(promotion, is_operator),
        "exclusion": _exclusion_json(load_stored_exclusion(connection, paper_id), is_operator),
        "note": _note_json(load_note(connection, paper_id), is_noted_paper_still_without_text(connection, paper_id)),
        "source_texts": [asdict(text) for text in load_paper_source_texts(connection, paper_id)],
        "jobs": [asdict(job) for job in load_paper_jobs(connection, paper_id, MAXIMUM_JOBS_PER_PAPER)],
        "reviews": [asdict(summary) for summary in review_summaries],
        "review": None if shown_review_id is None else _review_json(request, paper_id, shown_review_id),
        # a `seed` verdict names a private example paper of its topic: an operator's only
        "feedback": [
            {**asdict(feedback), "note": feedback.note if is_operator else None}
            for feedback in load_paper_feedback(connection, paper_id)
            if is_operator or feedback.verdict != "seed"
        ],
        "report_appearances": [
            asdict(appearance) for appearance in load_paper_report_appearances(connection, paper_id)
        ],
    }


def _triage_json(rating: PaperTriageRating, is_operator: bool) -> dict[str, Any]:
    """A paper's abstract rating for one topic. The model's reason argues from the topic's private question, like an
    assessment's explanation, so only an operator gets it."""
    return {
        "topic_id": rating.topic_id,
        "topic_key": rating.topic_key,
        "rating": rating.rating,
        "reason": rating.reason if is_operator else None,
        "current": rating.current,
        "rated_at": rating.rated_at,
        "model_identity": rating.model_identity,
        "shortlisted": rating.shortlisted,
        "inclusion": rating.inclusion,
        "fused_rank": rating.fused_rank,
    }


def _note_json(note: StoredTitleOnlyNote | None, still_without_text: bool | None) -> dict[str, Any] | None:
    """A note's facts; why the paper ranked stays in `scores` (its closest example papers are operator-only)."""
    if note is None:
        return None
    return {
        # False once an abstract or a usable text arrived: the paper is back in the ranking pools
        "still_without_text": bool(still_without_text),
        "noted_at": note.noted_at,
        "note_reason": note.note_reason,
        "reason_text": describe_note_reason(note.note_reason),
        "topic_key": note.topic_key,
        "rank_in_topic": note.rank_in_topic,
        "pool_size": note.pool_size,
        "triage_rating": note.triage_rating,
    }


def _optional_asdict(record: Any) -> dict[str, Any] | None:
    return None if record is None else asdict(record)


def _review_json(request: ApiRequest, paper_id: str, review_id: str) -> dict[str, Any]:
    connection = request.connection
    review = load_review(connection, paper_id, review_id)
    if review is None:
        raise not_found("no such review of this paper")
    return {
        **asdict(review.summary),
        "content": parsed_json(review.review_json),
        "reading_record": parsed_json(review.reading_record_json),
        "evidence_passages": [asdict(passage) for passage in load_review_evidence_passages(connection, review_id)],
        "topic_assessments": [
            _assessment_json(assessment.topic_key, assessment, request.viewer.is_operator)
            for assessment in load_review_topic_assessments(connection, review_id)
        ],
        "comparisons": [
            {
                **{key: value for key, value in asdict(comparison).items() if key != "comparison_json"},
                "content": parsed_json(comparison.comparison_json),
            }
            for comparison in load_review_comparisons(connection, review_id)
        ],
    }


def _assessment_json(topic_key: str, assessment: TopicAssessmentRecord, is_operator: bool) -> dict[str, Any]:
    """An assessment's ratings and scoring for everyone; its explanations and rationale, which argue from the private
    question, and the example papers it matched (the private seed set) only for an operator."""
    content = parsed_json(assessment.assessment_json)
    if isinstance(content, dict) and not is_operator:
        ratings = content.get("ratings")
        content = {
            "ratings": {
                name: {"rating": rating.get("rating")}
                for name, rating in (ratings.items() if isinstance(ratings, dict) else ())
                if isinstance(rating, dict)
            },
            "scoring": content.get("scoring"),
        }
    return {
        "topic_id": assessment.topic_id,
        "topic_key": topic_key,
        "topic_score": assessment.topic_score,
        "reassessment": assessment.reassessment,
        "assessed_at": assessment.assessed_at,
        "content": content,
        "content_is_complete": is_operator,
    }


def _exclusion_json(exclusion: Unpromotable | None, is_operator: bool) -> dict[str, Any] | None:
    """Why the paper is kept out of the ranking pools (at the last promotion), or None. The reason and the related
    paper may name a seed (a private example paper), so a viewer gets the rule only."""
    if exclusion is None:
        return None
    if not is_operator:
        return {"kind": exclusion.kind, "reason": None, "related_paper_id": None}
    return {"kind": exclusion.kind, "reason": exclusion.reason, "related_paper_id": exclusion.related_paper_id}


def _promotion_json(promotion: StoredPromotionExplanation, is_operator: bool) -> dict[str, Any]:
    promotion_json = asdict(promotion)
    if not is_operator:
        promotion_json["explanation"] = {
            key: value for key, value in promotion.explanation.items() if key != "closest_seed_ids"
        }
    return promotion_json
