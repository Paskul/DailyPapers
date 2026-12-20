"""GET /api/v1/topics and /api/v1/topics/<key or topic id> (docs/DASHBOARD_API.md).

A topic's question, its example papers (identifiers of the private seed set), its seed library sources, the hash of
its relevance inputs (which would confirm a guessed question) and the operator's change notes are private: they
appear only for a signed-in operator. Phrases are public by design (approved ones are sent to paper
providers), so everyone sees them with their status.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from paperwatch.config import AppConfig
from paperwatch.core.topic_records import TopicStatus
from paperwatch.interfaces.dashboard.api_triage import describe_topic_triage
from paperwatch.interfaces.dashboard.api_values import ApiRequest, not_found
from paperwatch.storage.dashboard_lookups import load_paper_titles
from paperwatch.storage.dashboard_topic_queries import (
    PhraseStatusCounts,
    TopicFunnel,
    count_phrases_by_status,
    count_topic_funnels,
)
from paperwatch.storage.discovery_coverage import load_discovery_coverage
from paperwatch.storage.ranking_store import load_fusion_fit
from paperwatch.storage.topic_store import (
    StoredTopic,
    load_topic,
    load_topic_example_paper_identifiers,
    load_topic_queries,
    load_topic_revision,
    load_topic_revisions,
    load_topics,
    load_unarchived_topic_by_key,
)

PHRASE_LEAVES_THE_MACHINE = "An approved phrase is sent to the paper providers as a search: it leaves this machine."


def roles_on_hosted_models(app_config: AppConfig) -> list[str]:
    """The roles whose configured model is hosted: their inputs, the topic question among them, go to its provider."""
    return sorted(
        role_name
        for role_name, limits in app_config.role_limits.items()
        if (model := app_config.models_by_name.get(limits.model)) is not None and model.is_hosted
    )


def describe_where_text_goes(app_config: AppConfig) -> str:
    """The notice beside the phrase controls, for this installation's model routing: a phrase goes to the paper
    providers; the question never does, but the models that read papers see it, a hosted one only if a role is
    routed to it."""
    hosted_roles = roles_on_hosted_models(app_config)
    if hosted_roles:
        question_text = (
            "The topic's question is never sent to a paper provider. The models that read papers see it, and these "
            "roles run on a hosted model, so their calls send it to that model's provider: "
            + ", ".join(role_name.replace("_", " ") for role_name in hosted_roles)
            + "."
        )
    else:
        question_text = (
            "The topic's question is never sent to a paper provider. The models that read papers see it; no role is "
            "routed to a hosted model, so it goes only to the models this installation runs itself."
        )
    return f"{PHRASE_LEAVES_THE_MACHINE} {question_text}"


def _topic_json(topic: StoredTopic) -> dict[str, Any]:
    return {
        "topic_id": topic.topic_id,
        "topic_key": topic.topic_key,
        "status": topic.status.value,
        "priority": topic.priority,
        "expires_on": topic.expires_on,
        "revision": topic.current_revision,
        "replaces_topic_id": topic.replaces_topic_id,
        "created_at": topic.created_at,
        "updated_at": topic.updated_at,
        "archived_at": topic.archived_at,
    }


def build_topic_list(request: ApiRequest) -> dict[str, Any]:
    include_archived = request.choice("include_archived", ("0", "1")) == "1"
    statuses = None if include_archived else (TopicStatus.ACTIVE, TopicStatus.PAUSED)
    topics = load_topics(request.connection, statuses)
    funnels = count_topic_funnels(request.connection)
    phrase_counts = count_phrases_by_status(request.connection)
    items = []
    for topic in topics:
        item = {
            **_topic_json(topic),
            "funnel": asdict(funnels.get(topic.topic_id, TopicFunnel())),
            "phrases": asdict(phrase_counts.get(topic.topic_id, PhraseStatusCounts())),
        }
        if request.viewer.is_operator:
            item["question"] = load_topic_revision(request.connection, topic.topic_id, topic.current_revision).question
        items.append(item)
    return {"items": items, "question_included": request.viewer.is_operator}


def build_topic_detail(request: ApiRequest) -> dict[str, Any]:
    reference = request.path_parameter or ""
    connection = request.connection
    topic = (
        load_topic(connection, reference)
        if reference.startswith("tpc_")
        else load_unarchived_topic_by_key(connection, reference)
    )
    if topic is None:
        raise not_found("no such topic (an archived topic is named by its topic id)")
    is_operator = request.viewer.is_operator
    revisions = load_topic_revisions(connection, topic.topic_id)
    current = next(revision for revision in revisions if revision.revision == topic.current_revision)
    phrases = load_topic_queries(connection, topic.topic_id)
    source_titles = load_paper_titles(connection, (phrase.suggested_from_paper_id for phrase in phrases))
    fusion_fit = load_fusion_fit(connection, topic.topic_id)
    topic_json: dict[str, Any] = {
        **_topic_json(topic),
        "arxiv_categories": list(current.arxiv_categories),
        "funnel": asdict(count_topic_funnels(connection).get(topic.topic_id, TopicFunnel())),
        "phrase_notice": describe_where_text_goes(request.app_config),
        "question_reaches_hosted_model": bool(roles_on_hosted_models(request.app_config)),
        "phrases": [
            {
                "query_id": phrase.query_id,
                "phrase": phrase.phrase,
                "origin": phrase.origin,
                "status": phrase.status.value,
                "suggestion_reason": phrase.suggestion_reason,
                "suggested_from_paper_id": phrase.suggested_from_paper_id,
                "suggested_from_title": source_titles.get(phrase.suggested_from_paper_id or ""),
                "created_at": phrase.created_at,
                "decided_at": phrase.decided_at,
                "decided_by": phrase.decided_by,
            }
            for phrase in phrases
        ],
        "revisions": [
            {
                "revision": revision.revision,
                "arxiv_categories": list(revision.arxiv_categories),
                "created_at": revision.created_at,
                "created_by": revision.created_by,
                **(
                    {
                        "question": revision.question,
                        "relevance_sha256": revision.relevance_sha256,
                        "change_note": revision.change_note,
                    }
                    if is_operator
                    else {}
                ),
            }
            for revision in reversed(revisions)
        ],
        "coverage": [asdict(route) for route in load_discovery_coverage(connection, (topic.topic_id,))],
        "fusion_fit": None if fusion_fit is None else asdict(fusion_fit),
        "triage": describe_topic_triage(connection, topic.topic_id),
        "private_fields_included": is_operator,
    }
    if is_operator:
        topic_json["question"] = current.question
        topic_json["example_papers"] = list(load_topic_example_paper_identifiers(connection, topic.topic_id))
        topic_json["zotero_collections"] = list(current.zotero_collections)
        topic_json["csl_json_files"] = list(current.csl_json_files)
    return topic_json
