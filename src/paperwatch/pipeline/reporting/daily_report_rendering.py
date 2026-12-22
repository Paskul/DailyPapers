"""Render the daily report from the frozen snapshot, the saved reviews, and the synthesis.

| Section                     | Content                                                                              |
| Opening                     | date, cutoff and timezone, counts found/screened/reviewed, selected, backlog,        |
|                             | outages, time since the previous report, and who wrote the overview (or "fallback")  |
| What matters today          | the writer's overview, two or three connected findings, and what to read first,      |
|                             | each with review + passage citations; or the fallback / quiet-day / outage note      |
| Ranked papers               | title, label (new release / older / reference / update), score and coverage, authors, |
|                             | date, summary, the main result and one limitation (from the reading, cited), a       |
|                             | specific reason to read it, note and source                                          |
| Relevant by title, not read | per topic, papers noted instead of read (no abstract or open text): title, year,      |
|                             | type, link, why they ranked (report_title_only_notes.py); only when there are any    |
| Also read                   | the window's readings not ranked: priority, note link, year, topic, paper id, why     |
|                             | not ranked when not simply below the threshold (report_also_read.py); when any       |
| Comparisons and corrections | saved comparisons involving today's papers; withdrawals of earlier recommendations   |

The renderer, never the model, supplies ranks, dates, numeric scores, URLs, and relative note links. Every paper or
model text is escaped (markdown_safety); external links are built only from trusted identifiers; note paths use
internal ids only. Rendering is a pure function of its inputs, so the same snapshot gives the same bytes.
A citation looks like `[#2 · P12 (p. 4, 3.2 Results)](<../papers/<paper>/<review>.md>)`: the ranked entry, the
passage and its section, and the note that quotes that passage under "Evidence passages".
"""

from __future__ import annotations

import json
from typing import Any
from zoneinfo import ZoneInfo

from paperwatch.core.clock import parse_utc_timestamp
from paperwatch.core.plurals import choose_by_count, count_noun
from paperwatch.pipeline.reporting.reading_highlights import limitation, main_result
from paperwatch.pipeline.reporting.report_also_read import render_also_read
from paperwatch.pipeline.reporting.report_comparisons import ComparisonSummary
from paperwatch.pipeline.reporting.report_selection import ENTRY_LABEL_TEXT, EntryLabel, ReportEntry
from paperwatch.pipeline.reporting.report_snapshot import ReportSnapshot
from paperwatch.pipeline.reporting.report_synthesis import SYNTHESIS_BY_MODEL, SYNTHESIS_FALLBACK, ReportSynthesis
from paperwatch.pipeline.reporting.report_title_only_notes import render_title_only_notes
from paperwatch.pipeline.reporting.revision_changes import READ_IN_FULL_CHANGE_KIND
from paperwatch.rendering.note_locations import (
    comparison_note_link_from_sibling_dir,
    paper_note_link_from_sibling_dir,
)
from paperwatch.rendering.notes import (
    SCORE_MEANING_NOTE,
    SelectedReview,
    render_banner_lines,
    render_code_span,
    render_source_links,
)
from paperwatch.rendering.sentence_ends import sentence_terminator
from paperwatch.roles.writer import is_given_up_overview, is_given_up_read_first
from paperwatch.security.markdown_safety import escape_untrusted_inline_text

COVERAGE_TEXT = {
    "full_text": "full text",
    "partial_text": "partial text (partially read)",
    "abstract_only": "abstract only",
}
COMPARABILITY_TEXT = {
    "comparable": "comparable conditions",
    "partially_comparable": "partially comparable conditions",
    "incompatible": "incompatible conditions",
}
HOURS_BEFORE_A_GAP_IS_DISCLOSED = 36


class _ReportContext:
    """Lookups shared by the section renderers."""

    def __init__(
        self,
        snapshot: ReportSnapshot,
        selected_reviews: list[SelectedReview],
        comparisons: list[ComparisonSummary],
        synthesis: ReportSynthesis,
    ) -> None:
        self.snapshot = snapshot
        self.synthesis = synthesis
        self.comparisons = comparisons
        self.selected_review_by_id = {selected.review.review_id: selected for selected in selected_reviews}
        self.entry_by_review_id = {entry.review_id: entry for entry in snapshot.entries}
        self.writer_output: dict[str, Any] = synthesis.writer_output or {}

    def note_link(self, review_id: str) -> str:
        entry = self.entry_by_review_id[review_id]
        return paper_note_link_from_sibling_dir(entry.paper_id, review_id)

    def render_citations(self, evidence: list[dict[str, str]]) -> str:
        rendered = []
        for item in evidence:
            entry = self.entry_by_review_id.get(item["review_id"])
            selected_review = self.selected_review_by_id.get(item["review_id"])
            if entry is None or selected_review is None:
                continue
            passage = selected_review.evidence_passages.get(item["passage_id"])
            location = f" ({escape_untrusted_inline_text(passage.location_label)})" if passage else ""
            rendered.append(
                f"[#{entry.rank} · {render_code_span(item['passage_id'])}{location}]"
                f"(<{self.note_link(item['review_id'])}>)"
            )
        return (" — " + "; ".join(rendered)) if rendered else ""


# What a correction can truthfully say: a paper is marked withdrawn only when its arXiv submission was withdrawn and
# no other version of it stands, and retracted when a publisher's retraction is reported (storage/catalog.py).
CORRECTION_NOTICE_TEXT = {
    "withdrawn": "it was withdrawn by its authors on arXiv, and no other version of it is catalogued",
    "retracted": "it is reported retracted",
}


def render_daily_report(
    snapshot: ReportSnapshot,
    selected_reviews: list[SelectedReview],
    comparisons: list[ComparisonSummary],
    synthesis: ReportSynthesis,
    *,
    banner: str = "",
) -> str:
    context = _ReportContext(snapshot, selected_reviews, comparisons, synthesis)
    report_lines = [f"# Paper report for {snapshot.report_date}", "", *render_banner_lines(banner)]
    report_lines += _render_opening(context)
    report_lines += ["", "## What matters today", ""]
    report_lines += _render_what_matters_today(context)
    report_lines += ["", "## Ranked papers", ""]
    report_lines += _render_ranked_papers(context, selected_reviews)
    report_lines += render_title_only_notes(snapshot.title_only_notes)
    report_lines += render_also_read(snapshot.also_read, snapshot.minimum_reading_priority)
    report_lines += _render_comparisons_and_corrections(context)
    return "\n".join(report_lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------------------------------------
# Opening
# --------------------------------------------------------------------------------------------------------------------


def describe_moment_in_report_timezone(stored_timestamp: str, timezone_name: str) -> str:
    """'2026-11-20 07:00 America/New_York (12:00 UTC)'."""
    moment = parse_utc_timestamp(stored_timestamp)
    local_text = f"{moment.astimezone(ZoneInfo(timezone_name)):%Y-%m-%d %H:%M} {timezone_name}"
    return local_text if timezone_name == "UTC" else f"{local_text} ({moment:%H:%M} UTC)"


def _render_opening(context: _ReportContext) -> list[str]:
    snapshot, statistics = context.snapshot, context.snapshot.statistics
    cutoff_line = f"- Cutoff: {describe_moment_in_report_timezone(snapshot.cutoff_at, snapshot.timezone_name)}"
    # `published_early` means "the cutoff is the moment of publication"; which side of the scheduled cutoff it lies
    # on decides the wording (stored timestamps have one fixed-width form, so they compare as text).
    if snapshot.published_early and snapshot.cutoff_at > snapshot.scheduled_cutoff_at:
        cutoff_line += (
            " · **a one-off run** after the scheduled time; the daily schedule's cutoff is "
            f"{describe_moment_in_report_timezone(snapshot.scheduled_cutoff_at, snapshot.timezone_name)}"
        )
    elif snapshot.published_early:
        cutoff_line += (
            f" · **published early** by the operator; the scheduled cutoff was "
            f"{describe_moment_in_report_timezone(snapshot.scheduled_cutoff_at, snapshot.timezone_name)}"
        )
    opening_lines = [cutoff_line]
    if statistics.previous_report_date is None:
        opening_lines.append("- Previous report: none (this is the first)")
    elif (
        statistics.hours_since_previous_report is not None
        and statistics.hours_since_previous_report > HOURS_BEFORE_A_GAP_IS_DISCLOSED
    ):
        opening_lines.append(
            f"- Previous report: {statistics.previous_report_date}, "
            f"**{statistics.hours_since_previous_report:g} h earlier** (a gap: no report was "
            "published in between)"
        )
    else:
        opening_lines.append(
            f"- Previous report: {statistics.previous_report_date}, "
            f"{statistics.hours_since_previous_report:g} h earlier"
        )
    opening_lines += [
        (
            f"- Since then: {count_noun(statistics.papers_found_in_window, 'paper')} found, {statistics.papers_screened_in_window} "
            f"screened, {count_noun(statistics.reviews_completed_in_window, 'review')} completed · selected today: "
            f"**{len(snapshot.entries)}** (reading priority at least {snapshot.minimum_reading_priority}/100)"
        ),
        _describe_new_releases(snapshot),
        (
            f"- Backlog: {count_noun(statistics.eligible_held_for_later, 'qualifying review')} held for later reports · "
            f"{count_noun(statistics.jobs_queued, 'queued job')} · {statistics.jobs_failed} failed"
        ),
        "- Source outages: "
        + ("; ".join(escape_untrusted_inline_text(line) for line in statistics.source_outages) or "none"),
    ]
    if statistics.model_outage:
        opening_lines.append(f"- Models: {escape_untrusted_inline_text(statistics.model_outage)}")
    if statistics.topics_configured == 0:
        opening_lines.append("- No research topics are configured yet; relevance ratings are unavailable.")
    synthesis = context.synthesis
    if synthesis.synthesis_status == SYNTHESIS_BY_MODEL:
        opening_lines.append(
            f"- Overview and reasons written by the model "
            f"({escape_untrusted_inline_text(synthesis.model_identity)}, prompt "
            f"{synthesis.prompt_version}) from the saved reviews; every claim cites its passages."
        )
    elif synthesis.synthesis_status == SYNTHESIS_FALLBACK:
        opening_lines.append(
            f"- **Fallback report:** the writer was unavailable "
            f"({escape_untrusted_inline_text(synthesis.fallback_reason)}). The selection and order "
            "are the same; entries show the saved summaries and topic rationales."
        )
    opening_lines += ["", f"> {SCORE_MEANING_NOTE}"]
    return opening_lines


def _describe_new_releases(snapshot: ReportSnapshot) -> str:
    """How the window's new releases fared, so a report without any says whether none was read or none was good."""
    statistics = snapshot.statistics
    if statistics.new_releases_reviewed_in_window == 0:
        return "- New releases: none reviewed since then"
    selected_count = statistics.new_releases_selected
    if selected_count is None:  # a snapshot frozen before the count was kept
        selected_count = sum(entry.entry_label == EntryLabel.NEW_RELEASE for entry in snapshot.entries)
    return (
        f"- New releases: {statistics.new_releases_reviewed_in_window} reviewed since then, {selected_count} selected "
        f"(best reading priority {statistics.best_new_release_reading_priority}/100)"
    )


# --------------------------------------------------------------------------------------------------------------------
# What matters today
# --------------------------------------------------------------------------------------------------------------------


def _render_what_matters_today(context: _ReportContext) -> list[str]:
    snapshot, statistics = context.snapshot, context.snapshot.statistics
    if not snapshot.entries:
        if statistics.model_outage or statistics.source_outages:
            return [
                (
                    "No paper qualified for this report. **This is not a quiet day:** see the outages above. "
                    "Queued papers are kept and will be reported once they are read."
                )
            ]
        if statistics.jobs_queued:
            return [
                f"No paper qualified for this report yet; {count_noun(statistics.jobs_queued, 'job')} {choose_by_count(statistics.jobs_queued, 'is', 'are')} still queued."
            ]
        return ["Quiet day: no newly completed review reached the reading-priority floor."]

    first_entry = snapshot.entries[0]
    if context.synthesis.synthesis_status != SYNTHESIS_BY_MODEL:
        first_title = context.selected_review_by_id[first_entry.review_id].paper.title
        return [
            "> Fallback: no overview was written today. The ranked list below is complete.",
            "",
            f"**Read first:** #1 {escape_untrusted_inline_text(first_title)} (the highest reading priority).",
        ]

    writer_output = context.writer_output
    overview = writer_output["overview"]
    if is_given_up_overview(overview):
        section_lines = [
            (
                "> No overview today: the model's overview did not pass the evidence checks. The findings and "
                "reasons below did."
            ),
            "",
        ]
    else:
        section_lines = [
            escape_untrusted_inline_text(overview["statement"]) + context.render_citations(overview["evidence"]),
            "",
        ]
    comparison_ids = {comparison.comparison_id for comparison in context.comparisons}
    for finding in writer_output["connected_findings"]:
        comparison_links = [
            f"[comparison {render_code_span(comparison_id)}](<{comparison_note_link_from_sibling_dir(comparison_id)}>)"
            for comparison_id in finding["comparison_ids"]
            if comparison_id in comparison_ids
        ]
        section_lines.append(
            f"- {escape_untrusted_inline_text(finding['statement'])}"
            + context.render_citations(finding["evidence"])
            + (f" · see {', '.join(comparison_links)}" if comparison_links else "")
        )
    if writer_output["connected_findings"]:
        section_lines.append("")
    read_first = writer_output["read_first"]
    read_first_entry = context.entry_by_review_id[read_first["review_id"]]
    read_first_title = context.selected_review_by_id[read_first["review_id"]].paper.title
    if is_given_up_read_first(read_first):
        section_lines.append(
            f"**Read first:** #{read_first_entry.rank} {escape_untrusted_inline_text(read_first_title)} "
            "(the highest reading priority)."
        )
        return section_lines
    section_lines.append(
        f"**Read first:** #{read_first_entry.rank} {escape_untrusted_inline_text(read_first_title)}"
        f". {escape_untrusted_inline_text(read_first['explanation'])}"
        + context.render_citations(read_first["evidence"])
    )
    return section_lines


# --------------------------------------------------------------------------------------------------------------------
# Ranked papers
# --------------------------------------------------------------------------------------------------------------------


def _render_ranked_papers(context: _ReportContext, selected_reviews: list[SelectedReview]) -> list[str]:
    if not selected_reviews:
        return ["None today."]
    reason_by_review_id = {reason["review_id"]: reason for reason in context.writer_output.get("paper_reasons", [])}
    entry_lines: list[str] = []
    for selected_review in selected_reviews:
        review_id = selected_review.review.review_id
        entry = context.entry_by_review_id[review_id]
        paper_row = selected_review.paper
        score_text = f"{entry.reading_priority}/100" if entry.reading_priority is not None else "not rated"
        authors = escape_untrusted_inline_text(", ".join(json.loads(paper_row.authors_json))) or "authors unknown"
        published = escape_untrusted_inline_text(paper_row.first_published_date) or "date unknown"
        best_topic_key = next(
            (
                assessment.topic_key
                for assessment in selected_review.topic_assessments
                if assessment.topic_id == entry.best_topic_id
            ),
            entry.best_topic_id,
        )
        topic_text = f" · topic {render_code_span(best_topic_key)}" if best_topic_key else ""
        entry_lines += [
            (
                f"### {entry.rank}. {escape_untrusted_inline_text(paper_row.title)} — {score_text} · "
                f"{ENTRY_LABEL_TEXT[EntryLabel(entry.entry_label)]} · "
                f"{COVERAGE_TEXT.get(entry.coverage, entry.coverage)}"
            ),
            "",
            f"{authors} · {published}{topic_text}",
            "",
            f"**Summary.** {escape_untrusted_inline_text(selected_review.review_content.get('one_sentence_summary'))}",
            "",
            *_render_highlights(context, selected_review),
        ]
        writer_reason = reason_by_review_id.get(review_id)
        if writer_reason is not None:
            entry_lines += [
                f"**Why read it.** {escape_untrusted_inline_text(writer_reason['reason_to_read'])}"
                + context.render_citations(writer_reason["evidence"]),
                "",
            ]
        else:
            rationale = next(
                (
                    assessment.rationale
                    for assessment in selected_review.topic_assessments
                    if assessment.topic_id == entry.best_topic_id
                ),
                "",
            )
            entry_lines += [
                (
                    f"**Why read it** (from the saved topic assessment). "
                    f"{escape_untrusted_inline_text(rationale) or 'No rationale was saved.'}"
                ),
                "",
            ]
        if entry.is_update:
            entry_lines += _render_update_lines(context, entry)
        source_links = render_source_links(selected_review.paper_aliases)
        entry_lines += [f"[Reading note](<{context.note_link(review_id)}>) · Source: {source_links}", ""]
    return entry_lines


def _render_highlights(context: _ReportContext, selected_review: SelectedReview) -> list[str]:
    """The reading's main result and one limitation, each with its citations; a missing one is left out."""
    review_id = selected_review.review.review_id

    def cite(passage_ids: tuple[str, ...]) -> str:
        return context.render_citations([{"review_id": review_id, "passage_id": item} for item in passage_ids])

    highlight_lines: list[str] = []
    result = main_result(selected_review.review_content)
    if result is not None:
        text = escape_untrusted_inline_text(result.claim)
        if result.conditions:
            conditions = escape_untrusted_inline_text(result.conditions)
            text += f"{sentence_terminator(result.claim)} Conditions: {conditions}"
        highlight_lines += [f"**Main result.** {text}{cite(result.passage_ids)}", ""]
    found = limitation(selected_review.review_content)
    if found is not None:
        heading = (
            "**Limitation** (inferred by the reviewer, not stated by the authors)."
            if found.inferred_by_reviewer
            else "**Limitation.**"
        )
        highlight_lines += [
            f"{heading} {escape_untrusted_inline_text(found.statement)}{cite(found.passage_ids)}",
            "",
        ]
    return highlight_lines


def _render_update_lines(context: _ReportContext, entry: ReportEntry) -> list[str]:
    raw_changes = "; ".join(change.description for change in entry.revision_changes)
    changes = escape_untrusted_inline_text(raw_changes)
    is_same_version = any(change.change_kind == READ_IN_FULL_CHANGE_KIND for change in entry.revision_changes)
    what_was_read = "read the same version from more text" if is_same_version else "read another version of the paper"
    return [
        (
            f"**Update.** Recommended on {entry.previous_report_date} from "
            f"[the earlier review](<{paper_note_link_from_sibling_dir(entry.paper_id, entry.previous_review_id)}>); "
            "this newer review "
            f"{what_was_read}. What changed: {changes}{sentence_terminator(raw_changes)}"
        ),
        "",
    ]


# --------------------------------------------------------------------------------------------------------------------
# Comparisons and corrections
# --------------------------------------------------------------------------------------------------------------------


def _render_comparisons_and_corrections(context: _ReportContext) -> list[str]:
    comparisons, corrections = context.comparisons, context.snapshot.corrections
    if not comparisons and not corrections:
        return []
    section_lines = ["## Comparisons and corrections", ""]
    if comparisons:
        section_lines += ["### Comparisons", ""]
        for comparison in comparisons:
            paper_labels = []
            for review_id, title in zip(comparison.review_ids, comparison.paper_titles):
                entry = context.entry_by_review_id.get(review_id)
                rank_text = f"#{entry.rank} " if entry is not None else ""
                paper_labels.append(f"{rank_text}**{escape_untrusted_inline_text(title)}**")
            conclusion = (
                "the reviews were insufficient for a conclusion"
                if comparison.insufficient_evidence
                else escape_untrusted_inline_text(comparison.reader_conclusion)
            )
            section_lines.append(
                f"- [Comparison {render_code_span(comparison.comparison_id)}]"
                f"(<{comparison.note_relative_path_from_daily_dir}>) on {render_code_span(comparison.topic_key)}: "
                f"{' vs '.join(paper_labels)} — {COMPARABILITY_TEXT.get(comparison.conditions_comparability, 'unknown')}"
                f". {conclusion}"
            )
        section_lines.append("")
    if corrections:
        section_lines += ["### Corrections", ""]
        for correction in corrections:
            section_lines.append(
                f"- **{escape_untrusted_inline_text(correction.title)}** (recommended on "
                f"{correction.first_reported_on}): {CORRECTION_NOTICE_TEXT.get(correction.notice_kind, 'withdrawn')} "
                f"(noticed {correction.detected_at[:10]}). It is no longer recommended."
            )
        section_lines.append("")
    return section_lines
