// One paper: why it was found and chosen (routes, each signal as a small bar, the abstract rating per topic and, for
// the operator, the model's reason), why it was noted instead of read, the review with its evidence passages, the
// topic assessments, comparisons, and for the operator feedback and "read next".

import { ApiError, getJson, query } from "../api.js";
import { ratingMarks, signalBar } from "../charts.js";
import {
  button,
  el,
  emptyState,
  externalLink,
  facts,
  h,
  pageLink,
  renderIfChanged,
  section,
  statusBadge,
  table,
} from "../dom.js";
import { formatDate, formatDayTime, formatNumber, formatPercent, routeLabel, words } from "../format.js";
import { showControls, showPrivate } from "../page.js";
import { statusLine, submitRequest } from "../writes.js";
import { statusWord } from "./papers.js";

const SIGNAL_WORDS = {
  question_similarity: "similar to the topic's question",
  seed_similarity: "similar to the example papers",
  phrase_match_fraction: "search phrases in the text",
  lexical_relevance: "words of the topic",
  feedback_similarity: "similar to papers marked relevant",
  discovery_evidence: "how it was found",
  citation_prior: "citations",
};
const PROMOTION_WORDS = {
  new_release: "a new release, in the share of reading slots kept for new papers",
  topic_share: "among the best of its topic, in the topic's share of reading slots",
  spare_slot: "in a reading slot that no topic needed",
  near_cutoff: "one of the best papers below the day's cutoff, read to see what the cutoff misses",
  direct: "asked for directly",
  reference: "a reference another reading pointed to",
};
const RATING_WORDS = {
  question_fit: "fits the question",
  method_fit: "fits the method",
  evidence_strength: "strength of evidence",
  relative_value: "value next to other papers",
};
const INCLUSION_WORDS = { top: "top of the ranking", new_release: "new release", exploration: "exploration sample" };
const VERDICTS = [
  ["relevant", "Relevant"],
  ["not_relevant", "Not relevant"],
  ["seed", "Use as example paper"],
];

export function createPaperView(route) {
  const element = el("div", "view paper");
  const paperId = route.param;
  let reviewId = route.params.get("review_id") || "";
  const headerRegion = el("div", "paper-header");
  const controlsRegion = el("div");
  const foundRegion = el("div");
  const chosenRegion = el("div");
  const reviewRegion = el("div");
  const restRegion = el("div");
  element.append(headerRegion, controlsRegion, foundRegion, chosenRegion, reviewRegion, restRegion);
  let controlsFor = null;

  async function refresh() {
    let detail;
    try {
      detail = await getJson(`papers/${encodeURIComponent(paperId)}${query({ review_id: reviewId })}`);
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        renderIfChanged(headerRegion, "missing", () => [
          el("h1", "", "No such paper"),
          emptyState(
            "This paper is not in the catalog (it may have been removed by retention).",
            pageLink("Back to the papers", "papers"),
          ),
        ]);
        return;
      }
      throw error;
    }
    const privateShown = showPrivate();
    renderIfChanged(
      headerRegion,
      detail.paper
        ? [
            detail.paper,
            detail.links,
            detail.withdrawal,
            detail.possible_matches,
            detail.exclusion,
            detail.note,
            privateShown,
          ]
        : null,
      () => renderHeader(detail),
    );
    // The controls hold form input: build them once per paper and visibility, never on a poll.
    const controlsKey = `${paperId}:${showControls()}:${privateShown}:${detail.scores.map((score) => score.topic_key).join(",")}`;
    if (controlsFor !== controlsKey) {
      controlsFor = controlsKey;
      controlsRegion.replaceChildren(...(showControls() ? [renderControls(detail)] : []));
    }
    renderIfChanged(
      foundRegion,
      [detail.discoveries, detail.editions, detail.citation_counts, detail.report_appearances],
      () => renderFound(detail),
    );
    renderIfChanged(chosenRegion, [detail.scores, detail.triage, detail.promotion, privateShown], () =>
      renderChosen(detail),
    );
    renderIfChanged(reviewRegion, [detail.review, detail.reviews, privateShown], () =>
      renderReview(detail, (nextReviewId) => {
        reviewId = nextReviewId;
        refresh().catch(() => {});
      }),
    );
    renderIfChanged(restRegion, [detail.feedback, detail.jobs, detail.source_texts, privateShown], () =>
      renderRest(detail),
    );
  }

  return { title: "Paper", refreshMs: 60000, element, refresh };
}

// ---- header -------------------------------------------------------------------------------------------------------

function renderHeader(detail) {
  const paper = detail.paper;
  const nodes = [el("h1", "paper-title", paper.title)];
  if (paper.authors && paper.authors.length) {
    const shown = paper.authors.slice(0, 12).join(", ");
    nodes.push(
      el("p", "authors", paper.authors.length > 12 ? `${shown}, and ${paper.authors.length - 12} more` : shown),
    );
  }
  const links = [];
  if (detail.links.arxiv) links.push(externalLink("arXiv", detail.links.arxiv));
  if (detail.links.doi) links.push(externalLink("DOI", detail.links.doi));
  nodes.push(
    facts([
      ["Status", statusWord(paper.status)],
      ["Published", formatDate(paper.first_published_date)],
      ["Latest revision", paper.latest_revision_date ? formatDate(paper.latest_revision_date) : null],
      ["Work type", paper.work_type ? words(paper.work_type) : null],
      ["Language", paper.language],
      ["Links", links.length ? links.flatMap((link, index) => (index ? [" · ", link] : [link])) : null],
      ["Paper id", paper.paper_id],
    ]),
  );
  if (detail.note) nodes.push(renderNote(detail.note));
  if (detail.withdrawal) {
    nodes.push(
      h("p", "notice", [
        statusBadge("critical", "Withdrawn"),
        ` ${words(detail.withdrawal.notice_kind)}, reported by ${detail.withdrawal.reported_by_route} on ${formatDayTime(detail.withdrawal.detected_at)}.`,
      ]),
    );
  }
  if (detail.exclusion) {
    const reason = detail.exclusion.reason ? ` ${detail.exclusion.reason}` : "";
    const kind =
      detail.exclusion.kind === "possible_copy"
        ? "it may be a copy of another paper"
        : "its work type or language is not admitted";
    const notice = h("p", "notice", [
      statusBadge("warning", "Kept out of promotion"),
      ` ${kind}.${showPrivate() ? reason : ""}`,
    ]);
    if (detail.exclusion.related_paper_id)
      notice.append(" ", pageLink("the other paper", `papers/${detail.exclusion.related_paper_id}`));
    nodes.push(notice);
  }
  if (detail.possible_matches && detail.possible_matches.length) {
    const list = el("ul", "plain-list");
    for (const match of detail.possible_matches) {
      list.append(
        h("li", "", [
          pageLink(match.other_paper_id, `papers/${match.other_paper_id}`),
          ` ${words(match.match_reason)} (${words(match.resolution)})`,
        ]),
      );
    }
    nodes.push(h("div", "notice", [el("p", "", "This may be the same work as:"), list]));
  }
  if (paper.abstract) {
    const details = el("details", "abstract");
    details.append(el("summary", "", "Abstract"), el("p", "", paper.abstract));
    nodes.push(details);
  }
  return nodes;
}

// Noted, not read: why, where it ranked, and what brings it back.
function renderNote(note) {
  const box = el("div", "notice note-notice");
  // reason_text is the server's sentence, the same one `paperwatch explain` and the report use.
  box.append(
    h("p", "", [
      statusBadge("warning", "Noted, not read"),
      ` ${formatDayTime(note.noted_at)}: ${note.reason_text || words(note.note_reason)}. A model never reads a paper from its title alone.`,
    ]),
  );
  const ranked = [];
  if (note.topic_key) ranked.push(`for ${note.topic_key}`);
  if (note.rank_in_topic) ranked.push(`at rank ${note.rank_in_topic}${note.pool_size ? ` of ${note.pool_size}` : ""}`);
  if (note.triage_rating !== null && note.triage_rating !== undefined)
    ranked.push(`rated ${note.triage_rating} of 4 from its title`);
  if (ranked.length)
    box.append(
      el("p", "", `It ranked ${ranked.join(", ")}. Its reading slot went to the next paper that could be read.`),
    );
  box.append(
    el(
      "p",
      "",
      note.still_without_text
        ? "It returns to the ranking pool as an ordinary candidate when an abstract or a readable full text arrives."
        : "An abstract or a readable text has arrived since: it is back in the ranking pool as an ordinary candidate.",
    ),
  );
  return box;
}

// ---- operator controls ----------------------------------------------------------------------------------------------

function renderControls(detail) {
  const panel = section("Your feedback", "panel controls-panel");
  const topics = detail.scores.map((score) => score.topic_key).filter(Boolean);
  const form = el("form", "inline-form");
  const topicSelect = el("select");
  topicSelect.id = "feedback-topic";
  const anyOption = el("option", "", "every topic it was scored for");
  anyOption.value = "";
  topicSelect.append(anyOption);
  for (const topic of topics) {
    const option = el("option", "", topic);
    option.value = topic;
    topicSelect.append(option);
  }
  const topicLabel = el("label", "", "Topic");
  topicLabel.htmlFor = topicSelect.id;
  const note = el("input");
  note.id = "feedback-note";
  note.maxLength = 500;
  note.placeholder = "optional note (private)";
  const noteLabel = el("label", "", "Note");
  noteLabel.htmlFor = note.id;
  form.append(h("div", "field", [topicLabel, topicSelect]));
  if (showPrivate()) form.append(h("div", "field", [noteLabel, note]));
  const status = statusLine();
  const buttons = [];
  for (const [verdict, label] of VERDICTS) {
    const verdictButton = button(label, () => {
      const payload = { paper_id: detail.paper.paper_id, verdict };
      if (topicSelect.value) payload.topic_key = topicSelect.value;
      if (note.value.trim()) payload.note = note.value.trim();
      submitRequest("paper_feedback", payload, status, [...buttons, topicSelect, note], () => {
        note.value = "";
      });
    });
    buttons.push(verdictButton);
  }
  const readNext = button("Read next", () => {
    submitRequest("paper_read_next", { paper_id: detail.paper.paper_id }, status, [...buttons, topicSelect, note]);
  });
  if (detail.paper.status !== "complete") buttons.push(readNext);
  form.append(h("div", "field actions", buttons));
  form.addEventListener("submit", (event) => event.preventDefault());
  panel.append(form);
  panel.append(
    el(
      "p",
      "subtle",
      "“Use as example paper” also adds it to the topic's example papers. Read next puts its reading before all other work.",
    ),
  );
  panel.append(status);
  return panel;
}

// ---- why it was found -------------------------------------------------------------------------------------------------

function renderFound(detail) {
  const panel = section("How it was found", "panel");
  if (detail.discoveries.length) {
    panel.append(
      table(
        [
          ["Route", ""],
          ["When", "nowrap"],
          ["Announced as", ""],
          ["Rank at the source", "num"],
        ],
        detail.discoveries.map((discovery) => [
          routeLabel(discovery.route),
          formatDayTime(discovery.discovered_at),
          discovery.announcement_kind ? words(discovery.announcement_kind) : "—",
          discovery.reported_rank === null ? "—" : String(discovery.reported_rank),
        ]),
        "Discoveries",
      ),
    );
  } else {
    panel.append(el("p", "subtle", "No discovery is recorded (an example paper or a reference)."));
  }
  if (detail.editions.length > 1) {
    panel.append(el("h3", "", "Editions"));
    const list = el("ul", "plain-list");
    for (const edition of detail.editions) {
      list.append(
        el(
          "li",
          "",
          `${edition.version_label || edition.edition_key}: ${formatDate(edition.published_date)}, first seen ${formatDayTime(edition.first_seen_at)} by ${edition.first_seen_route}`,
        ),
      );
    }
    panel.append(list);
  }
  if (detail.citation_counts.length) {
    panel.append(
      el(
        "p",
        "subtle",
        `Citations: ${detail.citation_counts.map((count) => `${count.citation_count} (${count.counted_by})`).join(", ")}.`,
      ),
    );
  }
  if (detail.report_appearances.length) {
    const appearances = el("p", "subtle", "In the reports of ");
    detail.report_appearances.forEach((appearance, index) => {
      if (index) appearances.append(", ");
      appearances.append(
        pageLink(`${formatDate(appearance.report_date)} (#${appearance.rank})`, `reports/${appearance.report_date}`),
      );
    });
    panel.append(appearances);
  }
  return [panel];
}

// ---- why it was chosen ------------------------------------------------------------------------------------------------

function renderChosen(detail) {
  const panel = section("Why it was chosen", "panel");
  const promotion = detail.promotion;
  if (promotion) {
    const explanation = promotion.explanation || {};
    const sentence = `Promoted ${formatDayTime(promotion.promoted_at)} for ${promotion.topic_key || promotion.best_topic_key || "a topic"}: ${PROMOTION_WORDS[promotion.promotion_reason] || words(promotion.promotion_reason)}.`;
    panel.append(el("p", "lead", sentence));
    panel.append(
      facts([
        [
          "Rank in its topic",
          explanation.rank_in_topic ? `${explanation.rank_in_topic} of ${explanation.pool_size}` : null,
        ],
        ["Screening score", formatNumber(promotion.screening_score, 3)],
        ["Fusion", explanation.fusion_note || words(promotion.fusion)],
        [
          "Overlap with papers already taken",
          explanation.redundancy === undefined || explanation.redundancy === null
            ? null
            : formatPercent(explanation.redundancy),
        ],
      ]),
    );
  } else {
    panel.append(el("p", "subtle", "Not promoted to a reading (yet): its scores did not reach a reading slot."));
  }
  const triage = Array.isArray(detail.triage) ? detail.triage : [];
  if (triage.length) {
    panel.append(el("h3", "", "Abstract rating"));
    const withReason = showPrivate() && triage.some((entry) => entry.reason);
    const columns = [
      ["Topic", "ident"],
      ["Rating", "nowrap"],
      ["Short list", ""],
      ["Rated", "nowrap"],
    ];
    if (withReason) columns.push(["The model's reason (private)", ""]);
    panel.append(
      table(
        columns,
        triage.map((entry) => {
          let rating = "not rated yet";
          if (entry.rating !== null && entry.rating !== undefined) {
            rating = entry.current
              ? ratingMarks(entry.rating)
              : h("span", "", [ratingMarks(entry.rating), " stale: the topic or the prompt changed"]);
          }
          const row = [
            entry.topic_key,
            rating,
            entry.shortlisted
              ? `on it (${INCLUSION_WORDS[entry.inclusion] || words(entry.inclusion)}, rank ${entry.fused_rank})`
              : "not on it",
            entry.rated_at ? formatDayTime(entry.rated_at) : "—",
          ];
          if (withReason) row.push(entry.reason ? el("span", "private-text", entry.reason) : "");
          return row;
        }),
        "Abstract ratings",
      ),
    );
    if (!showPrivate() && showControls())
      panel.append(el("p", "subtle", "The model's reasons are hidden with the private text."));
  }
  if (!detail.scores.length) {
    panel.append(el("p", "subtle", "No topic has scored this paper."));
    return [panel];
  }
  for (const score of detail.scores) {
    const block = el("div", "score-block");
    block.append(
      el("h3", "", `${score.topic_key}${score.topic_status !== "active" ? ` (${words(score.topic_status)})` : ""}`),
    );
    block.append(
      facts([
        ["Fused score", formatNumber(score.fused_score, 3)],
        ["Raw score", formatNumber(score.raw_score, 3)],
        [
          "Matched phrases",
          score.matched_phrases && score.matched_phrases.length ? score.matched_phrases.join(", ") : null,
        ],
        ["Read from", score.title_only ? "the title only" : null],
      ]),
    );
    if (score.title_only && score.title_only_comparison) block.append(el("p", "subtle", score.title_only_comparison));
    const rows = [];
    for (const [name, value] of Object.entries(score.signals || {})) {
      rows.push([SIGNAL_WORDS[name] || words(name), signalBar(value, words(name))]);
    }
    block.append(
      table(
        [
          ["Signal", ""],
          ["Value (0 to 1)", "signal-cell"],
        ],
        rows,
        `Signals for ${score.topic_key}`,
      ),
    );
    panel.append(block);
  }
  return [panel];
}

// ---- review -------------------------------------------------------------------------------------------------------

function passageButtons(ids) {
  const wrapper = el("span", "passage-refs");
  for (const reference of ids || []) {
    const id =
      typeof reference === "string"
        ? reference
        : reference && typeof reference.passage_id === "string"
          ? reference.passage_id
          : null;
    if (!id) continue;
    const referenceButton = button(
      id,
      () => {
        const target = document.getElementById(`passage-${id}`);
        if (target) {
          target.scrollIntoView({ block: "center" });
          target.focus({ preventScroll: true });
        }
      },
      "passage-ref",
    );
    referenceButton.setAttribute("aria-label", `evidence passage ${id}`);
    wrapper.append(referenceButton);
  }
  return wrapper;
}

function statementItem(label, statementObject) {
  if (!statementObject) return null;
  const text =
    typeof statementObject === "string" ? statementObject : statementObject.statement || statementObject.claim;
  if (!text) return null;
  const ids =
    statementObject.supporting_passage_ids ||
    (statementObject.passage_id ? [statementObject.passage_id] : statementObject.evidence);
  const node = el("div", "statement");
  if (label) node.append(el("h4", "", label));
  node.append(h("p", "", [text, " ", passageButtons(Array.isArray(ids) ? ids : [])]));
  if (statementObject.conditions) node.append(el("p", "subtle", `Conditions: ${statementObject.conditions}`));
  if (statementObject.evidence_status && statementObject.evidence_status !== "supported")
    node.append(el("p", "subtle", `Evidence: ${words(statementObject.evidence_status)}`));
  return node;
}

function listOfStatements(label, items) {
  if (!items || !items.length) return null;
  const wrapper = el("div", "statement-list");
  wrapper.append(el("h4", "", label));
  for (const item of items)
    wrapper.append(statementItem(null, item) || el("p", "", typeof item === "string" ? item : ""));
  return wrapper;
}

function renderReview(detail, chooseReview) {
  const panel = section("Review", "panel");
  const review = detail.review;
  if (!review) {
    panel.append(emptyState("Not read yet.", detail.paper.status === "queued" ? "Its reading is queued." : null));
    return [panel];
  }
  if (detail.reviews.length > 1) {
    const choose = el("select");
    choose.id = "review-choice";
    for (const summary of detail.reviews) {
      const option = el(
        "option",
        "",
        `${formatDayTime(summary.completed_at)} · ${words(summary.coverage)} · ${words(summary.reading_generation)}`,
      );
      option.value = summary.review_id;
      choose.append(option);
    }
    choose.value = review.review_id;
    choose.addEventListener("change", () => chooseReview(choose.value));
    const label = el("label", "", "Reading");
    label.htmlFor = choose.id;
    panel.append(h("div", "field inline", [label, choose]));
  }
  panel.append(
    el(
      "p",
      "subtle",
      `${words(review.coverage)} · ${review.model_identity || "model"} · ${formatDayTime(review.completed_at)}`,
    ),
  );
  const content = review.content || {};
  if (content.one_sentence_summary) panel.append(el("p", "lead", content.one_sentence_summary));
  if (content.insufficient_evidence)
    panel.append(
      h("p", "notice", [
        statusBadge("warning", "Thin evidence"),
        " The reviewer found too little in the text to judge it well.",
      ]),
    );
  for (const node of [
    statementItem("Research question", content.research_question),
    statementItem("Method", content.method),
    statementItem("Evaluation", content.evaluation_setting),
    listOfStatements("Results", content.results),
    listOfStatements("Limitations", content.limitations),
    listOfStatements("Assumptions", content.assumptions),
    listOfStatements("The reviewer's own inferences", content.reviewer_inferences),
    listOfStatements("Ambiguous passages", content.ambiguous_passages),
  ]) {
    if (node) panel.append(node);
  }
  const passages = review.evidence_passages || [];
  if (passages.length) {
    const details = el("details", "passages");
    details.append(el("summary", "", `Evidence passages (${passages.length})`));
    const list = el("ol", "passage-list");
    for (const passage of passages) {
      const item = el("li", "passage");
      item.id = `passage-${passage.passage_id}`;
      item.tabIndex = -1;
      const where = [passage.section_title, passage.page_number ? `page ${passage.page_number}` : null]
        .filter(Boolean)
        .join(", ");
      item.append(
        el("span", "passage-id", passage.passage_id),
        el("span", "subtle", where ? ` ${where}` : ""),
        el("p", "", passage.passage_text),
      );
      list.append(item);
    }
    details.append(list);
    details.open = true;
    panel.append(details);
  }
  const nodes = [panel];
  nodes.push(renderAssessments(review.topic_assessments || []));
  if ((review.comparisons || []).length) nodes.push(renderComparisons(review.comparisons));
  return nodes;
}

// The rating that counted in the score (`scoring.applied_ratings`), and where the model proposed another, why. The
// words are those of the Markdown reading note (rendering/notes.py).
export function countedRating(name, rating, scoring) {
  const proposed = rating ? rating.rating : null;
  const applied = scoring ? scoring.applied_ratings : null;
  if (!applied) return { value: proposed, remark: "" };
  if (!Object.hasOwn(applied, name)) return { value: null, remark: "comparison unavailable" };
  const value = applied[name];
  const asked = scoring.proposed_ratings ? scoring.proposed_ratings[name] : proposed;
  const differs = asked !== undefined && asked !== null && asked !== value;
  return { value, remark: differs ? `proposed ${asked}; capped at 1 for an abstract-only review` : "" };
}

function renderAssessments(assessments) {
  const panel = section("Topic assessments", "panel");
  if (!assessments.length) {
    panel.append(el("p", "subtle", "No topic assessed this reading."));
    return panel;
  }
  for (const assessment of assessments) {
    const block = el("div", "assessment");
    block.append(
      el(
        "h3",
        "",
        `${assessment.topic_key}: reading priority ${assessment.topic_score}${assessment.reassessment ? " (reassessed)" : ""}`,
      ),
    );
    const ratings = (assessment.content && assessment.content.ratings) || {};
    const rows = [];
    const scoring = assessment.content ? assessment.content.scoring : null;
    for (const [name, rating] of Object.entries(ratings)) {
      const counted = countedRating(name, rating, scoring);
      const value = h("span", "", [ratingMarks(counted.value), counted.remark ? ` (${counted.remark})` : ""]);
      const row = [RATING_WORDS[name] || words(name), value];
      row.push(showPrivate() && rating && rating.explanation ? rating.explanation : "");
      rows.push(row);
    }
    block.append(
      table(
        [
          ["Rating", ""],
          ["Value", ""],
          [showPrivate() ? "Why" : "", ""],
        ],
        rows,
        `Ratings for ${assessment.topic_key}`,
      ),
    );
    if (showPrivate() && assessment.content && assessment.content.rationale)
      block.append(el("p", "private-text", assessment.content.rationale));
    panel.append(block);
  }
  return panel;
}

function renderComparisons(comparisons) {
  const panel = section("Compared with", "panel");
  for (const comparison of comparisons) {
    const block = el("div", "comparison");
    block.append(
      h("h3", "", [
        pageLink(comparison.other_title || comparison.other_paper_id, `papers/${comparison.other_paper_id}`),
        el("span", "subtle", ` · ${comparison.topic_key}`),
      ]),
    );
    const content = comparison.content || {};
    if (content.conditions_comparability)
      block.append(el("p", "subtle", `Conditions: ${words(content.conditions_comparability)}`));
    const conclusion = content.reader_conclusion;
    if (conclusion && conclusion.statement) block.append(el("p", "", conclusion.statement));
    const agreements = (content.agreements || []).map((item) => item.statement).filter(Boolean);
    const differences = (content.differences || []).map((item) => item.statement).filter(Boolean);
    if (agreements.length) block.append(listBlock("Agree on", agreements));
    if (differences.length) block.append(listBlock("Differ on", differences));
    panel.append(block);
  }
  return panel;
}

function listBlock(label, texts) {
  const wrapper = el("div");
  wrapper.append(el("h4", "", label));
  const list = el("ul", "");
  for (const text of texts) list.append(el("li", "", text));
  wrapper.append(list);
  return wrapper;
}

// ---- feedback, jobs, text -----------------------------------------------------------------------------------------------

function renderRest(detail) {
  const nodes = [];
  const panel = section("Feedback", "panel");
  if (detail.feedback.length) {
    panel.append(
      table(
        [
          ["Verdict", ""],
          ["Topic", ""],
          ["By", ""],
          ["When", "nowrap"],
          [showPrivate() ? "Note" : "", ""],
        ],
        detail.feedback.map((entry) => [
          words(entry.verdict),
          entry.topic_key || "every topic",
          entry.given_by,
          formatDayTime(entry.given_at),
          showPrivate() && entry.note ? entry.note : "",
        ]),
        "Feedback",
      ),
    );
  } else {
    panel.append(
      el("p", "subtle", showControls() ? "No feedback yet: the buttons above mark it." : "No feedback yet."),
    );
  }
  nodes.push(panel);
  const work = section("Work on this paper", "panel");
  if (detail.source_texts.length) {
    work.append(
      table(
        [
          ["Text", ""],
          ["Extraction", ""],
          ["Characters", "num"],
          ["Attempts", "num"],
          ["Last error", ""],
        ],
        detail.source_texts.map((text) => [
          `${words(text.acquisition_status)}${text.text_route ? ` (${text.text_route})` : ""}`,
          words(text.extraction_status),
          text.extracted_text_characters === null ? "—" : String(text.extracted_text_characters),
          String(text.attempts),
          text.last_error || "",
        ]),
        "Source texts",
      ),
    );
  }
  if (detail.jobs.length) {
    work.append(
      table(
        [
          ["Job", ""],
          ["Status", ""],
          ["Attempts", "num"],
          ["Updated", "nowrap"],
          ["Last error", ""],
        ],
        detail.jobs.map((job) => [
          words(job.kind),
          words(job.status),
          `${job.attempts} of ${job.max_attempts}`,
          formatDayTime(job.updated_at),
          job.last_error || "",
        ]),
        "Jobs",
      ),
    );
  }
  if (!detail.source_texts.length && !detail.jobs.length)
    work.append(el("p", "subtle", "No job and no source text for this paper."));
  nodes.push(work);
  return nodes;
}
