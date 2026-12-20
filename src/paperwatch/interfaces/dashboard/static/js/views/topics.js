// Topics: one card per topic with its status, priority, funnel and search coverage; the operator can add a topic.

import { getJson, query } from "../api.js";
import { code, el, emptyState, h, pageLink, renderIfChanged, section, statusBadge } from "../dom.js";
import { formatCount, formatDate, formatDayTime, formatNumber, plural } from "../format.js";
import { showControls, showPrivate } from "../page.js";
import { buildAddTopicForm } from "./topic_forms.js";

const MAXIMUM_DETAILED_TOPICS = 30;
const TOPIC_STATES = { active: ["good", "active"], paused: ["warning", "paused"], archived: ["idle", "archived"] };
const TOPIC_FUNNEL = [
  ["scored_candidates", "scored"],
  ["triaged", "rated"],
  ["shortlisted", "short-listed"],
  ["promoted_papers", "promoted for it"],
  ["noted_papers", "noted, not read"],
  ["assessed_reviews", "readings assessed"],
  ["reported_papers", "reported"],
];

export function topicBadge(status) {
  const [kind, word] = TOPIC_STATES[status] || ["idle", status];
  return statusBadge(kind, word);
}

export function topicFunnel(funnel) {
  const row = el("ol", "funnel compact");
  for (const [key, label] of TOPIC_FUNNEL) {
    const value = funnel ? funnel[key] : null;
    if (value === null || value === undefined) continue;
    if (key === "noted_papers" && !value) continue; // shown only for a topic that has noted papers
    row.append(
      h("li", "funnel-step", [el("span", "funnel-value", formatCount(value)), el("span", "funnel-label", label)]),
    );
  }
  return row;
}

export function createTopicsView() {
  const element = el("div", "view topics");
  element.append(el("h1", "", "Topics"));
  const toolbar = el("div", "toolbar");
  const archivedBox = el("input");
  archivedBox.type = "checkbox";
  archivedBox.id = "show-archived";
  const archivedLabel = el("label", "checkbox-label", "Show archived topics");
  archivedLabel.htmlFor = archivedBox.id;
  toolbar.append(h("div", "field checkbox", [archivedBox, archivedLabel]));
  const cardsRegion = el("div", "topic-cards");
  const addRegion = el("div");
  element.append(toolbar, cardsRegion, addRegion);
  let addFormShownFor = null;

  async function refresh() {
    const answer = await getJson(`topics${query({ include_archived: archivedBox.checked ? 1 : "" })}`);
    const details = await Promise.all(
      answer.items
        .slice(0, MAXIMUM_DETAILED_TOPICS)
        .map((topic) => getJson(`topics/${encodeURIComponent(topic.topic_id)}`).catch(() => null)),
    );
    const coverageById = {};
    for (const detail of details) if (detail) coverageById[detail.topic_id] = detail.coverage || [];
    const privateShown = showPrivate();
    renderIfChanged(cardsRegion, [answer.items, coverageById, privateShown], () =>
      renderCards(answer.items, coverageById, privateShown),
    );
    const controls = showControls();
    if (addFormShownFor !== controls) {
      addFormShownFor = controls;
      const panel = section("Add a topic", "panel");
      if (controls) {
        panel.append(el("p", "subtle", "The topic is searched and ranked from the next collect run."));
        panel.append(buildAddTopicForm());
      } else {
        panel.append(
          h("p", "subtle", [
            "Add a topic with ",
            code('paperwatch topic add KEY --question "..." --phrase "..."'),
            ", or sign in here as the operator.",
          ]),
        );
      }
      addRegion.replaceChildren(panel);
    }
  }

  archivedBox.addEventListener("change", () => {
    refresh().catch(() => {});
  });
  return { title: "Topics", refreshMs: 60000, element, refresh };
}

function coverageSummary(coverage) {
  if (!coverage.length) return el("p", "subtle", "Not searched yet.");
  const counts = { ran: 0, idle: 0, blocked: 0, off: 0 };
  let lastRun = null;
  let newRecords = 0;
  for (const entry of coverage) {
    counts[entry.outcome] = (counts[entry.outcome] || 0) + 1;
    if (entry.last_run_at && (!lastRun || entry.last_run_at > lastRun)) lastRun = entry.last_run_at;
    newRecords += entry.new_records || 0;
  }
  const parts = [`${plural(coverage.length, "search", "searches")}`];
  if (counts.blocked) parts.push(`${formatCount(counts.blocked)} blocked`);
  if (counts.off) parts.push(`${formatCount(counts.off)} off`);
  parts.push(`${formatCount(newRecords)} new at their last run`);
  if (lastRun) parts.push(`last ${formatDayTime(lastRun)}`);
  const line = el("p", "subtle", parts.join(" · "));
  if (counts.blocked) line.prepend(statusBadge("warning", "check coverage"), " ");
  return line;
}

function renderCards(topics, coverageById, privateShown) {
  if (!topics.length) {
    return [
      emptyState(
        "No topics yet. A topic is what you want to read about: a question, some search phrases, and example papers.",
        showControls()
          ? "Add one with the form below."
          : h("span", "", ["Add one with ", code("paperwatch topic add"), "."]),
      ),
    ];
  }
  return topics.map((topic) => {
    const card = el("article", `topic-card status-${topic.status}`);
    const title = pageLink(topic.topic_key, `topics/${topic.topic_key}`);
    if (topic.status === "archived") title.href = `#/topics/${encodeURIComponent(topic.topic_id)}`;
    title.dataset.focusKey = `topic-${topic.topic_id}`;
    card.append(h("h2", "topic-card-title", [title]));
    const meta = [
      topicBadge(topic.status),
      el("span", "subtle", ` priority ${formatNumber(topic.priority)} · revision ${topic.revision}`),
    ];
    if (topic.expires_on) meta.push(el("span", "subtle", ` · ends ${formatDate(topic.expires_on)}`));
    card.append(h("p", "topic-meta", meta));
    if (privateShown && typeof topic.question === "string")
      card.append(el("p", "private-text question", topic.question));
    card.append(topicFunnel(topic.funnel));
    const phrases = topic.phrases || {};
    const phraseLine = el("p", "subtle", `${plural(phrases.approved || 0, "approved phrase")}`);
    if (phrases.proposed) {
      phraseLine.append(" · ");
      phraseLine.append(
        pageLink(`${plural(phrases.proposed, "suggested phrase")} to decide`, `topics/${topic.topic_key}`, "attention"),
      );
    }
    card.append(phraseLine);
    const funnel = topic.funnel || {};
    const verdicts =
      (funnel.relevant_verdicts || 0) + (funnel.not_relevant_verdicts || 0) + (funnel.seed_verdicts || 0);
    if (verdicts) {
      card.append(
        el(
          "p",
          "subtle",
          `feedback: ${formatCount(funnel.relevant_verdicts)} relevant, ${formatCount(funnel.not_relevant_verdicts)} not, ${formatCount(funnel.seed_verdicts)} examples`,
        ),
      );
    }
    card.append(coverageSummary(coverageById[topic.topic_id] || []));
    return card;
  });
}
