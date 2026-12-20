// Reports: the dates on the left, the chosen report on the right; each item links to its paper.

import { ApiError, getJson, query } from "../api.js";
import { button, el, emptyState, facts, h, pageLink, renderIfChanged, section } from "../dom.js";
import { formatDate, formatDayTime, formatTime, plural, words } from "../format.js";

const STATUS_WORDS = { writing: "being written", pending: "waiting to be published", published: "published" };

export function createReportsView(route) {
  const element = el("div", "view reports");
  element.append(el("h1", "", "Reports"));
  const layout = el("div", "split");
  const listPanel = section("Dates", "panel date-panel");
  const listRegion = el("div");
  const moreRegion = el("div");
  listPanel.append(listRegion, moreRegion);
  const reportPanel = el("section", "panel report-detail");
  reportPanel.setAttribute("aria-live", "polite");
  const reportRegion = el("div");
  reportPanel.append(reportRegion);
  layout.append(listPanel, reportPanel);
  element.append(layout);

  const loaded = { items: [], nextCursor: null };
  let chosenDate = route.param || null;

  async function loadMore() {
    const answer = await getJson(`reports${query({ limit: 50, cursor: loaded.nextCursor })}`);
    loaded.items = loaded.items.concat(answer.items);
    loaded.nextCursor = answer.next_cursor;
    renderList();
  }

  function renderList() {
    renderIfChanged(listRegion, [loaded.items, chosenDate], () => {
      if (!loaded.items.length)
        return [emptyState("No reports yet.", "A report appears here after each day's cutoff.")];
      const list = el("ul", "date-list");
      for (const item of loaded.items) {
        const link = pageLink(formatDate(item.report_date), `reports/${item.report_date}`);
        if (item.report_date === chosenDate) link.setAttribute("aria-current", "page");
        link.dataset.focusKey = `report-${item.report_date}`;
        list.append(
          h("li", "", [
            link,
            el(
              "span",
              "subtle",
              ` ${plural(item.item_count, "paper")}${item.status === "published" ? "" : ` · ${STATUS_WORDS[item.status] || item.status}`}`,
            ),
          ]),
        );
      }
      return [list];
    });
    moreRegion.replaceChildren();
    if (loaded.nextCursor) {
      moreRegion.append(
        button("Older reports", () => {
          loadMore().catch(() => {});
        }),
      );
    }
  }

  async function refresh() {
    const answer = await getJson(`reports${query({ limit: Math.min(200, Math.max(50, loaded.items.length)) })}`);
    loaded.items = answer.items;
    loaded.nextCursor = answer.next_cursor;
    if (!chosenDate && loaded.items.length) chosenDate = loaded.items[0].report_date;
    renderList();
    if (!chosenDate) {
      renderIfChanged(reportRegion, null, () => [emptyState("Choose a report on the left once there is one.", null)]);
      return;
    }
    try {
      const report = await getJson(`reports/${encodeURIComponent(chosenDate)}`);
      renderIfChanged(reportRegion, report, renderReport);
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        renderIfChanged(reportRegion, "missing", () => [
          el("p", "empty-state", `There is no report for ${chosenDate}.`),
        ]);
        return;
      }
      throw error;
    }
  }

  return { title: "Reports", refreshMs: 60000, element, refresh };
}

// Which cutoff the report has: "scheduled", "early" (published before the scheduled cutoff) or "one_off" (published
// after it by `report --now`, cut off at that moment). Both off-schedule kinds are stored as published_early.
function cutoffKind(report) {
  if (typeof report.cutoff_kind === "string") return report.cutoff_kind;
  if (!report.published_early) return "scheduled";
  return Date.parse(report.cutoff_at) > Date.parse(report.scheduled_cutoff_at) ? "one_off" : "early";
}

function statement(value) {
  if (!value) return null;
  if (typeof value === "string") return value;
  return typeof value.statement === "string" ? value.statement : null;
}

function renderReport(report) {
  const nodes = [];
  nodes.push(el("h2", "", formatDate(report.report_date, true)));
  nodes.push(
    facts([
      ["Status", STATUS_WORDS[report.status] || report.status],
      ["Published", report.published_at ? formatDayTime(report.published_at) : null],
      ["Early", cutoffKind(report) === "early" ? "yes, before the scheduled cutoff" : null],
      [
        "Off schedule",
        cutoffKind(report) === "one_off"
          ? `a one-off run: cut off at ${formatTime(report.cutoff_at)}; the schedule's cutoff is ${formatTime(report.scheduled_cutoff_at)}`
          : null,
      ],
      ["Summary", report.synthesis_status === "model" ? "written by the model" : words(report.synthesis_status)],
      ["Why no model summary", report.fallback_reason],
    ]),
  );
  const output = report.synthesis ? report.synthesis.writer_output : null;
  const reasons = {};
  if (output) {
    const overview = statement(output.overview);
    if (overview) nodes.push(el("p", "synthesis", overview));
    if (output.read_first && output.read_first.explanation) {
      nodes.push(h("p", "read-first", [el("strong", "", "Read first: "), output.read_first.explanation]));
    }
    const findings = (output.connected_findings || []).map(statement).filter(Boolean);
    if (findings.length) {
      nodes.push(el("h3", "", "Connected findings"));
      const list = el("ul", "findings");
      for (const finding of findings) list.append(el("li", "", finding));
      nodes.push(list);
    }
    for (const entry of output.paper_reasons || []) {
      if (entry && typeof entry.review_id === "string") reasons[entry.review_id] = entry.reason_to_read;
    }
  }
  nodes.push(el("h3", "", `Papers (${report.items.length})`));
  if (!report.items.length) nodes.push(emptyState("No paper was ready for this report.", null));
  const list = el("ol", "report-items");
  for (const item of report.items) {
    const node = el("li", "report-item");
    node.append(el("span", "rank", String(item.rank)));
    const body = el("div", "report-item-body");
    const link = pageLink(item.title, `papers/${item.paper_id}`, "item-title");
    link.dataset.focusKey = `paper-${item.paper_id}`;
    body.append(link);
    const reason = item.review_id ? reasons[item.review_id] : null;
    if (reason) body.append(el("p", "item-reason", reason));
    if (item.one_sentence_summary && item.one_sentence_summary !== reason)
      body.append(el("p", "item-summary", item.one_sentence_summary));
    const meta = [item.best_topic_key, words(item.entry_label), item.coverage ? words(item.coverage) : null];
    if (item.reading_priority !== null && item.reading_priority !== undefined)
      meta.push(`priority ${item.reading_priority}`);
    if (item.previous_report_date) meta.push(`earlier in the report of ${formatDate(item.previous_report_date)}`);
    body.append(el("p", "item-meta", meta.filter(Boolean).join(" · ")));
    node.append(body);
    list.append(node);
  }
  nodes.push(list);
  return nodes;
}
