// Overview: is it healthy, what is it doing, what did it find today. The first screen and the wall monitor's.
// One screen without scrolling at 1920x1080: what runs now, today's funnel, queue and next report, a health strip,
// alerts, and the top items of the latest report with their one-line reasons.

import { getJson } from "../api.js";
import {
  code,
  el,
  emptyState,
  h,
  liveSince,
  liveUntil,
  pageLink,
  prose,
  renderIfChanged,
  replaceRegion,
  section,
  statusBadge,
  withCode,
} from "../dom.js";
import {
  alertText,
  describeOperationPauses,
  formatCount,
  formatDate,
  formatDayTime,
  formatTime,
  plural,
  words,
} from "../format.js";
import { isWallMode, showControls } from "../page.js";
import { spendMeters } from "./spend.js";

const PROVIDERS_EVERY_MS = 60000;
const TOPICS_EVERY_MS = 60000;
const REPORT_EVERY_MS = 300000;
const WALL_OVERVIEW_MS = 60000;
const WALL_REPORT_MS = 30000;
const MAXIMUM_ALERTS = 4;

// What runs the next events (their `source`), said once under them; the daily timers need no word.
const SCHEDULE_NOTES = {
  run: "Runs with `paperwatch run`.",
  config: "Configured times: nothing runs them until `paperwatch run` is started.",
};

const WORKER_STATES = {
  working: ["busy", "Working"],
  idle: ["good", "Idle: nothing due"],
  paused: ["warning", "Paused: the model is unavailable"],
  stopped: ["warning", "Stopped"],
  not_running: ["idle", "Not running"],
};
const REPORT_STATES = {
  publishing: ["busy", "Publishing"],
  unfinished: ["warning", "Unfinished: it resumes"],
  waiting: ["idle", "Waiting for the cutoff"],
};
const FUNNEL_STEPS = [
  ["found", "found", "new candidates today"],
  ["scored", "scored", "scored against the topics"],
  ["triaged", "rated", "rated by the model"],
  ["shortlisted", "short-listed", "kept on a topic's short list"],
  ["promoted", "promoted", "chosen for a reading"],
  ["noted", "noted", "relevant by title but not read: no abstract and no open text"],
  ["text_ready", "full text", "with a full text"],
  ["read", "read", "readings finished"],
  ["in_report", "in report", "in today's report"],
];

export function createOverviewView() {
  const element = el("div", "view overview");
  const heading = el("h1", "visually-hidden", "Overview");
  const grid = el("div", "overview-grid");
  const nowPanel = section("Now", "panel now-panel");
  const nowRegion = el("div", "now-cards");
  nowPanel.append(nowRegion);
  const funnelPanel = section("Today", "panel funnel-panel");
  const funnelRegion = el("div");
  funnelPanel.append(funnelRegion);
  const queuePanel = section("Queue and next report", "panel queue-panel");
  const queueRegion = el("div");
  queuePanel.append(queueRegion);
  const healthPanel = section("Health", "panel health-panel");
  const healthRegion = el("div");
  healthPanel.append(healthRegion);
  const alertsPanel = section("Alerts", "panel alerts-panel");
  const alertsRegion = el("div");
  alertsPanel.append(alertsRegion);
  const reportPanel = section("Latest report", "panel report-panel");
  const reportRegion = el("div");
  reportPanel.append(reportRegion);
  grid.append(nowPanel, funnelPanel, queuePanel, healthPanel, alertsPanel, reportPanel);

  // Wall mode: the latest report in full, shown in turn with the overview when it has more items than fit.
  const wallReport = section("Latest report", "panel wall-report");
  const wallReportRegion = el("div");
  wallReport.append(wallReportRegion);
  wallReport.hidden = true;
  element.append(heading, grid, wallReport);

  const cache = { providers: null, providersAt: 0, topics: null, topicsAt: 0, report: null, reportAt: 0, alerts: null };
  let rotationTimer = null;
  let showingWallReport = false;
  if (isWallMode()) window.addEventListener("resize", () => fitWallAlerts(alertsPanel, alertsRegion, cache.alerts));

  function scheduleRotation() {
    if (!isWallMode() || rotationTimer) return;
    const hasMore = cache.report && cache.report.items.length > 5;
    const delay = showingWallReport ? WALL_REPORT_MS : WALL_OVERVIEW_MS;
    rotationTimer = setTimeout(
      () => {
        rotationTimer = null;
        const more = cache.report && cache.report.items.length > 5;
        showingWallReport = more ? !showingWallReport : false;
        grid.hidden = showingWallReport;
        wallReport.hidden = !showingWallReport;
        fitWallAlerts(alertsPanel, alertsRegion, cache.alerts);
        scheduleRotation();
      },
      hasMore ? delay : WALL_OVERVIEW_MS,
    );
  }

  async function refresh() {
    const overview = await getJson("overview");
    const now = Date.now();
    const optional = [];
    if (now - cache.providersAt > PROVIDERS_EVERY_MS) {
      optional.push(
        getJson("activity/providers")
          .then((answer) => {
            cache.providers = answer.providers;
            cache.providersAt = Date.now();
          })
          .catch(() => {}),
      );
    }
    if (now - cache.topicsAt > TOPICS_EVERY_MS) {
      optional.push(
        getJson("topics")
          .then((answer) => {
            cache.topics = answer.items;
            cache.topicsAt = Date.now();
          })
          .catch(() => {}),
      );
    }
    const latestDate = overview.latest_report ? overview.latest_report.report_date : null;
    if (
      latestDate &&
      (!cache.report || cache.report.report_date !== latestDate || now - cache.reportAt > REPORT_EVERY_MS)
    ) {
      optional.push(
        getJson(`reports/${encodeURIComponent(latestDate)}`)
          .then((answer) => {
            cache.report = answer;
            cache.reportAt = Date.now();
          })
          .catch(() => {}),
      );
    }
    if (!latestDate) cache.report = null;
    await Promise.all(optional);

    renderIfChanged(nowRegion, overview.now, renderNow);
    renderIfChanged(funnelRegion, [overview.funnel, overview.triage, cache.topics ? cache.topics.length : null], () =>
      renderFunnel(overview.funnel, overview.triage, cache.topics),
    );
    renderIfChanged(
      queueRegion,
      [overview.queue, overview.batch_work, overview.estimate, overview.next_events, overview.now.report],
      () => renderQueue(overview),
    );
    renderIfChanged(healthRegion, [overview.models, overview.spend, overview.alerts, cache.providers], () =>
      renderHealth(overview, cache.providers),
    );
    renderIfChanged(alertsRegion, overview.alerts, renderAlerts);
    cache.alerts = overview.alerts;
    fitWallAlerts(alertsPanel, alertsRegion, cache.alerts);
    renderIfChanged(
      reportRegion,
      [overview.latest_report, reasonsOf(cache.report), cache.topics ? cache.topics.length : null],
      () => renderLatestReport(overview.latest_report, cache.report, cache.topics),
    );
    if (isWallMode()) {
      renderIfChanged(wallReportRegion, cache.report, () => renderWallReport(cache.report));
      scheduleRotation();
    }
    return overview;
  }

  function dispose() {
    if (rotationTimer) clearTimeout(rotationTimer);
    rotationTimer = null;
  }

  return { title: "Overview", refreshMs: 5000, element, refresh, dispose };
}

// ---- now ----------------------------------------------------------------------------------------------------------

function card(title, badge, lines) {
  const node = el("div", "now-card");
  node.append(el("h3", "card-title", title), h("div", "card-state", badge));
  for (const line of lines) if (line) node.append(line instanceof Node ? line : el("p", "card-line", line));
  return node;
}

function lineWith(parts) {
  return h("p", "card-line", parts);
}

function renderNow(now) {
  const cards = [];
  const worker = now.worker || {};
  const [workerKind, workerText] = WORKER_STATES[worker.state] || ["idle", words(worker.state)];
  const workerLines = [];
  for (const job of (worker.jobs || []).slice(0, 2)) {
    const lastStep = job.steps && job.steps.length ? job.steps[job.steps.length - 1] : null;
    workerLines.push(el("p", "card-line job-title", job.title || job.kind_label || job.job_id));
    workerLines.push(
      lineWith([
        `${job.kind_label || words(job.kind)}${lastStep ? ` · ${lastStep.label}` : ""}`,
        job.since ? " · " : "",
        job.since ? liveSince(job.since) : null,
      ]),
    );
    if (job.progress && job.progress.total) {
      workerLines.push(`${job.progress.done} of ${job.progress.total} ${job.progress.label || "steps"}`);
    }
  }
  if ((worker.jobs || []).length > 2) workerLines.push(`and ${worker.jobs.length - 2} more running`);
  if (!(worker.jobs || []).length && worker.next_due_at) {
    workerLines.push(lineWith(["next job due ", liveUntil(worker.next_due_at)]));
  }
  if (worker.state === "not_running") {
    workerLines.push(
      isWallMode()
        ? "Nothing reads papers until it is started."
        : lineWith(["Start it with ", code("paperwatch run"), "."]),
    );
  }
  cards.push(card("Worker", statusBadge(workerKind, workerText), workerLines));

  const collector = now.collector || {};
  const collectorLines = [];
  if (collector.state === "running") {
    for (const step of (collector.steps || []).slice(-2)) {
      collectorLines.push(lineWith([step.label, step.since ? " · " : "", step.since ? liveSince(step.since) : null]));
    }
  }
  const lastRun = collector.last_run;
  if (lastRun) {
    collectorLines.push(
      `last run ${formatDayTime(lastRun.start)}: ${formatCount(lastRun.new_papers)} new, ${formatCount(lastRun.promoted)} promoted`,
    );
  } else {
    collectorLines.push("no collect run yet");
  }
  cards.push(
    card(
      "Collector",
      statusBadge(
        collector.state === "running" ? "busy" : "idle",
        collector.state === "running" ? "Collecting" : "Idle",
      ),
      collectorLines,
    ),
  );

  const report = now.report || {};
  const [reportKind, reportText] = REPORT_STATES[report.state] || ["idle", words(report.state)];
  const reportLines = [];
  if (report.next_cutoff) {
    reportLines.push(
      lineWith([
        `${formatDate(report.next_report_date)} at ${formatTime(report.next_cutoff)}, `,
        liveUntil(report.next_cutoff),
      ]),
    );
  }
  for (const step of (report.steps || []).slice(-2)) reportLines.push(step.label);
  if (report.latest) {
    reportLines.push(
      `latest ${formatDate(report.latest.report_date)}: ${words(report.latest.status)}, ${plural(report.latest.papers, "paper")}`,
    );
  }
  cards.push(card("Report", statusBadge(reportKind, reportText), reportLines));

  const model = now.model || {};
  const modelStates = { busy: ["busy", "Busy"], idle: ["good", "Ready"], paused: ["critical", "Unavailable"] };
  const [modelKind, modelText] = modelStates[model.state] || ["idle", words(model.state)];
  const modelLines = [];
  if (model.paused_until)
    modelLines.push(
      lineWith([
        `paused after ${plural(model.consecutive_failures, "failure")}; retry `,
        liveUntil(model.paused_until),
      ]),
    );
  if (model.last_error) modelLines.push(model.last_error);
  const calls = model.calls_last_24h || {};
  const total = Object.values(calls).reduce((sum, count) => sum + count, 0);
  if (total) modelLines.push(`last 24 h: ${plural(total, "call")}, ${formatCount(calls.ok || 0)} accepted`);
  cards.push(card("Local model", statusBadge(modelKind, modelText), modelLines));
  return cards;
}

// ---- funnel -------------------------------------------------------------------------------------------------------

function renderFunnel(funnel, triage, topics) {
  const nodes = [];
  if (topics && topics.length === 0) {
    nodes.push(
      emptyState(
        "No topics yet, so nothing is searched or read.",
        isWallMode()
          ? "Add a topic to start."
          : h("span", "", [
              "Add one with ",
              code('paperwatch topic add KEY --question "..."'),
              showControls() ? ", or on the Topics page." : ".",
            ]),
      ),
    );
  }
  const row = el("ol", "funnel");
  for (const [key, label, description] of FUNNEL_STEPS) {
    const value = funnel[key];
    if (value === null || value === undefined) continue; // a step that does not exist (yet) in this installation
    if (key === "noted" && !value) continue; // shown on the days it happens
    const item = el("li", "funnel-step");
    item.title = description;
    item.append(el("span", "funnel-value", formatCount(value)), el("span", "funnel-label", label));
    row.append(item);
  }
  nodes.push(row);
  if (triage) nodes.push(triageLine(triage));
  const noted = Object.entries(funnel.noted_by_topic || {}).filter(([, count]) => count);
  if (noted.length) {
    nodes.push(
      el(
        "p",
        "subtle",
        `Noted, not read today (relevant by title, nothing to read): ${noted.map(([topic, count]) => `${topic || "no topic"} ${formatCount(count)}`).join(", ")}.`,
      ),
    );
  }
  const reasons = Object.entries(funnel.promoted_by_reason || {});
  if (reasons.length) {
    nodes.push(
      el(
        "p",
        "subtle",
        `Promoted by ${reasons.map(([reason, count]) => `${words(reason)} ${formatCount(count)}`).join(", ")}.`,
      ),
    );
  }
  const excluded = Object.entries(funnel.excluded_by_kind || {});
  if (excluded.length) {
    nodes.push(
      el(
        "p",
        "subtle",
        `Kept out of promotion: ${excluded.map(([kind, count]) => `${words(kind)} ${formatCount(count)}`).join(", ")}.`,
      ),
    );
  }
  return nodes;
}

// Abstract triage in one line: what waits for the model, and the reading slots no rated paper could fill.
function triageLine(triage) {
  const parts = [
    `${plural(triage.waiting, "abstract")} waiting for a rating`,
    `${formatCount(triage.rated)} of ${formatCount(triage.listed)} short-listed rated`,
  ];
  if (triage.slots_awaiting_ratings) {
    parts.push(`${plural(triage.slots_awaiting_ratings, "reading slot")} kept open until the new abstracts are rated`);
  }
  if (triage.empty_slots || !triage.slots_awaiting_ratings) {
    parts.push(
      `${plural(triage.empty_slots, "reading slot")} left empty at the last collect (${formatDayTime(triage.marked_at)})`,
    );
  }
  if (triage.topics_fell_back) parts.push(`${plural(triage.topics_fell_back, "topic")} fell back to the fused order`);
  if (triage.given_up) parts.push(`${formatCount(triage.given_up)} without a usable answer`);
  return el("p", "subtle triage-line", `Abstract triage: ${parts.join("; ")}.`);
}

// ---- queue and next report ----------------------------------------------------------------------------------------

function renderQueue(overview) {
  const nodes = [];
  let open = 0;
  let parked = 0;
  for (const group of overview.queue || []) {
    if (group.status === "waiting_for_batch") parked += group.job_count;
    else open += group.job_count;
  }
  const figures = el("div", "figures");
  figures.append(figure(formatCount(open), "jobs queued"));
  const estimate = overview.estimate || {};
  if (
    estimate.queued_readings &&
    estimate.readings_before_cutoff !== null &&
    estimate.readings_before_cutoff !== undefined
  ) {
    figures.append(
      figure(
        `${formatCount(estimate.readings_before_cutoff)} of ${formatCount(estimate.queued_readings)}`,
        "readings fit before the report",
      ),
    );
  } else {
    figures.append(figure(formatCount(estimate.queued_readings), "readings queued"));
  }
  const cutoff = overview.now && overview.now.report ? overview.now.report.next_cutoff : estimate.cutoff;
  if (cutoff) {
    const countdown = figure("", `next report, at ${formatTime(cutoff)}`);
    countdown.querySelector(".figure-value").append(liveUntil(cutoff));
    figures.append(countdown);
  }
  nodes.push(figures);
  if (parked) {
    const batch = overview.batch_work || {};
    nodes.push(
      el(
        "p",
        "subtle",
        `${plural(parked, "job")} waiting for a batch answer${batch.open_batches && batch.open_batches.length ? ` (${plural(batch.open_batches.length, "open batch", "open batches")})` : ""}: not stuck.`,
      ),
    );
  }
  const upcoming = (overview.next_events || []).filter((event) => !event.past).slice(0, 3);
  if (upcoming.length) {
    const list = el("ul", "plain-list next-events");
    for (const event of upcoming) {
      list.append(
        h("li", "", [
          el("span", "when", formatDayTime(event.at)),
          el("span", "", event.label),
        ]),
      );
    }
    nodes.push(list);
    const note = SCHEDULE_NOTES[upcoming[0].source];
    if (note) nodes.push(prose("p", "subtle", note));
  } else {
    nodes.push(prose("p", "subtle", "Nothing is scheduled. `paperwatch run` keeps it running every day."));
  }
  return nodes;
}

function figure(value, label) {
  return h("div", "figure", [el("span", "figure-value", value), el("span", "figure-label", label)]);
}

// ---- health -------------------------------------------------------------------------------------------------------

const MODEL_STATES = {
  available: ["good", "available"],
  paused: ["critical", "paused"],
  disabled: ["idle", "not used"],
};

function renderHealth(overview, providers) {
  const nodes = [];
  const strip = el("ul", "health-strip");
  for (const model of overview.models || []) {
    const [kind, word] = MODEL_STATES[model.state] || ["warning", words(model.state)];
    let detail = word;
    if (model.state === "paused" && model.paused_until) detail = `paused until ${formatTime(model.paused_until)}`;
    strip.append(healthItem(`Model ${model.name}`, kind, detail, model.last_error));
  }
  for (const provider of providers || []) {
    let kind = "good";
    let detail = "fine";
    const pausedOperations = Array.isArray(provider.paused_operations) ? provider.paused_operations : [];
    if (provider.paused_until) {
      kind = "warning";
      detail = `paused until ${formatTime(provider.paused_until)}`;
    } else if (pausedOperations.length) {
      kind = "warning";
      detail = describeOperationPauses(pausedOperations);
    } else if (provider.consecutive_failures > 0) {
      kind = "warning";
      detail = `${plural(provider.consecutive_failures, "failure")} in a row`;
    } else if (provider.daily_request_budget && provider.requests_reserved_today >= provider.daily_request_budget) {
      kind = "warning";
      detail = "today's requests used up";
    }
    strip.append(healthItem(provider.display_name || provider.provider_name, kind, detail, provider.last_error));
  }
  const extractorAlert = (overview.alerts || []).find((alert) => alert.kind === "extractor_missing");
  strip.append(
    healthItem(
      "PDF extractor",
      extractorAlert ? "warning" : "good",
      extractorAlert
        ? isWallMode()
          ? "abstracts only"
          : "not set up: abstracts only"
        : isWallMode()
          ? "fine"
          : "no problem reported",
      null,
    ),
  );
  nodes.push(strip);
  const spend = overview.spend || {};
  if (
    spend.hosted_models_enabled ||
    spend.daily_limit_usd > 0 ||
    spend.monthly_limit_usd > 0 ||
    spend.this_month_usd > 0
  ) {
    nodes.push(spendMeters(spend));
  } else {
    nodes.push(el("p", "subtle", "No hosted model is configured: nothing is spent."));
  }
  return nodes;
}

function healthItem(name, kind, detail, extra) {
  const item = el("li", "health-item");
  item.append(el("span", "health-name", name), statusBadge(kind, detail));
  if (extra && !isWallMode()) item.title = extra;
  return item;
}

// ---- alerts -------------------------------------------------------------------------------------------------------

function renderAlerts(alerts, limit = MAXIMUM_ALERTS) {
  if (!alerts || !alerts.length) return [statusBadge("good", "No alerts.")];
  const nodes = [alertList(alerts.slice(0, limit))];
  const rest = alerts.slice(limit);
  if (rest.length) {
    const more = `and ${rest.length} more`;
    nodes.push(
      isWallMode() ? el("p", "subtle", more) : h("details", "", [el("summary", "subtle", more), alertList(rest)]),
    );
  }
  return nodes;
}

// What to do about an alert is said on the page only: nobody types at the wall.
function alertList(alerts) {
  const list = el("ul", "alert-list");
  for (const alert of alerts) {
    const item = el("li", `alert alert-${alert.severity}`);
    const topic = alert.topic_key ? `topic ${alert.topic_key}: ` : "";
    const nextStep = alert.next_step && !isWallMode() ? h("span", "", [": "].concat(withCode(alert.next_step))) : null;
    item.append(
      statusBadge(
        alert.severity === "error" ? "critical" : "warning",
        alert.severity === "error" ? "Error" : "Warning",
      ),
      h("span", "alert-message", [`${topic}${alertText(alert)}`, nextStep]),
    );
    list.append(item);
  }
  return list;
}

// On the wall nothing scrolls and nothing is cut mid-line: show as many whole alerts as the panel holds
// (at least one), then say how many more there are.
function fitWallAlerts(panel, region, alerts) {
  if (!isWallMode() || !alerts || !alerts.length || !panel.clientHeight) return;
  for (let count = Math.min(alerts.length, MAXIMUM_ALERTS); count >= 1; count--) {
    replaceRegion(region, renderAlerts(alerts, count));
    if (panel.scrollHeight <= panel.clientHeight) return;
  }
}

// ---- latest report ------------------------------------------------------------------------------------------------

function reasonsOf(report) {
  const reasons = {};
  const output = report && report.synthesis ? report.synthesis.writer_output : null;
  for (const entry of (output && output.paper_reasons) || []) {
    if (entry && typeof entry.review_id === "string" && typeof entry.reason_to_read === "string") {
      reasons[entry.review_id] = entry.reason_to_read;
    }
  }
  return reasons;
}

function reportItem(item, reasons) {
  const node = el("li", "report-item");
  node.append(el("span", "rank", String(item.rank)));
  const body = el("div", "report-item-body");
  const title = isWallMode()
    ? el("span", "item-title", item.title)
    : pageLink(item.title, `papers/${item.paper_id}`, "item-title");
  body.append(title);
  const reason = (item.review_id && reasons[item.review_id]) || item.one_sentence_summary;
  if (reason) body.append(el("p", "item-reason", reason));
  const meta = [];
  if (item.best_topic_key) meta.push(item.best_topic_key);
  if (item.entry_label) meta.push(words(item.entry_label));
  if (item.reading_priority !== null && item.reading_priority !== undefined)
    meta.push(`priority ${item.reading_priority}`);
  body.append(el("p", "item-meta", meta.join(" · ")));
  node.append(body);
  return node;
}

function renderLatestReport(latest, report, topics) {
  if (!latest) {
    const next =
      topics && topics.length === 0
        ? "Add a topic first; then the daily report appears here after its cutoff."
        : "The first report appears here after the day's cutoff, or with `paperwatch report --early`.";
    return [emptyState("No report has been published yet.", next)];
  }
  const nodes = [];
  const heading = el("p", "report-heading");
  heading.append(
    isWallMode()
      ? el("span", "", formatDate(latest.report_date, true))
      : pageLink(formatDate(latest.report_date, true), `reports/${latest.report_date}`),
  );
  if (report) heading.append(el("span", "subtle", ` · ${plural(report.item_count, "paper")}`));
  nodes.push(heading);
  const reasons = reasonsOf(report);
  const list = el("ol", "report-items");
  for (const item of latest.items) list.append(reportItem(item, reasons));
  nodes.push(list);
  if (!latest.items.length) nodes.push(emptyState("This report has no papers.", null));
  return nodes;
}

function renderWallReport(report) {
  if (!report) return [];
  const reasons = reasonsOf(report);
  const list = el("ol", "report-items wall-columns");
  for (const item of report.items.slice(0, 12)) list.append(reportItem(item, reasons));
  return [el("p", "report-heading", formatDate(report.report_date, true)), list];
}
