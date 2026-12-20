// Activity: the timeline as before, plus the job list with its failures, the activity log, and the paper providers
// with their budgets.

import { getJson, getSnapshot, query } from "../api.js";
import { meter } from "../charts.js";
import { el, emptyState, h, pageLink, prose, renderIfChanged, section, statusBadge, table } from "../dom.js";
import {
  alertText,
  describeOperationPauses,
  formatCount,
  formatDayTime,
  formatTime,
  plural,
  words,
} from "../format.js";
import { readValue, storeValue } from "../page.js";
import { buildTimelineSkeleton, renderTimelineParts } from "./timeline.js";

const HISTORY_KEY = "paperwatch-history-hours";
const HISTORY_CHOICES = [
  ["12", "12 h"],
  ["24", "24 h"],
  ["36", "36 h"],
  ["72", "3 days"],
  ["168", "7 days"],
];
const JOB_FILTERS = [
  ["", "all jobs"],
  ["failed", "failed"],
  ["running", "running"],
  ["queued", "queued"],
  ["waiting_for_batch", "waiting for a batch"],
  ["done", "done"],
];
const COMPONENTS = [
  ["", "every component"],
  ["collect", "collect"],
  ["work", "work"],
  ["report", "report"],
  ["scheduler", "scheduler"],
  ["other", "other"],
];

export function createActivityView() {
  const element = el("div", "view activity");
  const toolbar = el("div", "toolbar");
  const historySelect = selectOf(HISTORY_CHOICES, "history-hours");
  const storedHours = readValue(HISTORY_KEY);
  historySelect.value = HISTORY_CHOICES.some(([value]) => value === storedHours) ? storedHours : "24";
  toolbar.append(h("h1", "", ["Activity"]), labelled("History", historySelect));
  const timelineRoot = buildTimelineSkeleton();
  const jobsPanel = section("Jobs", "panel");
  const jobFilter = selectOf(JOB_FILTERS, "job-filter");
  jobsPanel.append(h("div", "toolbar", [labelled("Show", jobFilter)]));
  const jobsRegion = el("div");
  jobsPanel.append(jobsRegion);
  const providersPanel = section("Paper providers (last 24 h)", "panel");
  const providersRegion = el("div");
  providersPanel.append(providersRegion);
  const logPanel = section("Activity log", "panel");
  const componentFilter = selectOf(COMPONENTS, "log-component");
  logPanel.append(h("div", "toolbar", [labelled("Component", componentFilter)]));
  const logRegion = el("div");
  logPanel.append(logRegion);
  element.append(toolbar, timelineRoot, h("div", "two-columns", [jobsPanel, providersPanel]), logPanel);

  let lastSnapshot = null;
  async function refresh() {
    const [snapshot, jobs, providers, log] = await Promise.all([
      getSnapshot(historySelect.value),
      getJson(`activity/jobs${query({ status: jobFilter.value, limit: 100 })}`),
      getJson("activity/providers"),
      getJson(`activity/log${query({ component: componentFilter.value, limit: 100 })}`),
    ]);
    lastSnapshot = snapshot;
    renderTimelineParts(timelineRoot, snapshot);
    renderIfChanged(jobsRegion, [jobs.items, jobFilter.value], () => renderJobs(jobs.items, jobFilter.value));
    renderIfChanged(providersRegion, providers.providers, renderProviders);
    renderIfChanged(logRegion, log.items, renderLog);
  }

  const again = () => {
    refresh().catch(() => {});
  };
  historySelect.addEventListener("change", () => {
    storeValue(HISTORY_KEY, historySelect.value);
    again();
  });
  jobFilter.addEventListener("change", again);
  componentFilter.addEventListener("change", again);
  let resizeTimer = null;
  const onResize = () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      if (lastSnapshot) renderTimelineParts(timelineRoot, lastSnapshot);
    }, 150);
  };
  window.addEventListener("resize", onResize);
  const dispose = () => window.removeEventListener("resize", onResize);
  return { title: "Activity", refreshMs: 15000, element, refresh, dispose };
}

let selectCounter = 0;
function selectOf(choices, name) {
  const node = el("select");
  selectCounter += 1;
  node.id = `${name}-${selectCounter}`;
  for (const [value, label] of choices) {
    const option = el("option", "", label);
    option.value = value;
    node.append(option);
  }
  return node;
}

function labelled(label, control) {
  const labelNode = el("label", "", label);
  labelNode.htmlFor = control.id;
  return h("div", "field inline", [labelNode, control]);
}

const JOB_STATES = { failed: "critical", running: "busy", queued: "idle", waiting_for_batch: "idle", done: "good" };

function renderJobs(items, filter) {
  if (!items.length)
    return [
      filter
        ? el("p", "empty-state", `No ${words(filter)} jobs.`)
        : emptyState("No jobs yet.", "Jobs appear when a collect run queues readings."),
    ];
  const failed = items.filter((job) => job.status === "failed").length;
  const nodes = [];
  if (!filter && failed)
    nodes.push(
      h("p", "", [
        statusBadge("critical", `${plural(failed, "failed job")} among these`),
        " ",
        prose("span", "subtle", "`paperwatch retry-failed` queues them again."),
      ]),
    );
  nodes.push(
    table(
      [
        ["Job", ""],
        ["Paper", "title-cell"],
        ["Status", ""],
        ["Attempts", "num"],
        ["Updated", "nowrap"],
        ["Last error", ""],
      ],
      items.map((job) => [
        words(job.kind),
        job.paper_id ? pageLink(job.paper_title || job.paper_id, `papers/${job.paper_id}`) : "—",
        statusBadge(
          JOB_STATES[job.status] || "idle",
          job.status === "waiting_for_batch" ? "waiting for a batch" : words(job.status),
        ),
        `${job.attempts} of ${job.max_attempts}`,
        formatDayTime(job.updated_at),
        job.last_error ? `${job.last_error_component ? `[${job.last_error_component}] ` : ""}${job.last_error}` : "",
      ]),
      "Jobs",
    ),
  );
  return nodes;
}

function renderProviders(providers) {
  if (!providers.length) return [emptyState("No paper provider is configured.", null)];
  return providers.map((provider) => {
    const block = el("div", "provider");
    let badge = statusBadge("good", "fine");
    const pausedOperations = Array.isArray(provider.paused_operations) ? provider.paused_operations : [];
    if (provider.paused_until) badge = statusBadge("warning", `paused until ${formatTime(provider.paused_until)}`);
    else if (pausedOperations.length) badge = statusBadge("warning", describeOperationPauses(pausedOperations));
    else if (provider.consecutive_failures)
      badge = statusBadge("warning", `${plural(provider.consecutive_failures, "failure")} in a row`);
    block.append(h("h3", "", [`${provider.display_name || provider.provider_name} `, badge]));
    for (const paused of pausedOperations) {
      if (typeof paused.message === "string") block.append(el("p", "subtle", alertText(paused)));
    }
    const budget = provider.daily_request_budget;
    block.append(
      meter(
        "Requests today",
        provider.requests_reserved_today,
        budget,
        budget
          ? `${formatCount(provider.requests_reserved_today)} of ${formatCount(budget)}`
          : formatCount(provider.requests_reserved_today),
      ),
    );
    const outcomes = Object.entries(provider.requests_by_outcome || {});
    block.append(
      el(
        "p",
        "subtle",
        outcomes.length
          ? `Last 24 h: ${outcomes.map(([outcome, count]) => `${words(outcome)} ${formatCount(count)}`).join(", ")}`
          : "No request in the last 24 h.",
      ),
    );
    const costs = Object.entries(provider.cost_spent_today || {});
    if (costs.length)
      block.append(
        el(
          "p",
          "subtle",
          `Spent today: ${costs.map(([unit, amount]) => `${amount} ${unit}`).join(", ")}${provider.daily_cost_allowance ? ` (allowance ${JSON.stringify(provider.daily_cost_allowance)})` : ""}`,
        ),
      );
    if (provider.last_error) block.append(el("p", "error-text", provider.last_error));
    return block;
  });
}

function renderLog(items) {
  if (!items.length)
    return [emptyState("The activity log is empty.", "Steps appear here as collect, work and report run.")];
  return [
    table(
      [
        ["Started", "nowrap"],
        ["Component", ""],
        ["Step", ""],
        ["Outcome", ""],
        ["Took", "num"],
        ["Note", ""],
      ],
      items.map((entry) => {
        const started = Date.parse(entry.started_at);
        const finished = entry.finished_at ? Date.parse(entry.finished_at) : null;
        const took = finished ? `${Math.max(0, Math.round((finished - started) / 1000))} s` : "running";
        return [
          formatDayTime(entry.started_at),
          entry.component,
          words(entry.step),
          entry.outcome ? words(entry.outcome) : "—",
          took,
          entry.note || "",
        ];
      }),
      "Activity log",
    ),
  ];
}
