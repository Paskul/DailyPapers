// What a visitor who is not signed in sees when the operator lets visitors read only the pipeline's state
// ([dashboard] viewer_access = "status"): the parts, the queue, today's counts, models, spend and alerts, from
// /api/v1/status. No titles, topics or report text are in that answer. With viewer_access = "none", the locked view
// says that the dashboard is for its operator and reads nothing but the session.

import { getJson } from "../api.js";
import { el, emptyState, facts, h, renderIfChanged, section, statusBadge, table } from "../dom.js";
import { alertText, formatCount, formatDate, formatDayTime, plural, words } from "../format.js";
import { spendMeters } from "./spend.js";

const PART_STATES = {
  idle: "idle",
  waiting: "idle",
  running: "busy",
  working: "busy",
  available: "good",
  paused: "critical",
  not_running: "warning",
};
const FUNNEL_WORDS = [
  ["found", "found"],
  ["scored", "scored"],
  ["promoted", "promoted"],
  ["read", "read"],
  ["shortlisted", "short-listed"],
  ["triaged", "rated"],
  ["noted", "noted, not read"],
  ["in_report", "in the report"],
];

function stateBadge(state) {
  const text = typeof state === "string" && state ? state : "unknown";
  return statusBadge(PART_STATES[text] || "warning", words(text));
}

export function createStatusView() {
  const element = el("div", "view status-view");
  element.append(el("h1", "", "Status"));
  element.append(
    emptyState(
      "This dashboard shows visitors only what the pipeline is doing.",
      "Sign in as the operator to see papers, reports and topics.",
    ),
  );
  const partsPanel = section("Now", "panel");
  const partsRegion = el("div");
  partsPanel.append(partsRegion);
  const todayPanel = section("Today", "panel");
  const todayRegion = el("div");
  todayPanel.append(todayRegion);
  const healthPanel = section("Models, spend and alerts", "panel");
  const healthRegion = el("div");
  healthPanel.append(healthRegion);
  element.append(h("div", "status-grid", [partsPanel, todayPanel, healthPanel]));

  async function refresh() {
    const answer = await getJson("status");
    renderIfChanged(partsRegion, [answer.parts, answer.next_events, answer.queue, answer.latest_report], () =>
      renderParts(answer),
    );
    renderIfChanged(todayRegion, [answer.funnel, answer.triage, answer.local_date], () => renderToday(answer));
    renderIfChanged(healthRegion, [answer.models, answer.spend, answer.alerts], () => renderHealth(answer));
    return answer;
  }
  return { title: "Status", refreshMs: 30000, element, refresh };
}

function renderParts(answer) {
  const parts = answer.parts || {};
  const worker = parts.worker || {};
  const collector = parts.collector || {};
  const report = parts.report || {};
  const latest = report.latest || null;
  const nodes = [
    facts([
      [
        "Worker",
        h("span", "", [stateBadge(worker.state), ` ${plural(Number(worker.running_jobs) || 0, "job")} running`]),
      ],
      ["Next job due", worker.next_due_at ? formatDayTime(worker.next_due_at) : null],
      ["Collector", stateBadge(collector.state)],
      ["Last collection", collector.last_run ? formatDayTime(collector.last_run.start) : null],
      ["Report", stateBadge(report.state)],
      ["Next report", report.next_report_date ? formatDate(report.next_report_date) : null],
      [
        "Latest report",
        latest && latest.report_date
          ? `${formatDate(latest.report_date)} (${words(String(latest.status || ""))})`
          : null,
      ],
    ]),
  ];
  const queue = Array.isArray(answer.queue) ? answer.queue : [];
  if (queue.length) {
    nodes.push(
      table(
        [
          ["Job", ""],
          ["State", ""],
          ["Count", "num"],
          ["Earliest due", ""],
        ],
        queue.map((open) => [
          words(String(open.kind || "")),
          words(String(open.status || "")),
          formatCount(open.job_count),
          open.earliest_due_at ? formatDayTime(open.earliest_due_at) : "",
        ]),
        "Queue",
      ),
    );
  } else {
    nodes.push(el("p", "subtle", "No job is waiting."));
  }
  return nodes;
}

function renderToday(answer) {
  const funnel = answer.funnel || {};
  const pairs = FUNNEL_WORDS.filter(([name]) => Number.isFinite(funnel[name])).map(([name, label]) => [
    label,
    formatCount(funnel[name]),
  ]);
  if (!pairs.length) return [el("p", "subtle", "Nothing counted yet today.")];
  return [facts(pairs)];
}

function renderHealth(answer) {
  const nodes = [];
  const models = Array.isArray(answer.models) ? answer.models : [];
  if (models.length) {
    nodes.push(
      table(
        [
          ["Model", "ident"],
          ["State", ""],
          ["Last success", ""],
        ],
        models.map((model) => [
          String(model.name || ""),
          stateBadge(model.state),
          model.last_success_at ? formatDayTime(model.last_success_at) : "",
        ]),
        "Models",
      ),
    );
  }
  const spend = answer.spend || {};
  if (spend.hosted_models_enabled || spend.this_month_usd > 0) nodes.push(spendMeters(spend));
  const alerts = Array.isArray(answer.alerts) ? answer.alerts : [];
  if (alerts.length) {
    const list = el("ul", "alerts");
    for (const alert of alerts) {
      list.append(
        h("li", "", [
          statusBadge(alert.severity === "error" ? "critical" : "warning", String(alert.subject || "")),
          ` ${alertText(alert)}`,
        ]),
      );
    }
    nodes.push(list);
  } else {
    nodes.push(el("p", "subtle", "No alerts."));
  }
  return nodes;
}

export function createLockedView() {
  const element = el("div", "view locked");
  element.append(el("h1", "", "Sign in"));
  element.append(
    emptyState(
      "This dashboard is for its operator: visitors who are not signed in see nothing here.",
      "Sign in with the operator token made by `paperwatch dashboard token`, or open it through `tailscale serve` with a listed login.",
    ),
  );
  return { title: "Sign in", refreshMs: 0, element, refresh: async () => null };
}
