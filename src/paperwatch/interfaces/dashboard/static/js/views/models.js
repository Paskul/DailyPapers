// Models: calls, tokens and cost per model and role by day; outcomes; durations; hosted spend and open batches.

import { getJson, query } from "../api.js";
import { columnChart } from "../charts.js";
import { el, emptyState, h, renderIfChanged, section, statusBadge, table } from "../dom.js";
import {
  formatCompact,
  formatCount,
  formatDate,
  formatDayTime,
  formatMoney,
  formatSeconds,
  plural,
  words,
} from "../format.js";
import { spendMeters } from "./spend.js";

const DAY_CHOICES = [
  ["7", "7 days"],
  ["14", "14 days"],
  ["30", "30 days"],
  ["90", "90 days"],
];
const OUTCOME_WORDS = {
  ok: "complete",
  repaired: "repaired",
  refused: "refused",
  cut_off: "cut off",
  rejected: "rejected",
  batch_errored: "batch: errored",
  batch_expired: "batch: expired",
  batch_canceled: "batch: canceled",
  batch_duplicate: "batch: duplicate",
};
const MODEL_STATES = { available: ["good", "available"], paused: ["critical", "paused"] };

export function createModelsView() {
  const element = el("div", "view models");
  const daysSelect = el("select");
  daysSelect.id = "model-days";
  for (const [value, label] of DAY_CHOICES) {
    const option = el("option", "", label);
    option.value = value;
    daysSelect.append(option);
  }
  daysSelect.value = "14";
  const daysLabel = el("label", "", "Period");
  daysLabel.htmlFor = daysSelect.id;
  element.append(h("div", "toolbar", [el("h1", "", "Models"), h("div", "field inline", [daysLabel, daysSelect])]));
  const stateRegion = el("div");
  const chartsRegion = el("div");
  const tablesRegion = el("div");
  element.append(stateRegion, chartsRegion, tablesRegion);

  async function refresh() {
    const answer = await getJson(`models${query({ days: daysSelect.value })}`);
    renderIfChanged(stateRegion, [answer.models, answer.spend, answer.batch_work], () => renderState(answer));
    renderIfChanged(chartsRegion, [answer.by_day, answer.since], () => renderCharts(answer));
    renderIfChanged(tablesRegion, [answer.by_day, answer.outcomes, answer.durations], () => renderTables(answer));
  }
  daysSelect.addEventListener("change", () => {
    refresh().catch(() => {});
  });
  return { title: "Models", refreshMs: 60000, element, refresh };
}

function renderState(answer) {
  const panel = section("Models and spend", "panel");
  if (!answer.models.length)
    panel.append(emptyState("No model is configured.", "Run `paperwatch doctor` to see what is missing."));
  const rows = answer.models.map((model) => {
    const [kind, word] = MODEL_STATES[model.state] || ["warning", words(model.state)];
    return [
      model.name,
      `${model.backend}${model.hosted ? " (hosted)" : ""}`,
      model.model,
      statusBadge(
        kind,
        model.state === "paused" && model.paused_until ? `paused until ${formatDayTime(model.paused_until)}` : word,
      ),
      (model.roles || []).map(words).join(", "),
      model.last_error || "",
    ];
  });
  if (rows.length)
    panel.append(
      table(
        [
          ["Name", "ident"],
          ["Backend", "ident"],
          ["Model", "ident-long"],
          ["State", ""],
          ["Roles", ""],
          ["Last error", ""],
        ],
        rows,
        "Models",
      ),
    );
  const spend = answer.spend || {};
  if (spend.hosted_models_enabled || spend.this_month_usd > 0 || spend.daily_limit_usd > 0) {
    panel.append(el("h3", "", "Hosted spend"));
    panel.append(spendMeters(spend));
  } else {
    panel.append(el("p", "subtle", "No hosted model is configured: the local model costs nothing per call."));
  }
  const batch = answer.batch_work || {};
  if (batch.parked_jobs || (batch.open_batches || []).length) {
    panel.append(el("h3", "", "Batches"));
    panel.append(
      el(
        "p",
        "subtle",
        `${plural(batch.parked_jobs || 0, "job")} waiting for a batch answer${batch.requests_not_submitted ? `, ${plural(batch.requests_not_submitted, "request")} not sent yet` : ""}.`,
      ),
    );
    if ((batch.open_batches || []).length) {
      panel.append(
        table(
          [
            ["Model", "ident"],
            ["Batch", "ident-long"],
            ["Status", ""],
            ["Requests", "num"],
            ["Sent", "nowrap"],
          ],
          batch.open_batches.map((open) => [
            open.model,
            open.batch_id,
            words(open.status),
            formatCount(open.requests),
            formatDayTime(open.submitted_at),
          ]),
          "Open batches",
        ),
      );
    }
  }
  return [panel];
}

// Every UTC day from `since` to today, so that a day without calls shows as zero rather than missing.
function daysSince(since) {
  const days = [];
  const start = new Date(`${String(since).slice(0, 10)}T00:00:00Z`);
  const today = new Date();
  for (let day = start; day <= today && days.length < 120; day = new Date(day.getTime() + 86400000)) {
    days.push(day.toISOString().slice(0, 10));
  }
  return days;
}

function renderCharts(answer) {
  const panel = section("By day (all models, UTC days)", "panel");
  const totals = {};
  for (const day of daysSince(answer.since)) totals[day] = { calls: 0, tokens: 0, cost: 0 };
  for (const row of answer.by_day) {
    const total = totals[row.day] || { calls: 0, tokens: 0, cost: 0 };
    total.calls += row.calls;
    total.tokens += (row.input_tokens || 0) + (row.output_tokens || 0);
    total.cost += row.cost_usd || 0;
    totals[row.day] = total;
  }
  const days = Object.keys(totals).sort();
  const label = (day) => formatDate(day).replace(/^\S+\s/, "");
  const charts = el("div", "chart-grid");
  const callsFigure = h("figure", "chart", [el("figcaption", "", "Calls")]);
  callsFigure.append(
    columnChart(
      days.map((day) => ({
        label: label(day),
        value: totals[day].calls,
        title: `${formatDate(day)}: ${plural(totals[day].calls, "call")}`,
      })),
      { label: "Model calls per day", format: formatCount, emptyText: "no calls in this period" },
    ),
  );
  const tokensFigure = h("figure", "chart", [el("figcaption", "", "Tokens (input and output)")]);
  tokensFigure.append(
    columnChart(
      days.map((day) => ({
        label: label(day),
        value: totals[day].tokens,
        title: `${formatDate(day)}: ${formatCount(totals[day].tokens)} tokens`,
      })),
      {
        label: "Tokens per day",
        format: formatCompact,
        emptyText: "no tokens counted (the local model may not report them)",
      },
    ),
  );
  charts.append(callsFigure, tokensFigure);
  if (days.some((day) => totals[day].cost > 0)) {
    const costFigure = h("figure", "chart", [el("figcaption", "", "Cost")]);
    costFigure.append(
      columnChart(
        days.map((day) => ({
          label: label(day),
          value: totals[day].cost,
          title: `${formatDate(day)}: ${formatMoney(totals[day].cost)}`,
        })),
        { label: "Hosted cost per day", format: formatMoney },
      ),
    );
    charts.append(costFigure);
  }
  panel.append(charts);
  return [panel];
}

function renderTables(answer) {
  const nodes = [];
  const byRole = {};
  for (const row of answer.by_day) {
    const key = `${row.model_name}\u0000${row.role_name}`;
    const total = byRole[key] || {
      model: row.model_name,
      role: row.role_name,
      calls: 0,
      input: 0,
      output: 0,
      cache: 0,
      cost: 0,
      fallback: 0,
      seconds: 0,
    };
    total.calls += row.calls;
    total.input += row.input_tokens || 0;
    total.output += row.output_tokens || 0;
    total.cache += (row.cache_read_tokens || 0) + (row.cache_write_tokens || 0);
    total.cost += row.cost_usd || 0;
    total.fallback += row.fallback_calls || 0;
    total.seconds += row.duration_seconds || 0;
    byRole[key] = total;
  }
  const usage = section("Per model and role", "panel");
  const usageRows = Object.values(byRole).map((total) => [
    total.model,
    words(total.role),
    formatCount(total.calls),
    formatCount(total.input),
    formatCount(total.output),
    formatCount(total.cache),
    formatMoney(total.cost),
    formatCount(total.fallback),
    formatSeconds(total.seconds),
  ]);
  usage.append(
    usageRows.length
      ? table(
          [
            ["Model", "ident"],
            ["Role", "ident"],
            ["Calls", "num"],
            ["Input tokens", "num"],
            ["Output tokens", "num"],
            ["Cache tokens", "num"],
            ["Cost", "num"],
            ["Fallbacks", "num"],
            ["Model time", "num"],
          ],
          usageRows,
          "Use per model and role",
        )
      : emptyState("No model call in this period.", null),
  );
  nodes.push(usage);
  const outcomes = section("Outcomes", "panel");
  outcomes.append(
    answer.outcomes.length
      ? table(
          [
            ["Model", "ident"],
            ["Role", "ident"],
            ["Outcome", "ident"],
            ["Calls", "num"],
          ],
          answer.outcomes.map((row) => [
            row.model_name,
            words(row.role_name),
            OUTCOME_WORDS[row.outcome] || words(row.outcome),
            formatCount(row.calls),
          ]),
          "Outcomes",
        )
      : emptyState("No outcomes in this period.", null),
  );
  const durations = section("Durations of successful calls", "panel");
  durations.append(
    answer.durations.length
      ? table(
          [
            ["Model", "ident"],
            ["Role", "ident"],
            ["Calls", "num"],
            ["Median", "num"],
            ["90%", "num"],
            ["99%", "num"],
            ["Longest", "num"],
          ],
          answer.durations.map((row) => [
            row.model_name,
            words(row.role_name),
            formatCount(row.successful_calls),
            formatSeconds(row.p50_seconds),
            formatSeconds(row.p90_seconds),
            formatSeconds(row.p99_seconds),
            formatSeconds(row.max_seconds),
          ]),
          "Durations",
        )
      : emptyState("No successful call in this period.", null),
  );
  nodes.push(h("div", "two-columns", [outcomes, durations]));
  return nodes;
}
