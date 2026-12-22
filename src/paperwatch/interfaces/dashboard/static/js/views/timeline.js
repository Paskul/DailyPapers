// The activity timeline (from the snapshot): collect runs, jobs, model calls and reports on one time axis, with the
// plan until the next report, the queue in the worker's order, recent events, per-day figures and today's limits.
// `root` is the activity view's element; every part draws into its own child, found by data-part.

import { meter } from "../charts.js";
import { el, liveUntil, prose, svg, table } from "../dom.js";
import {
  formatDayLabel,
  formatDayTime,
  formatDuration,
  formatTime,
  localParts,
  parseTime,
  plural,
  relativeTo,
} from "../format.js";

const PAST_WIDTH_SHARE = 0.68;
const ROLE_COLORS = {
  // fixed categorical order, never cycled
  section_reader: "var(--series-1)",
  reviewer: "var(--series-2)",
  topic_assessor: "var(--series-3)",
  research: "var(--series-4)",
  comparison: "var(--series-5)",
  writer: "var(--series-6)",
  healthcheck: "var(--series-neutral)",
};
const JOB_OUTCOME_COLORS = {
  ok: "var(--text-muted)",
  running: "var(--accent)",
  retry: "var(--warning)",
  released: "var(--warning)",
  paused: "var(--warning)",
  lease_lost: "var(--warning)",
  failed: "var(--critical)",
  interrupted: "var(--critical)",
  stopped: "var(--warning)",
};
const JOB_OUTCOME_LABELS = {
  ok: "done",
  running: "running",
  retry: "will retry",
  released: "returned to queue",
  paused: "model paused",
  lease_lost: "lease lost",
  failed: "failed",
  interrupted: "interrupted",
  stopped: "stopped",
};
const EVENT_FILTERS = {
  all: ["All", () => true],
  problems: ["Problems", (event) => event.severity === "bad" || event.severity === "warn"],
  readings: ["Readings", (event) => event.kind === "review"],
  collect: ["Collect", (event) => event.kind === "collect"],
};
const SEVERITY_LABELS = { good: "OK", bad: "PROBLEM", warn: "NOTE", info: "" };
const PLANNED_BY = {
  daily: "scheduled by the daily timers",
  run: "runs with paperwatch run",
  config: "configured, but nothing runs it on its own",
};

function part(root, name) {
  return root.querySelector(`[data-part="${name}"]`);
}

// The skeleton the timeline parts draw into.
export function buildTimelineSkeleton() {
  const wrapper = el("div", "timeline-parts");
  const timelinePanel = el("section", "panel");
  timelinePanel.append(el("h2", "", "Timeline"));
  timelinePanel.append(
    el(
      "p",
      "subtle",
      "Past work left of the now line, the schedule right of it (each side has its own time scale). Hover a bar for details.",
    ),
  );
  const wrap = el("div", "timeline-wrap");
  wrap.dataset.part = "timeline-wrap";
  const legend = el("div", "timeline-legend");
  legend.dataset.part = "legend";
  const scroll = el("div", "timeline-scroll");
  const chart = svg("svg", {
    class: "timeline",
    role: "img",
    "aria-label": "Timeline of collect runs, jobs, model calls and reports",
  });
  chart.dataset.part = "timeline";
  scroll.append(chart);
  const tooltip = el("div", "tooltip");
  tooltip.dataset.part = "tooltip";
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;
  wrap.append(legend, scroll, tooltip);
  timelinePanel.append(wrap);
  wrapper.append(timelinePanel);
  const columns = el("div", "two-columns");
  for (const [name, title] of [
    ["plan", "Plan until the next report"],
    ["queue", "Queue, in the order the worker takes it"],
    ["events", "Recent events"],
    ["days", "Per day"],
  ]) {
    const panel = el("section", "panel");
    panel.append(el("h2", "", title));
    if (name === "events") {
      const filters = el("div", "filter-row");
      filters.dataset.part = "event-filters";
      panel.append(filters);
    }
    const body = el(name === "events" ? "ol" : "div", name === "events" ? "event-list" : "");
    body.dataset.part = name;
    panel.append(body);
    if (name === "days") {
      panel.append(el("h2", "spaced", "Today's limits (UTC day)"));
      const budgets = el("div", "meters");
      budgets.dataset.part = "budgets";
      panel.append(budgets);
    }
    columns.append(panel);
  }
  wrapper.append(columns);
  return wrapper;
}

const timelineState = { eventFilter: "all", events: [] };

export function renderTimelineParts(root, snapshot) {
  renderTimeline(root, snapshot);
  renderPlan(part(root, "plan"), snapshot.plan);
  renderQueue(part(root, "queue"), snapshot.plan.queue);
  renderEvents(root, snapshot.history.events);
  renderDays(part(root, "days"), snapshot.history.days);
  renderBudgets(part(root, "budgets"), snapshot.plan.budgets);
}

const MINIMUM_BAR_WIDTH = 6;

// Room a day label ("Tue, Dec 22") and an hour label ("06:00") need to the right of their line.
const DAY_LABEL_ROOM = 96;
const TICK_LABEL_ROOM = 44;

function renderTimeline(root, snapshot) {
  const svgRoot = part(root, "timeline");
  const wrap = part(root, "timeline-wrap");
  const width = Math.max(720, wrap.clientWidth);
  const labelWidth = 74;
  const axisHeight = 36;
  const laneHeight = 30;
  const laneGap = 6;
  const rightPad = 8;
  const lanes = ["Collect", "Jobs", "Model", "Report"];
  const height = axisHeight + lanes.length * (laneHeight + laneGap) + 4;
  svgRoot.replaceChildren();
  svgRoot.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svgRoot.setAttribute("height", String(height));

  const start = parseTime(snapshot.meta.window_start).getTime();
  const end = parseTime(snapshot.meta.horizon_end).getTime();
  const now = parseTime(snapshot.meta.generated_at).getTime();
  const plotWidth = width - labelWidth - rightPad;
  // Two linear scales joined at "now": the past gets most of the width whatever the two spans are.
  const pastWidth = plotWidth * (end > now ? PAST_WIDTH_SHARE : 1);
  const futureWidth = plotWidth - pastWidth;
  const xOf = (time) => {
    const clamped = Math.min(Math.max(time, start), end);
    if (clamped <= now) return labelWidth + ((clamped - start) / Math.max(1, now - start)) * pastWidth;
    return labelWidth + pastWidth + ((clamped - now) / Math.max(1, end - now)) * futureWidth;
  };
  const laneTop = (index) => axisHeight + index * (laneHeight + laneGap);

  const defs = svg("defs");
  const hatch = svg("pattern", {
    id: "rejected-hatch",
    width: 5,
    height: 5,
    patternUnits: "userSpaceOnUse",
    patternTransform: "rotate(45)",
  });
  hatch.append(svg("rect", { width: 2, height: 5, fill: "var(--surface-1)" }));
  defs.append(hatch);
  svgRoot.append(defs);

  lanes.forEach((lane, index) => {
    svgRoot.append(
      svg("rect", { class: "lane-bg", x: labelWidth, y: laneTop(index), width: plotWidth, height: laneHeight, rx: 4 }),
    );
    const label = svg("text", { class: "lane-label", x: 0, y: laneTop(index) + laneHeight / 2 + 4 });
    label.textContent = lane;
    svgRoot.append(label);
  });
  const nowX = xOf(now);
  svgRoot.append(
    svg("rect", {
      class: "future-bg",
      x: nowX,
      y: axisHeight - 4,
      width: Math.max(0, labelWidth + plotWidth - nowX),
      height: lanes.length * (laneHeight + laneGap),
    }),
  );

  // Hour ticks and day boundaries in the report's time zone.
  const stepFor = (spanMs, segmentWidth) =>
    [1, 2, 3, 6, 12, 24].find((step) => (spanMs / 3600000 / step) * 64 <= segmentWidth) || 24;
  const pastStep = stepFor(now - start, pastWidth);
  const futureStep = stepFor(end - now, Math.max(1, futureWidth));
  const firstHour = Math.ceil(start / 3600000) * 3600000;
  for (let time = firstHour; time <= end; time += 3600000) {
    const parts = localParts(new Date(time));
    if (parts.minute !== 0) continue;
    const tickStep = time <= now ? pastStep : futureStep;
    const x = xOf(time);
    if (Math.abs(x - nowX) < 34) continue; // keep the "now" label readable
    if (parts.hour === 0) {
      svgRoot.append(svg("line", { class: "day-line", x1: x, x2: x, y1: 2, y2: height }));
      // Near the right edge a label ends at its line instead of starting there, so the card's edge never cuts it.
      const dayLabel = svg(
        "text",
        width - x < DAY_LABEL_ROOM
          ? { class: "day-label", x: x - 4, y: 12, "text-anchor": "end" }
          : { class: "day-label", x: x + 4, y: 12 },
      );
      dayLabel.textContent = formatDayLabel(new Date(time));
      svgRoot.append(dayLabel);
    } else if (parts.hour % tickStep === 0) {
      svgRoot.append(svg("line", { class: "grid-line", x1: x, x2: x, y1: axisHeight - 6, y2: height }));
    }
    if (parts.hour % tickStep === 0) {
      const tickLabel = svg(
        "text",
        width - x < TICK_LABEL_ROOM
          ? { class: "axis-label", x: x - 3, y: axisHeight - 10, "text-anchor": "end" }
          : { class: "axis-label", x: x + 3, y: axisHeight - 10 },
      );
      tickLabel.textContent = `${String(parts.hour).padStart(2, "0")}:00`;
      svgRoot.append(tickLabel);
    }
  }

  const tooltips = [];
  const span = (item) =>
    `${formatDayTime(item.start)} – ${item.running ? "now" : formatTime(item.end)} (${formatDuration(parseTime(item.end) - parseTime(item.start))})`;
  // Work shorter than the scale can show still gets MINIMUM_BAR_WIDTH pixels; a finished one ends at its own end, so
  // the bar of a run that just ended does not hide under the "now" line. The tooltip gives the real duration.
  const addBar = (laneIndex, item, fill, lines, hatched) => {
    const start = xOf(parseTime(item.start).getTime());
    const finish = xOf(parseTime(item.end).getTime());
    const top = laneTop(laneIndex) + 4;
    const barHeight = laneHeight - 8;
    const barWidth = Math.max(MINIMUM_BAR_WIDTH, finish - start);
    const x1 = item.running ? start : Math.max(labelWidth, Math.min(start, finish - barWidth));
    const short = finish - start < MINIMUM_BAR_WIDTH;
    const bar = svg("rect", {
      class: short ? "bar short" : "bar",
      x: x1,
      y: top,
      width: barWidth,
      height: barHeight,
      rx: Math.min(3, barWidth / 2),
      fill,
    });
    if (item.running) bar.setAttribute("stroke-dasharray", "3 2");
    svgRoot.append(bar);
    if (hatched) {
      svgRoot.append(
        svg("rect", {
          x: x1,
          y: top,
          width: barWidth,
          height: barHeight,
          rx: Math.min(3, barWidth / 2),
          fill: "url(#rejected-hatch)",
          "pointer-events": "none",
        }),
      );
    }
    const hitWidth = Math.max(12, barWidth);
    const hit = svg("rect", {
      class: "hit",
      x: x1 - (hitWidth - barWidth) / 2,
      y: top - 2,
      width: hitWidth,
      height: barHeight + 4,
    });
    hit.dataset.tooltip = String(tooltips.length);
    tooltips.push({ lines, bar });
    svgRoot.append(hit);
  };

  const lanesData = snapshot.history.lanes;
  for (const run of lanesData.collect) {
    const failed = ["failed", "interrupted"].includes(run.outcome);
    const requests = Object.entries(run.requests || {})
      .map(([provider, count]) => `${provider} ${count}`)
      .join(", ");
    addBar(0, run, failed ? "var(--critical)" : "var(--series-neutral)", [
      [`Collect ${run.running ? "(running)" : run.outcome}`, true],
      [span(run)],
      [`${plural(run.new_papers, "new paper")}, ${run.promoted} promoted, ${plural(run.full_texts, "full text")}`],
      requests ? [`requests: ${requests}${run.failed_requests ? `, ${run.failed_requests} failed` : ""}`] : null,
      ...(run.stages || []).map((stage) => [
        `· ${stage.label}: ${formatDuration(parseTime(stage.end) - parseTime(stage.start))} ${stage.outcome === "ok" ? "" : stage.outcome}`,
      ]),
      run.inferred ? ["reconstructed from requests and promotions"] : null,
      run.note ? [run.note] : null,
    ]);
  }
  for (const job of lanesData.jobs) {
    const outcome = job.running ? "running" : job.outcome;
    addBar(1, job, JOB_OUTCOME_COLORS[outcome] || "var(--text-muted)", [
      [job.title || job.kind_label || job.job_id, true],
      [`${job.kind_label || "job"} · ${JOB_OUTCOME_LABELS[outcome] || outcome}`],
      [span(job)],
      job.calls ? [plural(job.calls, "model call")] : null,
      job.note ? [job.note] : null,
    ]);
  }
  for (const call of lanesData.model) {
    const rejected = !["ok", "running"].includes(call.outcome);
    addBar(
      2,
      call,
      ROLE_COLORS[call.role] || "var(--accent)",
      [
        [call.role ? `${call.role}${call.repair ? " (repair)" : ""}` : "model call in progress", true],
        call.title ? [call.title] : null,
        [
          `${call.running ? "running" : rejected ? `rejected: ${String(call.outcome).replace(/_/g, " ")}` : "accepted"} · ${call.minutes} min${call.tokens ? ` · ${call.tokens} tokens` : ""}`,
        ],
        [span(call)],
        call.inferred ? ["started when the previous call ended (inferred)"] : null,
        call.error ? [call.error] : null,
      ],
      rejected,
    );
  }
  for (const run of lanesData.report) {
    addBar(3, run, run.outcome === "ok" ? "var(--series-6)" : "var(--warning)", [
      [run.label, true],
      [span(run)],
      [run.running ? "in progress" : run.outcome],
      ...(run.stages || []).map((stage) => [
        `· ${stage.label}: ${formatDuration(parseTime(stage.end) - parseTime(stage.start))}`,
      ]),
    ]);
  }

  // Planned moments: diamonds on the collect and report lanes.
  for (const moment of snapshot.plan.moments) {
    if (moment.past) continue;
    const laneIndex = moment.kind === "collect" ? 0 : 3;
    const x = xOf(parseTime(moment.at).getTime());
    const y = laneTop(laneIndex) + laneHeight / 2;
    const diamond = svg("rect", {
      class: `planned ${moment.kind}`,
      x: x - 5,
      y: y - 5,
      width: 10,
      height: 10,
      transform: `rotate(45 ${x} ${y})`,
    });
    if (!moment.installed) diamond.setAttribute("stroke-dasharray", "2 2");
    svgRoot.append(diamond);
    const hit = svg("rect", { class: "hit", x: x - 8, y: y - 10, width: 16, height: 20 });
    hit.dataset.tooltip = String(tooltips.length);
    tooltips.push({
      lines: [
        [moment.label, true],
        [`${formatDayTime(moment.at)} (${relativeTo(moment.at)})`],
        [PLANNED_BY[moment.source] || ""],
      ],
    });
    svgRoot.append(hit);
  }

  svgRoot.append(svg("line", { class: "now-line", x1: nowX, x2: nowX, y1: axisHeight - 6, y2: height }));
  const nowLabel = svg("text", { class: "now-label", x: nowX + 4, y: 24 });
  nowLabel.textContent = "now";
  svgRoot.append(nowLabel);

  attachTooltips(svgRoot, part(root, "tooltip"), wrap, tooltips);
  renderLegend(part(root, "legend"), lanesData);
}

function attachTooltips(svgRoot, tooltip, wrap, tooltips) {
  let focusedBar = null;
  svgRoot.onmousemove = (event) => {
    const target = event.target.closest ? event.target.closest("[data-tooltip]") : null;
    if (focusedBar) {
      focusedBar.classList.remove("focused");
      focusedBar = null;
    }
    if (!target) {
      tooltip.hidden = true;
      return;
    }
    const entry = tooltips[Number(target.dataset.tooltip)];
    tooltip.replaceChildren();
    for (const line of entry.lines) {
      if (line) tooltip.append(el("div", line[1] ? "tt-title" : "tt-line", line[0]));
    }
    if (entry.bar) {
      entry.bar.classList.add("focused");
      focusedBar = entry.bar;
    }
    tooltip.hidden = false;
    const bounds = wrap.getBoundingClientRect();
    let left = event.clientX - bounds.left + 14;
    if (left + tooltip.offsetWidth > bounds.width) left = event.clientX - bounds.left - tooltip.offsetWidth - 14;
    tooltip.style.left = `${Math.max(0, left)}px`;
    tooltip.style.top = `${event.clientY - bounds.top + 14}px`;
  };
  svgRoot.onmouseleave = () => {
    tooltip.hidden = true;
    if (focusedBar) focusedBar.classList.remove("focused");
  };
}

function renderLegend(legend, lanesData) {
  legend.replaceChildren();
  const add = (color, label, hatched) => {
    const item = el("span", "legend-item");
    const swatch = el("span", "legend-swatch");
    swatch.style.background = hatched
      ? `repeating-linear-gradient(45deg, ${color} 0 3px, var(--surface-1) 3px 5px)`
      : color;
    item.append(swatch, el("span", "", label));
    legend.append(item);
  };
  const roles = new Set(lanesData.model.map((call) => call.role).filter(Boolean));
  for (const role of Object.keys(ROLE_COLORS)) if (roles.has(role)) add(ROLE_COLORS[role], role.replace(/_/g, " "));
  if (lanesData.model.some((call) => !["ok", "running"].includes(call.outcome)))
    add("var(--text-secondary)", "rejected answer", true);
  add("var(--series-neutral)", "collect run");
  add("var(--text-muted)", "job done");
  add("var(--accent)", "job running");
  add("var(--warning)", "job will retry");
  add("var(--critical)", "failed");
  add("var(--series-6)", "report");
  legend.append(el("span", "legend-item", "◇ planned"));
}

function renderPlan(container, plan) {
  container.replaceChildren();
  const sourceText = {
    daily: "Schedule: the daily timers.",
    run: "Schedule: runs with `paperwatch run`.",
    none: "Nothing runs on its own (the configured times are shown dashed). `paperwatch run` keeps them.",
  };
  container.append(prose("p", "subtle", sourceText[plan.schedule_source] || ""));
  const list = el("ul", "plan-list");
  const upcoming = plan.moments.filter((moment) => !moment.past);
  for (const moment of upcoming) {
    const item = el("li");
    item.append(
      el("span", "when", formatDayTime(moment.at)),
      el("span", "", moment.label + (moment.installed ? "" : " (not scheduled)")),
      liveUntil(moment.at),
    );
    list.append(item);
  }
  if (!upcoming.length) list.append(el("li", "past", "Nothing planned in this window."));
  container.append(list);
  const estimate = plan.estimate;
  const box = el("div", "estimate");
  if (!estimate.queued_readings) {
    box.append(el("strong", "", "No readings are queued."));
  } else if (estimate.readings_before_cutoff !== null) {
    box.append(
      "Readings that fit before the report: ",
      el("strong", "", `about ${estimate.readings_before_cutoff} of ${estimate.queued_readings}`),
      el(
        "div",
        "subtle",
        `measured ${estimate.mean_minutes_per_reading} model minutes per finished reading (last 7 days, ${estimate.completed_readings_measured} readings); ${formatDuration(estimate.minutes_until_cutoff * 60000)} left until ${formatTime(estimate.cutoff)}.`,
      ),
    );
  } else {
    box.append(el("strong", "", `${plural(estimate.queued_readings, "reading")} queued`));
    box.append(
      el(
        "div",
        "subtle",
        "No reading has finished in the last 7 days, so there is no per-reading time to estimate from yet.",
      ),
    );
  }
  container.append(box);
}

function renderQueue(container, queue) {
  container.replaceChildren();
  if (!queue.total) {
    container.append(el("p", "subtle", "The queue is empty."));
    return;
  }
  container.append(
    el(
      "p",
      "subtle",
      `${queue.total} queued: ${queue.by_class.map((group) => `${group.label} ${group.count}${group.held ? ` (${group.held} held)` : ""}, oldest ${group.oldest_hours} h`).join("; ")}`,
    ),
  );
  const rows = queue.next_jobs.map((job, index) => {
    const title = [job.title || job.kind_label];
    if (job.retrying) title.push(" ", el("span", "pill", `retry ${job.attempts}/${job.max_attempts}`));
    const due = job.held ? [el("span", "pill held", "held"), " ", liveUntil(job.due_at)] : "due";
    return [String(index + 1), title, job.class_label, due];
  });
  container.append(
    table(
      [
        ["#", "num"],
        ["Paper or job", "title-cell"],
        ["Class", "nowrap"],
        ["Due", ""],
      ],
      rows,
      "Queue",
    ),
  );
  if (queue.total > queue.next_jobs.length)
    container.append(el("p", "subtle", `… and ${queue.total - queue.next_jobs.length} more`));
}

function renderEvents(root, events) {
  // The filter buttons are made once (so that a poll never takes the keyboard focus away); the list is redrawn.
  const filters = part(root, "event-filters");
  timelineState.events = events;
  if (!filters.childElementCount) {
    for (const [key, [label]] of Object.entries(EVENT_FILTERS)) {
      const filterButton = el("button", "", label);
      filterButton.type = "button";
      filterButton.dataset.filter = key;
      filterButton.addEventListener("click", () => {
        timelineState.eventFilter = key;
        renderEvents(root, timelineState.events);
      });
      filters.append(filterButton);
    }
  }
  for (const filterButton of filters.querySelectorAll("button")) {
    filterButton.setAttribute("aria-pressed", String(timelineState.eventFilter === filterButton.dataset.filter));
  }
  const list = part(root, "events");
  list.replaceChildren();
  const shown = events.filter(EVENT_FILTERS[timelineState.eventFilter][1]);
  if (!shown.length) list.append(el("li", "subtle", "Nothing in this window."));
  for (const event of shown) {
    const item = el("li");
    item.append(el("span", "event-when", formatDayTime(event.at)));
    const text = el("div", "event-text");
    if (SEVERITY_LABELS[event.severity])
      text.append(el("span", `severity ${event.severity}`, SEVERITY_LABELS[event.severity]));
    text.append(event.text);
    if (event.title) text.append(el("div", "event-title", event.title));
    if (event.detail) text.append(el("div", "event-detail", event.detail));
    item.append(text);
    list.append(item);
  }
}

function renderDays(container, days) {
  const columns = [
    ["Day", ""],
    ["Readings", "num"],
    ["Model hours", "num"],
    ["Calls (rejected)", "num"],
    ["New papers", "num"],
    ["Promoted", "num"],
    ["Requests", "num"],
  ];
  const rows = days.map((day) => [
    day.date,
    String(day.readings),
    String(day.model_hours),
    `${day.model_calls} (${day.rejected_calls})`,
    String(day.new_papers),
    String(day.promoted),
    String(day.requests),
  ]);
  container.replaceChildren(table(columns, rows, "Per day"));
}

function renderBudgets(container, budgets) {
  container.replaceChildren();
  for (const budget of budgets) {
    container.append(
      meter(
        budget.label,
        budget.used,
        budget.limit,
        budget.limit ? `${budget.used} of ${budget.limit}` : String(budget.used),
        budget.note,
      ),
    );
  }
}
