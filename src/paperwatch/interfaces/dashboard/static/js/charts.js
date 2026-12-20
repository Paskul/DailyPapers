// Small charts: meters against a limit, a 0-1 bar for one signal, a column chart for one series by day, and a
// rating of 0-4. One accent hue for data, status colours only with a word, every figure also given as text.

import { el, svg } from "./dom.js";

// A named bar against a limit: "label [=====    ] used / limit". `parts` are labelled segments that are part of
// `used` (for example the part of spend that is reserved but not spent yet): the solid fill is what is left of `used`
// without them, and each part follows it with its own pattern and a text.
export function meter(label, used, limit, valueText, note, parts) {
  const row = el("div", "meter-row");
  row.append(el("span", "meter-label", label));
  const track = el("div", "meter");
  const reached = limit !== null && limit !== undefined && limit > 0 && used >= limit;
  if (reached) track.classList.add("reached");
  const partsTotal = (parts || []).reduce((sum, part) => sum + (part.value || 0), 0);
  const share = limit ? Math.min(1, Math.max(0, (used - partsTotal) / limit)) : 0;
  const fill = el("div", "meter-fill");
  fill.style.width = `${(share * 100).toFixed(1)}%`;
  track.append(fill);
  for (const part of parts || []) {
    if (!limit || !part.value) continue;
    const segment = el("div", `meter-part ${part.className || ""}`.trim());
    segment.style.width = `${Math.min(100, (100 * part.value) / limit).toFixed(1)}%`;
    segment.title = part.label;
    track.append(segment);
  }
  track.setAttribute("role", "img");
  track.setAttribute("aria-label", `${label}: ${valueText}${reached ? ", limit reached" : ""}`);
  row.append(track);
  row.append(el("span", "meter-value", valueText + (reached ? " · limit reached" : "")));
  if (note) row.append(el("span", "meter-note", note));
  return row;
}

// A value from 0 to 1 as a short bar plus its number (null: "no signal").
export function signalBar(value, label) {
  const wrapper = el("span", "signal");
  if (value === null || value === undefined) {
    wrapper.append(el("span", "signal-none", "no signal"));
    return wrapper;
  }
  const clamped = Math.min(1, Math.max(0, Number(value)));
  const track = el("span", "signal-track");
  const fill = el("span", "signal-fill");
  fill.style.width = `${(clamped * 100).toFixed(1)}%`;
  track.append(fill);
  track.setAttribute("aria-hidden", "true");
  wrapper.append(track, el("span", "signal-value", Number(value).toFixed(2)));
  if (label) wrapper.title = label;
  return wrapper;
}

// A rating of 0 to 4 as four marks and "3 of 4".
export function ratingMarks(rating) {
  const wrapper = el("span", "rating");
  if (rating === null || rating === undefined) {
    wrapper.textContent = "—";
    return wrapper;
  }
  const marks = el("span", "rating-marks");
  marks.setAttribute("aria-hidden", "true");
  for (let index = 1; index <= 4; index += 1) marks.append(el("span", index <= rating ? "on" : "off"));
  wrapper.append(marks, el("span", "rating-value", `${rating} of 4`));
  return wrapper;
}

// One series as columns over a category axis (days). points: [{label, value, title}]. The caller adds a table with
// the same numbers. Each column has a <title>, which browsers show on hover and screen readers read.
export function columnChart(points, options) {
  const width = 640;
  const height = options.height || 160;
  const axisHeight = 20;
  const topPad = 16;
  const leftPad = 4;
  const plotHeight = height - axisHeight - topPad;
  const maximum = Math.max(...points.map((point) => point.value), 0);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "column-chart", role: "img" });
  root.setAttribute("aria-label", options.label);
  root.append(svg("line", { class: "baseline", x1: 0, x2: width, y1: topPad + plotHeight, y2: topPad + plotHeight }));
  if (!points.length || maximum <= 0) {
    const nothing = svg("text", {
      class: "chart-note",
      x: width / 2,
      y: topPad + plotHeight / 2,
      "text-anchor": "middle",
    });
    nothing.textContent = options.emptyText || "nothing yet";
    root.append(nothing);
    return root;
  }
  const slot = (width - leftPad) / points.length;
  const barWidth = Math.max(2, Math.min(24, slot - 2));
  const labelEvery = Math.max(1, Math.ceil(points.length / 8));
  points.forEach((point, index) => {
    const barHeight = (point.value / maximum) * plotHeight;
    const x = leftPad + index * slot + (slot - barWidth) / 2;
    const y = topPad + plotHeight - barHeight;
    const group = svg("g", { class: "column" });
    const title = svg("title");
    title.textContent = point.title;
    group.append(title);
    group.append(
      svg("rect", { class: "column-hit", x: leftPad + index * slot, y: topPad, width: slot, height: plotHeight }),
    );
    if (barHeight > 0) group.append(svg("path", { class: "column-bar", d: roundedTopBar(x, y, barWidth, barHeight) }));
    root.append(group);
    if (index % labelEvery === 0 || index === points.length - 1) {
      const label = svg("text", { class: "axis-label", x: x + barWidth / 2, y: height - 5, "text-anchor": "middle" });
      label.textContent = point.label;
      root.append(label);
    }
  });
  const peak = svg("text", { class: "chart-note", x: width - 2, y: 11, "text-anchor": "end" });
  peak.textContent = `highest: ${options.format(maximum)}`;
  root.append(peak);
  return root;
}

// A bar path with a 4px rounded data end and a square baseline.
function roundedTopBar(x, y, barWidth, barHeight) {
  const radius = Math.min(4, barWidth / 2, barHeight);
  const bottom = y + barHeight;
  return (
    `M${x},${bottom} V${y + radius} Q${x},${y} ${x + radius},${y} ` +
    `H${x + barWidth - radius} Q${x + barWidth},${y} ${x + barWidth},${y + radius} V${bottom} Z`
  );
}

// A line of values over time (newest last) for a table cell; the numbers are in the table itself.
export function sparkline(values, label) {
  const width = 96;
  const height = 24;
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, class: "sparkline", role: "img" });
  root.setAttribute("aria-label", label);
  const numbers = values.filter((value) => value !== null && value !== undefined);
  if (numbers.length < 2) return root;
  const minimum = Math.min(...numbers);
  const maximum = Math.max(...numbers);
  const span = maximum - minimum || 1;
  const step = width / (values.length - 1);
  let path = "";
  values.forEach((value, index) => {
    if (value === null || value === undefined) return;
    const x = index * step;
    const y = height - 3 - ((value - minimum) / span) * (height - 6);
    path += `${path ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)} `;
  });
  root.append(svg("path", { class: "sparkline-line", d: path.trim() }));
  return root;
}
