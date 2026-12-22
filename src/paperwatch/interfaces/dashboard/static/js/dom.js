// Building the page. Every text from the API is untrusted (paper titles, model output, error messages): it is only
// ever set with textContent or as an attribute value, never parsed as HTML. Links come only from the API's `links`
// objects, which hold arXiv and DOI addresses built from validated identifiers.

import { formatDuration, relativeTo } from "./format.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const SAFE_LINK_PREFIXES = ["https://arxiv.org/abs/", "https://doi.org/"];

// An element with an optional class and text. `text` is set with textContent.
export function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

// An element with children (nodes or texts; null and false are skipped).
export function h(tag, className, children) {
  const node = el(tag, className);
  append(node, children);
  return node;
}

export function append(node, children) {
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

export function svg(tag, attributes) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [name, value] of Object.entries(attributes || {})) node.setAttribute(name, String(value));
  return node;
}

export function button(label, onClick, className) {
  const node = el("button", className || "", label);
  node.type = "button";
  if (onClick) node.addEventListener("click", onClick);
  return node;
}

// A link inside the page (hash routes only). Each path segment is encoded here, so an identifier from the API can
// never change the route's shape; a query part must already be built with encodeURIComponent or query().
export function pageLink(label, route, className) {
  const node = el("a", className || "", label);
  node.href = `#/${pageRoute(route)}`;
  return node;
}

function pageRoute(route) {
  const text = String(route);
  const questionMark = text.indexOf("?");
  const path = questionMark >= 0 ? text.slice(0, questionMark) : text;
  const rest = questionMark >= 0 ? text.slice(questionMark) : "";
  return path.split("/").map(encodeURIComponent).join("/") + rest;
}

// A link to arXiv or a DOI resolver, only from the API's validated `links`. Anything else becomes plain text.
export function externalLink(label, url) {
  if (typeof url !== "string" || !SAFE_LINK_PREFIXES.some((prefix) => url.startsWith(prefix))) {
    return el("span", "", label);
  }
  const node = el("a", "external", label);
  node.href = url;
  node.rel = "noopener noreferrer";
  node.target = "_blank";
  return node;
}

// A heading with an id, for aria-labelledby.
let headingCounter = 0;
export function section(title, className, level) {
  headingCounter += 1;
  const id = `heading-${headingCounter}`;
  const node = el("section", className || "panel");
  const heading = el(level || "h2", "", title);
  heading.id = id;
  node.setAttribute("aria-labelledby", id);
  node.append(heading);
  return node;
}

// A paragraph that says what will appear here and what to do next. Texts are the page's own (commands in `backticks`).
export function emptyState(sentence, nextStep) {
  const node = prose("p", "empty-state", sentence);
  if (nextStep) {
    node.append(" ");
    append(node, typeof nextStep === "string" ? withCode(nextStep) : nextStep);
  }
  return node;
}

export function code(text) {
  return el("code", "", text);
}

// The page's own sentences, and what an alert says to do next, with commands in `backticks`: the commands become <code>
// elements, as text.
export function withCode(text) {
  return String(text)
    .split("`")
    .map((part, index) => (index % 2 === 1 ? code(part) : part))
    .filter((part) => part !== "");
}

export function prose(tag, className, text) {
  return h(tag, className, withCode(text));
}

// A table: columns are [label, className] pairs; rows are arrays of cells (nodes or texts).
export function table(columns, rows, caption) {
  const tableNode = el("table");
  if (caption) tableNode.append(el("caption", "visually-hidden", caption));
  const head = el("thead");
  const headRow = el("tr");
  for (const [label, className] of columns) {
    const cell = el("th", className || "", label);
    cell.scope = "col";
    headRow.append(cell);
  }
  head.append(headRow);
  const body = el("tbody");
  for (const row of rows) {
    const rowNode = el("tr");
    row.forEach((cell, index) => {
      const cellNode = el("td", columns[index] ? columns[index][1] || "" : "");
      append(cellNode, cell);
      rowNode.append(cellNode);
    });
    body.append(rowNode);
  }
  tableNode.append(head, body);
  return h("div", "table-scroll", tableNode);
}

// A small labelled value: a definition list of [term, value] pairs, skipping null values.
export function facts(pairs) {
  const list = el("dl", "facts");
  for (const [term, value] of pairs) {
    if (value === null || value === undefined || value === "") continue;
    const wrapper = el("div");
    wrapper.append(el("dt", "", term));
    wrapper.append(append(el("dd"), value));
    list.append(wrapper);
  }
  return list;
}

// Replace a region's children, keeping keyboard focus on the element with the same data-focus-key if it was inside.
export function replaceRegion(region, children) {
  const active = document.activeElement;
  const focusKey = active && region.contains(active) ? active.dataset.focusKey : undefined;
  region.replaceChildren();
  append(region, children);
  if (focusKey) {
    for (const candidate of region.querySelectorAll("[data-focus-key]")) {
      if (candidate.dataset.focusKey === focusKey) {
        candidate.focus({ preventScroll: true });
        break;
      }
    }
  }
}

// Render `data` into `region` with `build` only when it differs from what the region shows now, so polling does
// not rebuild (and does not disturb) parts of the page whose data did not change.
export function renderIfChanged(region, data, build) {
  const fingerprint = JSON.stringify(data);
  if (region.dataset.fingerprint === fingerprint) return;
  region.dataset.fingerprint = fingerprint;
  replaceRegion(region, build(data));
}

// A status word with a symbol, so colour is never the only signal.
const STATUS_SYMBOLS = { good: "●", warning: "▲", critical: "■", idle: "○", busy: "◆" };
export function statusBadge(kind, label) {
  const node = el("span", `status status-${kind}`);
  node.append(el("span", "status-symbol", STATUS_SYMBOLS[kind] || "○"));
  node.querySelector(".status-symbol").setAttribute("aria-hidden", "true");
  node.append(el("span", "", label));
  return node;
}

export function pill(label, className) {
  return el("span", `pill ${className || ""}`.trim(), label);
}

// Elapsed and remaining times that the one-second ticker keeps current (tickLiveTimes).
export function liveSince(isoTime, prefix) {
  const node = el("span", "elapsed");
  if (isoTime) {
    node.dataset.since = isoTime;
    node.dataset.prefix = prefix || "";
  }
  return node;
}

export function liveUntil(isoTime) {
  const node = el("span", "countdown");
  if (isoTime) node.dataset.until = isoTime;
  return node;
}

export function tickLiveTimes() {
  const now = Date.now();
  for (const node of document.querySelectorAll("[data-since]")) {
    const since = new Date(node.dataset.since).getTime();
    if (!Number.isNaN(since)) node.textContent = node.dataset.prefix + formatDuration(now - since);
  }
  for (const node of document.querySelectorAll("[data-until]")) node.textContent = relativeTo(node.dataset.until);
}
