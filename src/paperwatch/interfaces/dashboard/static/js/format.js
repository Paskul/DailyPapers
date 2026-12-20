// Formatting numbers, times and durations. Every time is shown in the report's time zone, which the session answer
// names (never the browser's zone, so a wall display and a phone agree), in one 24-hour format, with the year
// whenever it is not the current year in that zone.

let timeZone = "UTC";
let formats = null;
const zoneListeners = [];

// Use `zone` from now on. Returns true when it changed (the views then draw their times again).
export function setTimeZone(zone) {
  if (!zone || zone === timeZone) return false;
  let accepted = "UTC";
  try {
    new Intl.DateTimeFormat(undefined, { timeZone: zone });
    accepted = zone;
  } catch {
    accepted = "UTC";
  }
  if (accepted === timeZone) return false;
  timeZone = accepted;
  formats = null;
  for (const listener of zoneListeners) listener(timeZone);
  return true;
}

export function currentTimeZone() {
  return timeZone;
}

export function onTimeZoneChange(listener) {
  zoneListeners.push(listener);
}

function format(name) {
  if (!formats) {
    const base = { timeZone, hourCycle: "h23" };
    const day = { weekday: "short", day: "numeric", month: "short" };
    const time = { hour: "2-digit", minute: "2-digit" };
    formats = {
      time: new Intl.DateTimeFormat(undefined, { ...base, ...time }),
      clock: new Intl.DateTimeFormat(undefined, { ...base, ...time, second: "2-digit" }),
      dayTime: new Intl.DateTimeFormat(undefined, { ...base, ...day, ...time }),
      dayTimeYear: new Intl.DateTimeFormat(undefined, { ...base, ...day, year: "numeric", ...time }),
      weekdayTime: new Intl.DateTimeFormat(undefined, { ...base, weekday: "short", ...time }),
      day: new Intl.DateTimeFormat(undefined, { ...base, ...day }),
      dayYear: new Intl.DateTimeFormat(undefined, { ...base, ...day, year: "numeric" }),
      longDay: new Intl.DateTimeFormat(undefined, {
        ...base,
        weekday: "long",
        day: "numeric",
        month: "long",
        year: "numeric",
      }),
      parts: new Intl.DateTimeFormat("en-GB", { ...base, ...time, year: "numeric", month: "2-digit", day: "2-digit" }),
    };
  }
  return formats[name];
}

export function parseTime(text) {
  if (!text) return null;
  const date = new Date(text);
  return Number.isNaN(date.getTime()) ? null : date;
}

// The YYYY-MM-DD, year, hour and minute of a moment in the report's time zone.
export function localParts(date) {
  const parts = {};
  for (const part of format("parts").formatToParts(date)) parts[part.type] = part.value;
  return {
    hour: Number(parts.hour) % 24,
    minute: Number(parts.minute),
    year: Number(parts.year),
    day: `${parts.year}-${parts.month}-${parts.day}`,
  };
}

function isThisYear(date) {
  return localParts(date).year === localParts(new Date()).year;
}

// "14:05" (a time of today, or where the day is said next to it).
export function formatTime(value) {
  const date = value instanceof Date ? value : parseTime(value);
  return date ? format("time").format(date) : "—";
}

// "14:05" for a moment today in the report's zone, "Mon 14:05" for any other day (for an end that is hours away).
export function formatTimeWithWeekday(value) {
  const date = value instanceof Date ? value : parseTime(value);
  if (!date) return "—";
  if (localParts(date).day === localParts(new Date()).day) return format("time").format(date);
  return format("weekdayTime").format(date);
}

// "14:05:09", for the header clock (the zone is named beside it).
export function formatClock(date) {
  return format("clock").format(date);
}

// "Sat 19 Dec, 14:05", or "Sat 23 May 2025, 14:05" in another year.
export function formatDayTime(value) {
  const date = value instanceof Date ? value : parseTime(value);
  if (!date) return "—";
  return format(isThisYear(date) ? "dayTime" : "dayTimeYear").format(date);
}

// A YYYY-MM-DD date (a calendar day, not a moment: never shifted through a time zone), as "Sat 19 Dec", with the
// year when it is not the current year, or in full ("Saturday 19 December 2026") when `long`.
export function formatDate(text, long) {
  if (!text || !/^\d{4}-\d{2}-\d{2}$/.test(text)) return text || "—";
  const date = new Date(`${text}T12:00:00Z`);
  const sameYear = Number(text.slice(0, 4)) === localParts(new Date()).year;
  const options = long
    ? { timeZone: "UTC", weekday: "long", day: "numeric", month: "long", year: "numeric" }
    : { timeZone: "UTC", weekday: "short", day: "numeric", month: "short", ...(sameYear ? {} : { year: "numeric" }) };
  return new Intl.DateTimeFormat(undefined, options).format(date);
}

export function formatLongToday(date) {
  return format("longDay").format(date);
}

// A moment's day in the report's zone, for the timeline's day lines: "Sat 19 Dec" (with the year in another year).
export function formatDayLabel(date) {
  return format(isThisYear(date) ? "day" : "dayYear").format(date);
}

export function formatDuration(milliseconds) {
  const seconds = Math.max(0, Math.round(milliseconds / 1000));
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  if (days > 0) return `${days} d ${hours} h`;
  if (hours > 0) return `${hours} h ${String(minutes).padStart(2, "0")} min`;
  if (minutes > 0) return `${minutes} min ${String(rest).padStart(2, "0")} s`;
  return `${rest} s`;
}

// "in 3 h 10 min" or "12 min ago".
export function relativeTo(value) {
  const date = value instanceof Date ? value : parseTime(value);
  if (!date) return "";
  const difference = date.getTime() - Date.now();
  return difference >= 0 ? `in ${formatDuration(difference)}` : `${formatDuration(-difference)} ago`;
}

const integerFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const decimalFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
const compactFormat = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });

export function formatCount(value) {
  if (value === null || value === undefined) return "—";
  return integerFormat.format(value);
}

export function formatNumber(value, digits) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  if (digits !== undefined) return Number(value).toFixed(digits);
  return decimalFormat.format(value);
}

export function formatCompact(value) {
  if (value === null || value === undefined) return "—";
  return Math.abs(value) >= 10000 ? compactFormat.format(value) : integerFormat.format(value);
}

export function formatMoney(value) {
  if (value === null || value === undefined) return "—";
  const digits = Math.abs(value) < 10 ? 2 : 0;
  return `$${Number(value).toFixed(digits)}`;
}

export function formatSeconds(value) {
  if (value === null || value === undefined) return "—";
  if (value < 1) return `${Math.round(value * 1000)} ms`;
  if (value < 120) return `${value.toFixed(1)} s`;
  return formatDuration(value * 1000);
}

export function formatPercent(fraction) {
  if (fraction === null || fraction === undefined) return "—";
  return `${Math.round(fraction * 100)}%`;
}

// snake_case words from the API as plain words: "topic_share" -> "topic share".
export function words(text) {
  if (text === null || text === undefined) return "—";
  return String(text).replace(/_/g, " ");
}

// The regular English plural, as core/plurals.py makes it: query -> queries, batch -> batches, paper -> papers.
export function pluralOf(noun) {
  if (/[^aeiou]y$/.test(noun)) return `${noun.slice(0, -1)}ies`;
  if (/(s|x|z|ch|sh)$/.test(noun)) return `${noun}es`;
  return `${noun}s`;
}

// A count with its noun: "1 paper", "3 papers", "0 queries", never a placeholder plural. Irregular nouns pass `pluralForm`.
export function plural(count, singular, pluralForm) {
  return `${formatCount(count)} ${count === 1 ? singular : pluralForm || pluralOf(singular)}`;
}

// A provider that is partly paused, in the words of the API's operation names: "semantic search paused until 14:05;
// other requests continue".
export function describeOperationPauses(pausedOperations) {
  const routes = pausedOperations.map(
    (paused) => `${paused.operation_name || words(paused.operation)} paused until ${formatTime(paused.paused_until)}`,
  );
  return `${routes.join(", ")}; other requests continue`;
}

// An alert's message with the stored UTC time of a pause shown in the report's time zone, like every other time.
export function alertText(alert) {
  const message = String(alert.message || "");
  const until = typeof alert.paused_until === "string" ? alert.paused_until : "";
  return until && message.includes(until) ? message.replace(until, formatDayTime(until)) : message;
}

// How a paper was found, in words: one label per discovery route kind (the part of a route before ":", as
// core/discovery_routes.py names them) and per route family of the coverage table. Unknown kinds show as they are.
const ROUTE_LABELS = {
  "arxiv-feed": "arXiv feed",
  "arxiv-recovery": "arXiv catch-up search",
  "openalex-recent": "OpenAlex recent search",
  history: "historical search",
  "research-branch": "research branch search",
  "zotero-seed": "Zotero seed library",
  "csl-seed": "CSL JSON seed file",
  "topic-example": "topic example paper",
  fixture: "recorded fixture",
  reference: "reference of a read paper",
  "openalex-lookup": "OpenAlex record of a read paper",
  "openalex-citing": "citing works",
  "openalex-semantic": "semantic search",
  "openalex-related": "related works",
  "s2-recommended": "Semantic Scholar recommendations",
  "core-reference": "core references",
  "core-references": "core references",
};

// A route family ("core-references") or route kind in words.
export function routeFamilyLabel(family) {
  const text = String(family || "");
  return Object.hasOwn(ROUTE_LABELS, text) ? ROUTE_LABELS[text] : text;
}

// A discovery route ("core-reference:tpc_…") in words: "core references · team-safety". `topicKeys` maps topic ids
// to keys, for the routes whose detail is a topic.
export function routeLabel(route, topicKeys) {
  const text = String(route || "");
  const colon = text.indexOf(":");
  if (colon < 0) return routeFamilyLabel(text);
  const detail = text.slice(colon + 1);
  const shown = topicKeys && Object.hasOwn(topicKeys, detail) ? topicKeys[detail] : detail;
  return shown ? `${routeFamilyLabel(text.slice(0, colon))} · ${shown}` : routeFamilyLabel(text.slice(0, colon));
}
