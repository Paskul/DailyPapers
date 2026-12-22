// Papers: the catalog as a filterable, sortable table. Filters live in the address (#/papers?topic=...&status=...),
// so a filtered list can be bookmarked and the browser's back button works. On a narrow screen the filter form starts
// folded (it would fill the first screen); it opens when asked, or when the address holds a filter.

import { getJson, query } from "../api.js";
import { ratingMarks } from "../charts.js";
import { button, el, emptyState, externalLink, h, pageLink, renderIfChanged, table } from "../dom.js";
import { formatCount, formatDate, formatNumber, routeLabel, words } from "../format.js";

const STATUSES = ["screened_out", "waiting_input", "queued", "reviewing", "complete", "failed", "noted"];
const STATUS_WORDS = {
  screened_out: "screened out",
  waiting_input: "waiting for text",
  queued: "queued for reading",
  reviewing: "being read",
  complete: "read",
  failed: "failed",
  noted: "noted, not read",
};
const TRIAGE_FILTERS = [
  ["", "any"],
  ["shortlisted", "on a short list"],
  ["rated", "rated by the model"],
  ["waiting", "waiting for a rating"],
];
const NARROW_SCREEN = "(max-width: 760px)";
const SORTS = [
  ["discovered", "newest first"],
  ["fused_score", "fused score (needs a topic)"],
  ["raw_score", "raw score (needs a topic)"],
  ["triage_rating", "abstract rating (needs a topic)"],
];
const FILTER_NAMES = ["q", "topic", "status", "triage", "route", "from", "until", "sort"];
const PAGE_SIZE = 50;
const MAXIMUM_PAGE_SIZE = 200; // the server's largest page

export function statusWord(status) {
  return STATUS_WORDS[status] || words(status);
}

// The first `wanted()` rows again (at least one page), read page after page so that no row is skipped or repeated
// when papers arrived in between. `wanted` is asked again after each page: the list may have grown meanwhile.
export async function reloadPages(loadPage, wanted) {
  let answer = await loadPage(null, Math.min(MAXIMUM_PAGE_SIZE, Math.max(PAGE_SIZE, wanted())));
  let items = answer.items;
  while (answer.next_cursor && items.length < wanted()) {
    answer = await loadPage(answer.next_cursor, Math.min(MAXIMUM_PAGE_SIZE, wanted() - items.length));
    items = items.concat(answer.items);
  }
  return { ...answer, items };
}

export function createPapersView(route) {
  const element = el("div", "view papers");
  element.append(el("h1", "", "Papers"));
  const filterPanel = el("section", "panel filter-panel");
  const filterBox = el("details", "filter-box");
  const filterSummary = el("summary", "", "Filter and order");
  const form = el("form", "filters");
  form.setAttribute("role", "search");
  filterBox.append(filterSummary, form);
  filterPanel.append(filterBox);
  const listPanel = el("section", "panel");
  const summaryRegion = el("p", "subtle list-summary");
  summaryRegion.setAttribute("aria-live", "polite");
  const tableRegion = el("div");
  const moreRegion = el("div");
  listPanel.append(summaryRegion, tableRegion, moreRegion);
  element.append(filterPanel, listPanel);

  const fields = {};
  let filters = filtersFrom(route);
  const loaded = { items: [], nextCursor: null, routes: [], topics: null, topicKeys: {} };

  function field(name, label, control) {
    control.name = name;
    control.id = `filter-${name}`;
    fields[name] = control;
    const labelNode = el("label", "", label);
    labelNode.htmlFor = control.id;
    form.append(h("div", "field", [labelNode, control]));
  }
  function select(options) {
    const node = el("select");
    for (const [value, label] of options) {
      const option = el("option", "", label);
      option.value = value;
      node.append(option);
    }
    return node;
  }
  const search = el("input");
  search.type = "search";
  search.placeholder = "words in the title";
  search.maxLength = 200;
  field("q", "Title", search);
  field("topic", "Topic", select([["", "any topic"]]));
  field("status", "Status", select([["", "any status"], ...STATUSES.map((status) => [status, statusWord(status)])]));
  field("triage", "Abstract triage", select(TRIAGE_FILTERS));
  field("route", "Found by", select([["", "any route"]]));
  const from = el("input");
  from.type = "date";
  field("from", "Found from", from);
  const until = el("input");
  until.type = "date";
  field("until", "until", until);
  field("sort", "Order", select(SORTS));
  const apply = el("button", "primary", "Show");
  apply.type = "submit";
  const reset = button("Clear", () => {
    window.location.hash = "#/papers";
  });
  form.append(h("div", "field actions", [apply, reset]));
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const chosen = {};
    for (const name of FILTER_NAMES) chosen[name] = fields[name].value.trim();
    if (chosen.sort === "discovered") chosen.sort = "";
    if (!chosen.topic && chosen.sort) chosen.sort = "";
    window.location.hash = `#/papers${query(chosen)}`;
  });
  fields.topic.addEventListener("change", updateSortChoices);

  function updateSortChoices() {
    for (const option of fields.sort.options) option.disabled = option.value !== "discovered" && !fields.topic.value;
    if (fields.sort.selectedOptions[0] && fields.sort.selectedOptions[0].disabled) fields.sort.value = "discovered";
  }

  function fillSelect(control, values, anyLabel, labelOf) {
    const current = control.value;
    const wanted = JSON.stringify(values);
    if (control.dataset.values === wanted) return;
    control.dataset.values = wanted;
    control.replaceChildren();
    const any = el("option", "", anyLabel);
    any.value = "";
    control.append(any);
    for (const value of values) {
      const option = el("option", "", labelOf ? labelOf(value) : value);
      option.value = value;
      control.append(option);
    }
    control.value = values.includes(current) ? current : "";
  }

  function showFilters() {
    for (const name of FILTER_NAMES) {
      if (document.activeElement === fields[name]) continue; // never overwrite what is being typed
      fields[name].value = filters[name] || (name === "sort" ? "discovered" : "");
    }
    updateSortChoices();
  }

  async function loadPage(cursor, limit, chosen) {
    const parameters = { ...(chosen || filters), limit, cursor };
    return getJson(`papers${query(parameters)}`);
  }

  async function refresh() {
    if (!loaded.topics) {
      const topics = await getJson("topics");
      loaded.topics = topics.items.map((topic) => topic.topic_key);
      loaded.topicKeys = Object.fromEntries(topics.items.map((topic) => [topic.topic_id, topic.topic_key]));
    }
    fillSelect(fields.topic, loaded.topics, "any topic");
    const asked = filters;
    const answer = await reloadPages(
      (cursor, limit) => loadPage(cursor, limit, asked),
      () => loaded.items.length,
    );
    if (asked !== filters) return; // the filter changed meanwhile: the next refresh asks for the new one
    loaded.items = answer.items;
    loaded.nextCursor = answer.next_cursor;
    fillSelect(fields.route, answer.routes || [], "any route", (route) => routeLabel(route, loaded.topicKeys));
    showFilters();
    render();
  }

  async function loadMore() {
    const cursor = loaded.nextCursor;
    const answer = await loadPage(cursor, PAGE_SIZE);
    if (cursor !== loaded.nextCursor) return; // the list was reloaded or filtered meanwhile: these rows do not fit
    loaded.items = loaded.items.concat(answer.items);
    loaded.nextCursor = answer.next_cursor;
    render();
  }

  function render() {
    const active = FILTER_NAMES.filter((name) => filters[name]).length;
    filterSummary.textContent = active ? `Filter and order (${active} set)` : "Filter and order";
    summaryRegion.textContent = `${formatCount(loaded.items.length)}${loaded.nextCursor ? "+" : ""} ${loaded.items.length === 1 && !loaded.nextCursor ? "paper" : "papers"}${active ? " matching the filter" : ""}.`;
    renderIfChanged(tableRegion, [loaded.items, filters.topic, loaded.topicKeys], () =>
      renderTable(loaded.items, filters, active, loaded.topicKeys),
    );
    moreRegion.replaceChildren();
    if (loaded.nextCursor) {
      const more = button("Load more", () => {
        loadMore().catch(() => {});
      });
      more.dataset.focusKey = "load-more";
      moreRegion.append(more);
    }
  }

  function setRoute(nextRoute) {
    filters = filtersFrom(nextRoute);
    loaded.items = [];
    loaded.nextCursor = null;
    showFilters();
  }

  showFilters();
  const narrow = typeof window.matchMedia === "function" && window.matchMedia(NARROW_SCREEN).matches;
  filterBox.open = !narrow || FILTER_NAMES.some((name) => filters[name]);
  return { title: "Papers", refreshMs: 60000, element, refresh, setRoute };
}

function filtersFrom(route) {
  const filters = {};
  for (const name of FILTER_NAMES) filters[name] = route.params.get(name) || "";
  return filters;
}

function renderTable(items, filters, activeFilters, topicKeys) {
  if (!items.length) {
    return [
      activeFilters
        ? emptyState("No paper matches this filter.", "Clear it to see the whole catalog.")
        : emptyState(
            "The catalog is empty.",
            "Papers appear here after the first collect run (`paperwatch run`, or `paperwatch collect`).",
          ),
    ];
  }
  const withRating =
    filters.sort === "triage_rating" ||
    filters.triage ||
    items.some((item) => item.triage_rating !== undefined && item.triage_rating !== null);
  const columns = [
    ["Title", "title-cell"],
    ["Status", ""],
    [filters.topic ? `Fused (${filters.topic})` : "Best fused", "num"],
    ["Raw", "num"],
  ];
  if (withRating) columns.push([filters.topic ? `Rating (${filters.topic})` : "Best rating", "nowrap"]);
  columns.push(["Published", "nowrap"], ["Found by", ""], ["Readings", "num"], ["Link", ""]);
  const rows = items.map((item) => {
    const link = pageLink(item.title, `papers/${item.paper_id}`);
    link.dataset.focusKey = `paper-${item.paper_id}`;
    const titleCell = [link];
    if (item.promotion_reason) titleCell.push(el("span", "pill", words(item.promotion_reason)));
    if (item.noted) titleCell.push(el("span", "pill noted", "noted, not read"));
    const row = [
      titleCell,
      statusWord(item.status),
      formatNumber(item.best_fused_score, 3),
      formatNumber(item.raw_score, 3),
    ];
    if (withRating) row.push(ratingMarks(item.triage_rating));
    const links = item.links || {};
    row.push(
      formatDate(item.first_published_date),
      item.origin_route ? routeLabel(item.origin_route, topicKeys) : "—",
      formatCount(item.review_count),
      links.arxiv ? externalLink("arXiv", links.arxiv) : links.doi ? externalLink("DOI", links.doi) : "—",
    );
    return row;
  });
  return [table(columns, rows, "Papers")];
}
