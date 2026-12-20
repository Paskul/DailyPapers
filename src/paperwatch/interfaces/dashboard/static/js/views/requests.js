// Requests: what was asked from the dashboard and what became of it. The operator also sees each request's contents
// and result message, unless private text is hidden.

import { getJson, query } from "../api.js";
import { button, code, el, emptyState, h, pageLink, prose, renderIfChanged, statusBadge, table } from "../dom.js";
import { formatDayTime, plural, words } from "../format.js";
import { showPrivate } from "../page.js";

const STATUS_FILTERS = [
  ["", "every request"],
  ["pending", "waiting"],
  ["applied", "applied"],
  ["rejected", "not applied"],
  ["failed", "failed"],
];
const REQUEST_STATES = {
  pending: ["idle", "waiting for the pipeline"],
  applied: ["good", "applied"],
  rejected: ["warning", "not applied"],
  failed: ["critical", "failed"],
};
const KIND_WORDS = {
  topic_add: "add topic",
  topic_edit: "edit topic",
  topic_pause: "pause topic",
  topic_resume: "resume topic",
  topic_archive: "archive topic",
  topic_replace: "replace topic",
  topic_set_priority: "set priority",
  topic_set_expiry: "set end",
  phrase_add: "add phrase",
  phrase_approve: "approve phrase",
  phrase_reject: "reject phrase",
  phrase_retire: "retire phrase",
  paper_feedback: "feedback on paper",
  paper_read_next: "read paper next",
};
const PAGE_SIZE = 50;

export function createRequestsView() {
  const element = el("div", "view requests");
  const filter = el("select");
  filter.id = "request-status";
  for (const [value, label] of STATUS_FILTERS) {
    const option = el("option", "", label);
    option.value = value;
    filter.append(option);
  }
  const filterLabel = el("label", "", "Show");
  filterLabel.htmlFor = filter.id;
  element.append(h("div", "toolbar", [el("h1", "", "Requests"), h("div", "field inline", [filterLabel, filter])]));
  element.append(
    prose(
      "p",
      "subtle",
      "Changes made here wait in the request inbox until the pipeline applies them: within seconds with `paperwatch run`, otherwise when the worker is between jobs, the next collect, work or report starts, or `paperwatch requests apply` runs.",
    ),
  );
  const region = el("div", "panel");
  const moreRegion = el("div");
  element.append(region, moreRegion);
  const loaded = { items: [], nextCursor: null, pendingLimit: null };

  async function refresh() {
    const answer = await getJson(
      `requests${query({ status: filter.value, limit: Math.min(200, Math.max(PAGE_SIZE, loaded.items.length)) })}`,
    );
    loaded.items = answer.items;
    loaded.nextCursor = answer.next_cursor;
    loaded.pendingLimit = answer.pending_limit;
    render();
  }

  function render() {
    const privateShown = showPrivate();
    renderIfChanged(region, [loaded.items, privateShown, filter.value], () =>
      renderRequests(loaded.items, privateShown, filter.value),
    );
    moreRegion.replaceChildren();
    if (loaded.nextCursor) {
      moreRegion.append(
        button("Older requests", () => {
          getJson(`requests${query({ status: filter.value, limit: PAGE_SIZE, cursor: loaded.nextCursor })}`)
            .then((answer) => {
              loaded.items = loaded.items.concat(answer.items);
              loaded.nextCursor = answer.next_cursor;
              render();
            })
            .catch(() => {});
        }),
      );
    }
  }

  filter.addEventListener("change", () => {
    loaded.items = [];
    refresh().catch(() => {});
  });
  return { title: "Requests", refreshMs: 10000, element, refresh };
}

function subjectOf(request) {
  if (request.paper_id) return pageLink(request.paper_id, `papers/${request.paper_id}`);
  if (request.topic_key) return pageLink(request.topic_key, `topics/${request.topic_key}`);
  return "—";
}

function contentsOf(request) {
  const payload = request.payload;
  if (!payload || typeof payload !== "object") return "";
  const shown = Object.entries(payload)
    .filter(([name]) => name !== "topic_key" && name !== "paper_id")
    .map(
      ([name, value]) =>
        `${words(name)}: ${Array.isArray(value) ? value.join(", ") : value === null ? "none" : String(value)}`,
    );
  return shown.join("; ");
}

function renderRequests(items, privateShown, filterValue) {
  if (!items.length) {
    return [
      emptyState(
        filterValue ? "No request with this status." : "Nothing has been asked from the dashboard yet.",
        filterValue
          ? null
          : h("span", "", [
              "Signed in as the operator, you can change topics, phrases and give feedback on papers here; ",
              code("paperwatch requests list"),
              " shows the same list.",
            ]),
      ),
    ];
  }
  const pending = items.filter((request) => request.status === "pending").length;
  const nodes = [];
  if (pending) nodes.push(el("p", "", `${plural(pending, "request")} waiting for the pipeline.`));
  const columns = [
    ["Asked", "nowrap"],
    ["What", ""],
    ["About", ""],
    ["Status", ""],
    ["Applied", "nowrap"],
  ];
  if (privateShown) columns.push(["Contents", ""], ["Result", ""]);
  const rows = items.map((request) => {
    const [kind, word] = REQUEST_STATES[request.status] || ["idle", request.status];
    const row = [
      formatDayTime(request.requested_at),
      KIND_WORDS[request.kind] || words(request.kind),
      subjectOf(request),
      statusBadge(kind, word),
      request.applied_at ? formatDayTime(request.applied_at) : "—",
    ];
    if (privateShown) row.push(el("span", "private-text", contentsOf(request)), request.result_message || "");
    return row;
  });
  nodes.push(table(columns, rows, "Requests"));
  return nodes;
}
