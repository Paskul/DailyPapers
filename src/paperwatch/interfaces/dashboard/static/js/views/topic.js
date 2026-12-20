// One topic: phrases (approve, reject, retire, add), the abstract-triage short list, example papers, history,
// coverage per route and phrase, the learned fusion, and for the operator the forms to edit, pause, resume, archive,
// replace, and set priority or end. The controls follow the topic's state as soon as a poll shows it changed (a
// paused topic offers "Resume"), and keep their status lines, so "Applied" stays visible after the change.

import { ApiError, getJson } from "../api.js";
import { ratingMarks } from "../charts.js";
import { button, el, emptyState, facts, h, pageLink, renderIfChanged, section, statusBadge, table } from "../dom.js";
import { formatCount, formatDate, formatDayTime, formatNumber, plural, routeFamilyLabel, words } from "../format.js";
import { showControls, showPrivate } from "../page.js";
import { confirmOutbound, statusLine, submitRequest } from "../writes.js";
import { buildEditTopicForm, buildOneFieldForm, buildReplaceTopicForm, input } from "./topic_forms.js";
import { topicBadge, topicFunnel } from "./topics.js";

const PHRASE_STATES = {
  proposed: ["warning", "suggested"],
  approved: ["good", "approved"],
  rejected: ["idle", "rejected"],
  retired: ["idle", "retired"],
};
const PHRASE_ORDER = ["proposed", "approved", "retired", "rejected"];
const COVERAGE_STATES = {
  ran: ["good", "ran"],
  idle: ["idle", "idle"],
  blocked: ["warning", "blocked"],
  off: ["idle", "off"],
};
const INCLUSION_WORDS = { top: "top of the ranking", new_release: "new release", exploration: "exploration sample" };
const PHRASE_LEAVES = "This phrase will be sent to the paper providers as a search, from this machine:";

export function createTopicView(route) {
  const element = el("div", "view topic");
  let reference = route.param;
  const headerRegion = el("div");
  const actionsRegion = el("div");
  const phrasesPanel = section("Search phrases", "panel");
  const phraseNotice = el("p", "notice phrase-notice");
  const phraseFormRegion = el("div");
  const phrasesRegion = el("div");
  phrasesPanel.append(phraseNotice, phraseFormRegion, phrasesRegion);
  const triageRegion = el("div");
  const coverageRegion = el("div");
  const seedsRegion = el("div");
  const historyRegion = el("div");
  const formsRegion = el("div");
  element.append(
    headerRegion,
    actionsRegion,
    phrasesPanel,
    triageRegion,
    coverageRegion,
    seedsRegion,
    historyRegion,
    formsRegion,
  );
  let formsFor = null;
  let editForm = null;
  let actions = null;
  let knownTopicId = null;
  const phraseStatus = statusLine();

  async function load() {
    try {
      return await getJson(`topics/${encodeURIComponent(reference)}`);
    } catch (error) {
      // A topic archived (or replaced under a new key) from this page is no longer found by its key: follow it by id.
      if (error instanceof ApiError && error.status === 404 && knownTopicId && reference !== knownTopicId) {
        reference = knownTopicId;
        return getJson(`topics/${encodeURIComponent(reference)}`);
      }
      throw error;
    }
  }

  async function refresh() {
    let topic;
    try {
      topic = await load();
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        renderIfChanged(headerRegion, "missing", () => [
          el("h1", "", "No such topic"),
          h("p", "empty-state", [
            `There is no active or paused topic ${reference}.`,
            " ",
            pageLink("All topics", "topics"),
          ]),
        ]);
        phrasesPanel.hidden = true;
        return;
      }
      throw error;
    }
    knownTopicId = topic.topic_id;
    phrasesPanel.hidden = false;
    const controls = showControls() && topic.status !== "archived";
    const privateShown = showPrivate();
    renderIfChanged(
      headerRegion,
      [
        topic.topic_key,
        topic.status,
        topic.priority,
        topic.expires_on,
        topic.revision,
        topic.funnel,
        topic.arxiv_categories,
        privateShown ? topic.question : null,
      ],
      () => renderHeader(topic, privateShown),
    );
    phraseNotice.textContent = topic.phrase_notice || "An approved phrase is sent to the paper providers as a search.";
    const formsKey = `${topic.topic_id}:${showControls()}:${privateShown}`;
    if (formsFor !== formsKey) {
      formsFor = formsKey;
      actions = showControls() ? buildActions(topic) : null;
      actionsRegion.replaceChildren(...(actions ? [actions.panel] : []));
      phraseFormRegion.replaceChildren(...(showControls() ? [renderPhraseForm(topic), phraseStatus] : []));
      editForm = showControls() && privateShown ? buildEditTopicForm(topic.topic_key) : null;
      formsRegion.replaceChildren(...(showControls() ? renderForms(topic, editForm) : []));
    }
    if (actions) actions.update(topic);
    phraseFormRegion.hidden = !controls;
    formsRegion.hidden = !controls;
    if (editForm) editForm.prefill(topic);
    renderIfChanged(phrasesRegion, [topic.phrases, controls], () => renderPhrases(topic, controls, phraseStatus));
    renderIfChanged(triageRegion, topic.triage || null, () => renderTriage(topic));
    renderIfChanged(coverageRegion, [topic.coverage, topic.fusion_fit], () => renderCoverage(topic));
    renderIfChanged(seedsRegion, [privateShown ? topic.example_papers : null, privateShown], () =>
      renderSeeds(topic, privateShown),
    );
    renderIfChanged(historyRegion, [topic.revisions, privateShown], () => renderHistory(topic, privateShown));
  }

  return { title: "Topic", refreshMs: 30000, element, refresh };
}

function renderHeader(topic, privateShown) {
  const nodes = [h("h1", "", [`Topic ${topic.topic_key} `, topicBadge(topic.status)])];
  nodes.push(
    facts([
      ["Priority", formatNumber(topic.priority)],
      ["Ends on", topic.expires_on ? formatDate(topic.expires_on) : "never"],
      ["Revision", String(topic.revision)],
      ["arXiv categories", (topic.arxiv_categories || []).join(", ") || "none"],
      ["Created", formatDayTime(topic.created_at)],
      [
        "Replaces",
        topic.replaces_topic_id ? pageLink(topic.replaces_topic_id, `topics/${topic.replaces_topic_id}`) : null,
      ],
    ]),
  );
  if (privateShown && typeof topic.question === "string") {
    nodes.push(
      h("div", "private-block", [
        el("h2", "small-heading", "Question (private)"),
        el("p", "private-text question", topic.question),
      ]),
    );
  }
  nodes.push(topicFunnel(topic.funnel));
  return nodes;
}

// The state controls, built once per topic. `update` makes them follow the topic's current state: the button row
// offers what the state allows, and the fields show the stored values unless the operator is editing them. The
// status line stays, so the outcome of the last change remains readable after the controls changed.
function buildActions(initialTopic) {
  const topicKey = initialTopic.topic_key;
  const panel = section("Change this topic", "panel controls-panel");
  const status = statusLine();
  const buttonRow = el("div", "button-row");
  const stateLine = el("p", "subtle");
  const buttons = [];
  let shownStatus = null;
  let busy = false;
  const send = (kind) => {
    busy = true;
    return submitRequest(kind, { topic_key: topicKey }, status, buttons).finally(() => {
      busy = false;
    });
  };
  const priority = input("number");
  priority.min = "0.1";
  priority.max = "100";
  priority.step = "any";
  const priorityForm = buildOneFieldForm("Priority", priority, "Set the priority", (value) => {
    const number = Number(value);
    if (!value || !(number > 0) || number > 100) return "The priority must be above 0 and at most 100.";
    if (number === Number(priority.dataset.stored)) return "That is the priority already.";
    return { kind: "topic_set_priority", payload: { topic_key: topicKey, priority: number } };
  });
  const expiry = input("date");
  const expiryForm = buildOneFieldForm(
    "Ends on",
    expiry,
    "Set the end",
    (value) => {
      if (value === (expiry.dataset.stored || ""))
        return value ? "The topic ends on that day already." : "The topic has no end already.";
      return { kind: "topic_set_expiry", payload: { topic_key: topicKey, expires_on: value || null } };
    },
    "Empty: the topic never ends.",
  );
  panel.append(stateLine, buttonRow, status, priorityForm.element, expiryForm.element);

  // A field follows the stored value unless it is focused or holds an edit the operator has not sent yet.
  function follow(control, value) {
    const stored = value === null || value === undefined ? "" : String(value);
    if (document.activeElement === control) return;
    if (control.value !== (control.dataset.stored ?? control.value) && control.value !== stored) return;
    control.value = stored;
    control.dataset.stored = stored;
  }

  function update(topic) {
    follow(priority, topic.priority);
    follow(expiry, topic.expires_on);
    const archived = topic.status === "archived";
    priorityForm.element.hidden = archived;
    expiryForm.element.hidden = archived;
    if (topic.status === shownStatus) return;
    shownStatus = topic.status;
    stateLine.textContent = archived
      ? "This topic is archived: it is no longer searched or ranked, and cannot be changed here."
      : `This topic is ${topic.status}.`;
    buttons.length = 0;
    if (topic.status === "active") buttons.push(button("Pause", () => send("topic_pause")));
    if (topic.status === "paused") buttons.push(button("Resume", () => send("topic_resume"), "primary"));
    if (!archived) {
      buttons.push(
        button(
          "Archive…",
          () => {
            if (
              window.confirm(`Archive ${topicKey}? It is no longer searched or ranked; its data stays in the database.`)
            )
              send("topic_archive");
          },
          "danger",
        ),
      );
    }
    buttons.forEach((control, index) => {
      control.dataset.focusKey = `topic-action-${index}`;
      control.disabled = busy;
    });
    buttonRow.replaceChildren(...buttons);
  }

  update(initialTopic);
  return { panel, update };
}

function renderPhraseForm(topic) {
  const phrase = input("text", 200);
  phrase.autocomplete = "off";
  return buildOneFieldForm(
    "New phrase",
    phrase,
    "Add and approve",
    (value) => {
      if (!value) return "Type a phrase first.";
      const text = value.replace(/\s+/g, " ");
      return {
        kind: "phrase_add",
        payload: { topic_key: topic.topic_key, phrase: text },
        clear: true,
        outbound: [text],
      };
    },
    "Approved at once: you see exactly what will be sent to the paper providers before it is sent.",
  ).element;
}

function renderPhrases(topic, controls, status) {
  const phrases = (topic.phrases || [])
    .slice()
    .sort((left, right) => PHRASE_ORDER.indexOf(left.status) - PHRASE_ORDER.indexOf(right.status));
  if (!phrases.length)
    return [
      emptyState("No search phrases.", controls ? "Add one above: it becomes a search at the paper providers." : null),
    ];
  const columns = [
    ["Phrase", ""],
    ["Status", ""],
    ["Why it was suggested", ""],
    ["Decided", "nowrap"],
  ];
  if (controls) columns.push(["", "actions-cell"]);
  const rows = phrases.map((phrase) => {
    const [kind, word] = PHRASE_STATES[phrase.status] || ["idle", phrase.status];
    const why = [];
    if (phrase.suggestion_reason) why.push(phrase.suggestion_reason);
    if (phrase.suggested_from_paper_id) {
      why.push(
        " (from ",
        pageLink(
          phrase.suggested_from_title || phrase.suggested_from_paper_id,
          `papers/${phrase.suggested_from_paper_id}`,
        ),
        ")",
      );
    }
    if (!why.length) why.push(words(phrase.origin));
    const row = [
      el("span", "phrase", phrase.phrase),
      statusBadge(kind, word),
      why,
      phrase.decided_at ? formatDayTime(phrase.decided_at) : "—",
    ];
    if (controls) {
      const actions = [];
      const send = (kind) =>
        submitRequest(kind, { topic_key: topic.topic_key, phrase: phrase.phrase }, status, actions);
      if (phrase.status === "proposed") {
        const approve = button(
          "Approve…",
          () => confirmOutbound(status, PHRASE_LEAVES, [phrase.phrase], () => send("phrase_approve"), actions),
          "primary",
        );
        approve.setAttribute("aria-label", `Approve “${phrase.phrase}”: it will be sent to the paper providers`);
        approve.title = "It will be sent to the paper providers as a search";
        actions.push(
          approve,
          button("Reject", () => send("phrase_reject")),
        );
      } else if (phrase.status === "approved") {
        actions.push(button("Retire", () => send("phrase_retire")));
      }
      actions.forEach((action, index) => {
        action.dataset.focusKey = `phrase-${phrase.query_id}-${index}`;
      });
      const cell = h("span", "button-row", actions);
      if (phrase.status === "proposed") cell.append(el("span", "field-help", "approving sends it to the providers"));
      row.push(cell);
    }
    return row;
  });
  return [table(columns, rows, "Search phrases")];
}

function renderTriage(topic) {
  const triage = topic.triage;
  if (!triage) return [];
  const panel = section("Abstract triage", "panel");
  const ratings = Object.entries(triage.rated_by_rating || {})
    .filter(([, count]) => count)
    .map(([rating, count]) => `${count} rated ${rating}`)
    .join(", ");
  panel.append(
    el(
      "p",
      "lead",
      `The model rates the abstracts on this topic's short list before any is read: ${plural(triage.listed, "paper")} listed, ` +
        `${formatCount(triage.rated)} rated, ${formatCount(triage.waiting)} waiting for a rating.`,
    ),
  );
  panel.append(
    facts([
      [
        "Short list",
        `${formatCount(triage.top)} from the top of the ranking, ${formatCount(triage.new_releases)} new releases, ${formatCount(triage.exploration)} exploration sample, of a pool of ${formatCount(triage.pool_size)}`,
      ],
      ["Ratings", ratings || "none yet"],
      ["Waiting since", triage.waiting && triage.waiting_since ? formatDayTime(triage.waiting_since) : null],
      [
        "Given up",
        triage.given_up ? `${plural(triage.given_up, "paper")} offered three times without a usable answer` : null,
      ],
      [
        "Reading slots kept open",
        triage.slots_awaiting_ratings
          ? `${formatCount(triage.slots_awaiting_ratings)}: filled by a follow-up collect once the new abstracts are rated`
          : null,
      ],
      [
        "Empty reading slots",
        `${formatCount(triage.empty_slots)} at the last collect (${formatDayTime(triage.marked_at)})`,
      ],
      [
        "Fallback",
        triage.fell_back ? "the last collect promoted by the fused order: the ratings waited too long" : null,
      ],
      ["Triage job", triage.job_open ? "queued or running" : null],
    ]),
  );
  const items = triage.short_list || [];
  if (!items.length) {
    panel.append(el("p", "subtle", "The short list is empty."));
    return [panel];
  }
  panel.append(
    table(
      [
        ["Paper", "title-cell"],
        ["On the list as", ""],
        ["Rank", "num"],
        ["Rating", "nowrap"],
      ],
      items.map((item) => [
        pageLink(item.title || item.paper_id, `papers/${item.paper_id}`),
        INCLUSION_WORDS[item.inclusion] || words(item.inclusion),
        String(item.fused_rank),
        item.rating === null || item.rating === undefined ? "waiting" : ratingMarks(item.rating),
      ]),
      "Short list",
    ),
  );
  panel.append(
    pageLink(
      "These papers in the paper list, by rating",
      `papers?topic=${encodeURIComponent(topic.topic_key)}&sort=triage_rating`,
    ),
  );
  return [panel];
}

function renderCoverage(topic) {
  const panel = section("Coverage", "panel");
  const coverage = topic.coverage || [];
  if (!coverage.length) {
    panel.append(el("p", "subtle", "Not searched yet: coverage appears after the next collect run."));
  } else {
    panel.append(
      table(
        [
          ["Search", ""],
          ["Route", ""],
          ["State", ""],
          ["Last run", "nowrap"],
          ["Returned", "num"],
          ["New", "num"],
          ["Progress", ""],
          ["Why it stopped", ""],
        ],
        coverage.map((entry) => {
          const [kind, word] = COVERAGE_STATES[entry.outcome] || ["idle", entry.outcome];
          const progress = entry.plan_progress;
          let progressText = "—";
          if (progress && typeof progress === "object") {
            progressText = progress.candidate_budget
              ? `${formatCount(progress.candidates_admitted)} of ${formatCount(progress.candidate_budget)}`
              : words(progress.coverage_status || "");
          }
          const leftOut = Object.entries(entry.left_out_by_reason || {});
          const stopped = [entry.stop_reason ? words(entry.stop_reason) : ""];
          if (leftOut.length)
            stopped.push(` left out: ${leftOut.map(([reason, count]) => `${words(reason)} ${count}`).join(", ")}`);
          return [
            entry.public_value || "—",
            entry.route_family ? routeFamilyLabel(entry.route_family) : entry.coverage_key,
            statusBadge(kind, word),
            entry.last_run_at ? formatDayTime(entry.last_run_at) : "never",
            formatCount(entry.records_returned),
            formatCount(entry.new_records),
            progressText,
            stopped.join("").trim() || "—",
          ];
        }),
        "Coverage per route and phrase",
      ),
    );
  }
  const fit = topic.fusion_fit;
  if (fit) {
    panel.append(el("h3", "", "How the signals are combined"));
    panel.append(
      facts([
        ["Decision", words(fit.decision)],
        ["Why", fit.decision_reason],
        [
          "Labels counted",
          `${formatCount(fit.relevant_labels)} relevant, ${formatCount(fit.not_relevant_labels)} not relevant (assessed readings, your verdicts, example papers and abstract ratings; each paper once), and ${formatCount(fit.weak_negatives)} weak negatives that train but do not count`,
        ],
        ["Fitted", fit.fitted_at ? formatDayTime(fit.fitted_at) : null],
        [
          "Quality learned / default",
          fit.learned_quality === null
            ? null
            : `${formatNumber(fit.learned_quality, 3)} / ${formatNumber(fit.default_quality, 3)}`,
        ],
      ]),
    );
  }
  return [panel];
}

function renderSeeds(topic, privateShown) {
  if (!privateShown || !Array.isArray(topic.example_papers)) return [];
  const panel = section("Example papers (private)", "panel");
  if (!topic.example_papers.length) {
    panel.append(el("p", "subtle", "No example papers. Mark a paper “Use as example paper” on its page to add one."));
  } else {
    const list = el("ul", "plain-list private-text");
    for (const identifier of topic.example_papers) list.append(el("li", "", identifier));
    panel.append(list);
  }
  return [panel];
}

function renderHistory(topic, privateShown) {
  const panel = section("History", "panel");
  const revisions = (topic.revisions || []).slice().reverse();
  if (!revisions.length) {
    panel.append(el("p", "subtle", "No revisions."));
    return [panel];
  }
  const columns = [
    ["Revision", "num"],
    ["When", "nowrap"],
    ["By", ""],
    ["Categories", ""],
  ];
  if (privateShown) columns.push(["Note", ""], ["Question", ""]);
  panel.append(
    table(
      columns,
      revisions.map((revision) => {
        const row = [
          String(revision.revision),
          formatDayTime(revision.created_at),
          revision.created_by,
          (revision.arxiv_categories || []).join(", "),
        ];
        if (privateShown)
          row.push(
            el("span", "private-text", revision.change_note || "—"),
            el("span", "private-text", revision.question || ""),
          );
        return row;
      }),
      "Revisions",
    ),
  );
  return [panel];
}

function renderForms(topic, editForm) {
  const nodes = [];
  if (editForm) {
    const panel = section("Edit", "panel");
    panel.append(editForm.form);
    nodes.push(panel);
  } else {
    nodes.push(section("Edit", "panel"));
    nodes[0].append(el("p", "subtle", "Show private text to edit the question."));
  }
  const replace = section("Replace", "panel");
  const details = el("details");
  details.append(el("summary", "", "Replace this topic with a new one…"), buildReplaceTopicForm(topic.topic_key));
  replace.append(details);
  nodes.push(replace);
  return nodes;
}
