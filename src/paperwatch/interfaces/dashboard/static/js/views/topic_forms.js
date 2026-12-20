// The operator's topic forms: add, edit, replace. Each is built once and keeps what was typed across polls. A form
// posts a request to the inbox; the pipeline applies it with the same checks as `paperwatch topic ...`. A form that
// carries search phrases shows them first, because they are sent to the paper providers (writes.confirmOutbound).

import { el, h } from "../dom.js";
import { confirmOutbound, sayError, statusLine, submitRequest } from "../writes.js";

export const PHRASES_LEAVE = "These search phrases will be sent to the paper providers, from this machine:";

// Send the request, after showing the phrases it would send to the paper providers (if any).
export function sendWithPhrasePreview(kind, payload, phrases, status, controls, onQueued) {
  if (!phrases.length) return submitRequest(kind, payload, status, controls, onQueued);
  return new Promise((resolve) => {
    confirmOutbound(
      status,
      PHRASES_LEAVE,
      phrases,
      () => {
        submitRequest(kind, payload, status, controls, onQueued).then(resolve);
      },
      controls,
    );
  });
}

let formCounter = 0;

function field(form, label, control, help) {
  formCounter += 1;
  control.id = `topic-form-${formCounter}`;
  const labelNode = el("label", "", label);
  labelNode.htmlFor = control.id;
  const wrapper = h("div", "field", [labelNode, control]);
  if (help) {
    const helpNode = el("p", "field-help", help);
    helpNode.id = `${control.id}-help`;
    control.setAttribute("aria-describedby", helpNode.id);
    wrapper.append(helpNode);
  }
  form.append(wrapper);
  return control;
}

export function input(type, maxLength) {
  const node = el("input");
  node.type = type || "text";
  if (maxLength) node.maxLength = maxLength;
  return node;
}

function textarea(rows, maxLength) {
  const node = el("textarea");
  node.rows = rows;
  node.maxLength = maxLength;
  return node;
}

// "a, b\nc" -> ["a", "b", "c"]
function listOf(text, separator) {
  return text
    .split(separator)
    .map((item) => item.trim())
    .filter(Boolean);
}

const PHRASE_HELP = "One search phrase per line. Phrases are sent to the paper providers as searches.";
const CATEGORY_HELP = "arXiv categories, separated by commas, e.g. cs.LG, stat.ML.";
const QUESTION_HELP = "What you want to read about, in a few sentences. Private: only you see it here.";

// The fields a new topic and a replacement share. Returns {form, read()} where read() gives the payload's fields.
function topicFields(form, withKey) {
  const fields = {};
  if (withKey) {
    fields.key = field(form, "Key", input("text", 64), "Lowercase letters, digits and -, e.g. battery-health.");
    fields.key.required = true;
    fields.key.pattern = "[a-z0-9][a-z0-9-]*";
    fields.key.autocomplete = "off";
  }
  fields.question = field(form, "Question", textarea(4, 4000), QUESTION_HELP);
  fields.question.required = true;
  fields.categories = field(form, "arXiv categories", input("text", 400), CATEGORY_HELP);
  fields.phrases = field(form, "Search phrases", textarea(3, 2000), PHRASE_HELP);
  fields.priority = field(
    form,
    "Priority",
    input("number"),
    "Above 0 and at most 100; a topic with priority 2 gets twice the reading slots of one with 1.",
  );
  fields.priority.min = "0.1";
  fields.priority.max = "100";
  fields.priority.step = "any";
  fields.expires = field(form, "Ends on", input("date"), "Optional: the topic stops being searched after this day.");
  fields.note = field(form, "Change note", input("text", 500), "Optional, kept in the topic's history.");
  return fields;
}

function readTopicFields(fields) {
  const payload = { question: fields.question.value.trim() };
  const categories = listOf(fields.categories.value, ",");
  if (categories.length) payload.arxiv_categories = categories;
  const phrases = listOf(fields.phrases.value, "\n");
  if (phrases.length) payload.public_queries = phrases;
  if (fields.priority.value) payload.priority = Number(fields.priority.value);
  if (fields.expires.value) payload.expires_on = fields.expires.value;
  if (fields.note.value.trim()) payload.change_note = fields.note.value.trim();
  return payload;
}

function clearFields(fields) {
  for (const control of Object.values(fields)) control.value = "";
}

export function buildAddTopicForm() {
  const form = el("form", "stacked-form");
  const fields = topicFields(form, true);
  const status = statusLine();
  const submit = el("button", "primary", "Add the topic");
  submit.type = "submit";
  form.append(h("div", "field actions", [submit]), status);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const payload = { topic_key: fields.key.value.trim(), ...readTopicFields(fields) };
    sendWithPhrasePreview("topic_add", payload, payload.public_queries || [], status, [submit], () =>
      clearFields(fields),
    );
  });
  return form;
}

// Edit the question and categories. `prefill` is called with the topic once its data is known.
export function buildEditTopicForm(topicKey) {
  const form = el("form", "stacked-form");
  const question = field(form, "Question", textarea(4, 4000), QUESTION_HELP);
  const categories = field(form, "arXiv categories", input("text", 400), CATEGORY_HELP);
  const note = field(form, "Change note", input("text", 500), "Optional, kept in the topic's history.");
  const status = statusLine();
  const submit = el("button", "primary", "Save the changes");
  submit.type = "submit";
  form.append(h("div", "field actions", [submit]), status);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const payload = { topic_key: topicKey };
    if (question.value.trim() && question.value.trim() !== question.dataset.original)
      payload.question = question.value.trim();
    const categoryList = listOf(categories.value, ",");
    if (categories.value.trim() !== (categories.dataset.original || "")) payload.arxiv_categories = categoryList;
    if (note.value.trim()) payload.change_note = note.value.trim();
    if (!payload.question && !payload.arxiv_categories) {
      sayError(status, "Nothing changed: edit the question or the categories first.");
      return;
    }
    // Once queued, what was typed is the request: the note is cleared and the fields follow the stored values again.
    submitRequest("topic_edit", payload, status, [submit], () => {
      note.value = "";
      question.dataset.original = question.value;
      categories.dataset.original = categories.value;
    });
  });
  // Fill in the current values, unless the operator has started typing.
  function prefill(topic) {
    if (
      typeof topic.question === "string" &&
      document.activeElement !== question &&
      question.value === (question.dataset.original || "")
    ) {
      question.value = topic.question;
      question.dataset.original = topic.question;
    }
    const categoryText = (topic.arxiv_categories || []).join(", ");
    if (document.activeElement !== categories && categories.value === (categories.dataset.original || "")) {
      categories.value = categoryText;
      categories.dataset.original = categoryText;
    }
  }
  return { form, prefill };
}

// Replace: archive this topic and start a new one. Asks for confirmation and says what happens to the old data.
export function buildReplaceTopicForm(topicKey) {
  const form = el("form", "stacked-form");
  form.append(
    el(
      "p",
      "warning-text",
      "Replacing archives this topic and starts a new one in one step. The old topic's scores, readings, feedback " +
        "and history stay in the database, but none of them is used for the new topic: it starts from nothing, " +
        "with its own id, and is searched and ranked from the next collect run.",
    ),
  );
  const newKey = field(form, "New key (optional)", input("text", 64), `Leave empty to keep ${topicKey}.`);
  newKey.pattern = "[a-z0-9][a-z0-9-]*";
  const fields = topicFields(form, false);
  const confirmBox = el("input");
  confirmBox.type = "checkbox";
  confirmBox.id = `replace-confirm-${topicKey}`;
  const confirmLabel = el(
    "label",
    "checkbox-label",
    `I understand that ${topicKey} is archived and its data is not carried over.`,
  );
  confirmLabel.htmlFor = confirmBox.id;
  form.append(h("div", "field checkbox", [confirmBox, confirmLabel]));
  const status = statusLine();
  const submit = el("button", "danger", "Replace the topic");
  submit.type = "submit";
  form.append(h("div", "field actions", [submit]), status);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!confirmBox.checked) {
      sayError(status, "Tick the confirmation first.");
      confirmBox.focus();
      return;
    }
    const payload = { topic_key: topicKey, ...readTopicFields(fields) };
    if (newKey.value.trim()) payload.new_topic_key = newKey.value.trim();
    sendWithPhrasePreview("topic_replace", payload, payload.public_queries || [], status, [submit], () => {
      clearFields(fields);
      newKey.value = "";
      confirmBox.checked = false;
    });
  });
  return form;
}

// A small form with one field and a button (priority, end date, a new phrase). `makeRequest` returns
// {kind, payload, clear, outbound} or a sentence saying what is wrong; `outbound` lists texts sent off this machine.
export function buildOneFieldForm(label, control, buttonLabel, makeRequest, help) {
  const form = el("form", "inline-form");
  field(form, label, control, help);
  const status = statusLine();
  const submit = el("button", "", buttonLabel);
  submit.type = "submit";
  form.append(h("div", "field actions", [submit]));
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const request = makeRequest(control.value.trim());
    if (typeof request === "string") {
      sayError(status, request);
      return;
    }
    if (!request) return;
    sendWithPhrasePreview(request.kind, request.payload, request.outbound || [], status, [submit, control], () => {
      if (request.clear) control.value = "";
    });
  });
  return { element: h("div", "one-field", [form, status]), control };
}
