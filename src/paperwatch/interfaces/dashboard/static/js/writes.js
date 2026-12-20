// Making a change: post a request to the inbox and follow it until the pipeline has applied or refused it. Every
// write the page offers goes through `submitRequest`, so each one behaves the same way:
//   1. a write that sends text off this machine (a search phrase) first shows exactly what will be sent and waits
//      for "Send" (`confirmOutbound`);
//   2. its buttons are disabled from the click until the request is settled;
//   3. its status line says "Sending…", then "Queued…", then "Applied" or "Not applied" with the reason; once the
//      request is queued, the form's fields are cleared (`onQueued`), so the text is not sent twice by mistake;
//   4. once settled, the view is refreshed (setAfterApplied), so it shows the new state without a reload.
// The result message is operator text: it is shown only while private text is shown.

import { ApiError, getRequest, loadSession, postRequest } from "./api.js";
import { append, button, el, h, withCode } from "./dom.js";
import { showPrivate } from "./page.js";

const POLL_MS = 3000;
const HINT_AFTER_MS = 45000;
const GIVE_UP_AFTER_MS = 30 * 60 * 1000;
let afterSettled = () => {};

// Called after a request was applied or refused, so the view can show the state the pipeline left.
export function setAfterApplied(callback) {
  afterSettled = callback;
}

// A live status line for one control (role="status", read out by screen readers).
export function statusLine() {
  const node = el("p", "write-status");
  node.setAttribute("role", "status");
  node.hidden = true;
  return node;
}

function say(node, text, kind) {
  node.hidden = false;
  node.className = `write-status ${kind || ""}`.trim();
  node.replaceChildren();
  append(node, withCode(text));
}

export function sayError(node, text) {
  say(node, text, "error");
}

export function describeError(error) {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Your session has ended: sign in again, then repeat this.";
    if (error.status === 403) return `Refused: ${error.message}. Reload the page if this repeats.`;
    if (error.status === 429) return `Not now: ${error.message}. Wait a little before trying again.`;
    if (error.status === 503)
      return `The dashboard cannot reach paperwatch's data right now (${error.message}). Try again shortly.`;
    return `Refused: ${error.message}`;
  }
  return "No answer from the dashboard: the request may or may not have arrived. Look in Requests before repeating it.";
}

function setDisabled(controls, disabled) {
  for (const control of controls) control.disabled = disabled;
}

// Show what will leave this machine and send it only after "Send". `items` are the exact texts (shown as text).
export function confirmOutbound(node, sentence, items, onSend, controls) {
  const disabled = controls || [];
  setDisabled(disabled, true);
  node.hidden = false;
  node.className = "write-status confirm";
  const list = el("ul", "outbound-list");
  for (const item of items) list.append(el("li", "outbound-item", item));
  const cancel = button("Cancel", () => {
    node.replaceChildren();
    node.hidden = true;
    setDisabled(disabled, false);
  });
  const send = button(
    "Send",
    () => {
      send.disabled = true;
      cancel.disabled = true;
      onSend();
    },
    "primary",
  );
  node.replaceChildren(el("span", "", sentence), list, h("span", "button-row", [send, cancel]));
  send.focus();
}

// Post (kind, payload) and report its progress in `node`. `controls` stay disabled until the request is settled;
// `onQueued` runs once the inbox has accepted the request (the form clears what was typed).
// Resolves to "applied", "rejected", "failed", or "" when it was not sent or is still pending after a long wait.
export async function submitRequest(kind, payload, node, controls, onQueued) {
  const disabled = controls || [];
  setDisabled(disabled, true);
  say(node, "Sending…", "pending");
  let request;
  try {
    request = await postRequest(kind, payload);
  } catch (error) {
    say(node, describeError(error), "error");
    if (error instanceof ApiError && (error.status === 401 || error.status === 403)) loadSession().catch(() => {});
    setDisabled(disabled, false);
    return "";
  }
  say(node, "Queued: waiting for the pipeline to apply it.", "pending");
  if (onQueued) onQueued();
  const outcome = await followRequest(request, node);
  setDisabled(disabled, false);
  if (outcome) afterSettled();
  return outcome;
}

async function followRequest(request, node) {
  const startedAt = Date.now();
  let current = request;
  while (current.status === "pending") {
    if (Date.now() - startedAt > GIVE_UP_AFTER_MS) {
      say(node, "Still queued after half an hour. Requests shows what becomes of it.", "pending");
      return "";
    }
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    if (document.hidden) continue;
    try {
      current = await getRequest(current.request_id);
    } catch {
      continue; // the server is briefly unreachable: keep waiting
    }
    if (current.status === "pending" && Date.now() - startedAt > HINT_AFTER_MS) {
      say(
        node,
        "Queued, not applied yet. `paperwatch run` applies requests within seconds; otherwise the worker between " +
          "jobs, the next collect, work or report, or `paperwatch requests apply` does.",
        "pending",
      );
    }
  }
  const message = current.result_message;
  if (current.status === "applied") {
    say(node, showPrivate() && message ? `Applied: ${message}` : "Applied.", "done");
    return "applied";
  }
  const word = current.status === "rejected" ? "Not applied" : "Failed";
  if (!message) say(node, `${word}. The pipeline gave no reason; Requests lists it.`, "error");
  else if (showPrivate()) say(node, `${word}: ${message}`, "error");
  else
    say(
      node,
      `${word}. The reason is hidden with the private text; Requests shows it when private text is shown.`,
      "error",
    );
  return current.status === "rejected" ? "rejected" : "failed";
}
