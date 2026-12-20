// Talking to the dashboard's own API (docs/DASHBOARD_API.md). Relative addresses only. The session's secret (from
// the sign-in answer, or offered by the session answer to a proved Tailscale login) is kept in sessionStorage under
// one key, the one value the page stores besides display preferences: this tab keeps it across a reload, other
// origins never see it, and it goes with every request as a header, because the cookie alone reads as a viewer. Wall
// mode never sends it, so a wall screen always reads what a viewer reads. Any answer 401 or 403 makes the page read
// the session again, so a session that ended, or sign-in switched on or off, shows without a reload.

import { setTimeZone } from "./format.js";
import { isWallMode } from "./page.js";

const API = "/api/v1/";
const SESSION_RECHECK_GAP_MS = 5000;
const SECRET_HEADER = "X-Paperwatch-Csrf";
const SECRET_KEY = "paperwatch-session-secret";
const SECRET_SHAPE = /^[0-9a-f]{64}$/;
let sessionRecheckAt = 0;

function storedSecret() {
  try {
    const value = sessionStorage.getItem(SECRET_KEY);
    return value && SECRET_SHAPE.test(value) ? value : null;
  } catch {
    return null;
  }
}

function storeSecret(value) {
  try {
    if (value && SECRET_SHAPE.test(value)) sessionStorage.setItem(SECRET_KEY, value);
    else sessionStorage.removeItem(SECRET_KEY);
  } catch {
    // storage is off (private browsing): the operator signs in again after a reload
  }
}

// The headers every request carries: the session's secret, except on a wall screen.
function secretHeaders() {
  const secret = isWallMode() ? null : storedSecret();
  return secret ? { [SECRET_HEADER]: secret } : {};
}

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

// A refusal that may mean the session changed: read it again (at most every few seconds).
function recheckSessionSoon() {
  if (Date.now() - sessionRecheckAt < SESSION_RECHECK_GAP_MS) return;
  sessionRecheckAt = Date.now();
  loadSession().catch(() => {});
}

async function readAnswer(response, recheckOnRefusal) {
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const error = body && typeof body.error === "object" && body.error !== null ? body.error : {};
    const message = typeof error.message === "string" ? error.message : `the server answered ${response.status}`;
    if (recheckOnRefusal && (response.status === 401 || response.status === 403)) recheckSessionSoon();
    throw new ApiError(response.status, typeof error.code === "string" ? error.code : "", message);
  }
  return body;
}

// GET an API path ("overview", "papers?limit=50"). Throws ApiError, or TypeError when the server is unreachable.
export async function getJson(path) {
  const response = await fetch(API + path, { cache: "no-store", credentials: "same-origin", headers: secretHeaders() });
  return readAnswer(response, path !== "session");
}

// GET the older snapshot that the activity timeline draws.
export async function getSnapshot(hours) {
  const response = await fetch(`/api/snapshot?hours=${encodeURIComponent(hours)}`, {
    cache: "no-store",
    credentials: "same-origin",
    headers: secretHeaders(),
  });
  return readAnswer(response, true);
}

const session = {
  loaded: false,
  mayWrite: false,
  operator: null,
  viewerAccess: "results",
  signIn: { token: false, tailscale: false },
  banner: "",
  timezone: "UTC",
};
const sessionListeners = [];

export function currentSession() {
  return session;
}

export function onSessionChange(listener) {
  sessionListeners.push(listener);
}

function sessionFingerprint() {
  return JSON.stringify([
    session.loaded,
    session.mayWrite,
    session.operator,
    session.viewerAccess,
    session.signIn,
    session.banner,
  ]);
}

// The page_version the first session answer carried; a later answer that differs means the server was upgraded.
let loadedPageVersion = null;
const pageUpdatedListeners = new Set();

// `listener()` runs after every session answer whose page_version differs from the one this page loaded with.
export function onPageUpdated(listener) {
  pageUpdatedListeners.add(listener);
}

// Take the session answer; tell the listeners only when something they show has changed.
function applySession(answer) {
  const before = sessionFingerprint();
  session.loaded = true;
  session.mayWrite = Boolean(answer?.may_write);
  session.operator = answer?.operator || null;
  session.viewerAccess = ["results", "status", "none"].includes(answer?.viewer_access) ? answer.viewer_access : "none";
  session.signIn = answer?.sign_in || { token: false, tailscale: false };
  session.banner = typeof answer?.banner === "string" ? answer.banner : "";
  if (typeof answer?.timezone === "string" && answer.timezone) {
    session.timezone = answer.timezone;
    setTimeZone(answer.timezone);
  }
  if (before !== sessionFingerprint()) {
    for (const listener of sessionListeners) listener(session);
  }
  if (typeof answer?.page_version === "string") {
    if (loadedPageVersion === null) loadedPageVersion = answer.page_version;
    else if (answer.page_version !== loadedPageVersion) for (const listener of pageUpdatedListeners) listener();
  }
}

// Read the session. A proved Tailscale login is offered its secret here: keep it and read the session again. A
// secret the server no longer accepts (signed out, signed out everywhere, expired, restarted) is dropped.
export async function loadSession() {
  const sentSecret = !isWallMode() && storedSecret() !== null;
  let answer = await getJson("session");
  const offer = typeof answer?.csrf_token === "string" ? answer.csrf_token : null;
  if (answer?.viewer !== "operator" && !isWallMode()) {
    if (offer) {
      storeSecret(offer);
      answer = await getJson("session");
    } else if (sentSecret) {
      storeSecret(null);
    }
  }
  applySession(answer);
}

// `recheckOnRefusal` is false for signing in, where 401 means a wrong token, not a changed session.
async function postJson(path, payload, withSecret, recheckOnRefusal = true) {
  const headers = {
    "Content-Type": "application/json",
    "X-Paperwatch-Request": "1",
    ...(withSecret ? secretHeaders() : {}),
  };
  const response = await fetch(API + path, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
    credentials: "same-origin",
    cache: "no-store",
  });
  return readAnswer(response, recheckOnRefusal);
}

// Sign in with the operator token. The token is sent once and not kept anywhere by the page; the answer's secret is.
export async function signIn(token) {
  const answer = await postJson("session", { token }, false, false);
  storeSecret(typeof answer?.csrf_token === "string" ? answer.csrf_token : null);
  await loadSession();
}

// Sign out: the server ends the session, and the page forgets its secret whatever the answer.
export async function signOut() {
  try {
    await postJson("session/sign-out", {}, true);
  } finally {
    storeSecret(null);
    await loadSession();
  }
}

// Post a request to the inbox; returns the stored request (status "pending").
export async function postRequest(kind, payload) {
  const answer = await postJson("requests", { kind, payload }, true);
  return answer.request;
}

export async function getRequest(requestId) {
  return getJson(`requests/${encodeURIComponent(String(requestId))}`);
}

// A query string from an object, skipping empty values.
export function query(parameters) {
  const search = new URLSearchParams();
  for (const [name, value] of Object.entries(parameters)) {
    if (value !== null && value !== undefined && value !== "") search.set(name, String(value));
  }
  const text = search.toString();
  return text ? `?${text}` : "";
}
