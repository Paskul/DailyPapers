// What the page may show right now: wall mode (no controls, no private text), whether the viewer may write, and the
// operator's "hide private text" switch for sharing a screen. Views ask here instead of reading the session.

import { currentSession } from "./api.js";

const HIDE_PRIVATE_KEY = "paperwatch-hide-private";
const pageState = { wall: false, hidePrivate: readStoredFlag(HIDE_PRIVATE_KEY) };
const listeners = [];

function readStoredFlag(key) {
  try {
    return localStorage.getItem(key) === "1";
  } catch {
    return false;
  }
}

export function storeValue(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // storage is off (private browsing): the setting lasts until the page is closed
  }
}

export function readValue(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function setWallMode(wall) {
  pageState.wall = wall;
}

export function isWallMode() {
  return pageState.wall;
}

// Write controls: only for a signed-in operator, never on the wall.
export function showControls() {
  return currentSession().mayWrite && !pageState.wall;
}

// Private text (a topic's question, notes, request contents): only for an operator who has not hidden it, never on
// the wall. The server sends it only to an operator in the first place.
export function showPrivate() {
  return currentSession().mayWrite && !pageState.wall && !pageState.hidePrivate;
}

export function privateHidden() {
  return pageState.hidePrivate;
}

export function setPrivateHidden(hidden) {
  pageState.hidePrivate = hidden;
  storeValue(HIDE_PRIVATE_KEY, hidden ? "1" : "0");
  for (const listener of listeners) listener();
}

export function onVisibilityRulesChange(listener) {
  listeners.push(listener);
}
