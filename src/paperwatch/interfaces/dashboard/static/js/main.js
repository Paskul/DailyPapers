// paperwatch dashboard: hash routes, polling (nothing while the tab is hidden), the header (sign-in, theme, clock in
// the report's time zone, freshness), and wall mode (#/wall or ?wall=1: the overview only, large type, no controls,
// no private text). The session is read again every half minute and after any refusal (api.js), so signing in or
// out elsewhere, or a session that ends, shows without a reload. A visitor who is not signed in sees what the
// session's viewer_access allows: every view ("results"), the status view only ("status"), or the sign-in view
// ("none"); the server refuses the rest in any case.

import { ApiError, currentSession, loadSession, onPageUpdated, onSessionChange } from "./api.js";
import { el, emptyState, pageLink, tickLiveTimes } from "./dom.js";
import { currentTimeZone, formatClock, formatDuration, formatTime, onTimeZoneChange } from "./format.js";
import { isWallMode, onVisibilityRulesChange, readValue, setWallMode, storeValue } from "./page.js";
import { closeSignInPopover, renderSessionArea } from "./signin.js";
import { createActivityView } from "./views/activity.js";
import { createModelsView } from "./views/models.js";
import { createOverviewView } from "./views/overview.js";
import { createPaperView } from "./views/paper.js";
import { createPapersView } from "./views/papers.js";
import { createQualityView } from "./views/quality.js";
import { createReportsView } from "./views/reports.js";
import { createRequestsView } from "./views/requests.js";
import { createLockedView, createStatusView } from "./views/status.js";
import { createTopicView } from "./views/topic.js";
import { createTopicsView } from "./views/topics.js";
import { setAfterApplied } from "./writes.js";

const SESSION_EVERY_MS = 30000;
const THEME_KEY = "paperwatch-theme";
const THEMES = ["system", "light", "dark"];

const VIEWS = {
  "": () => createOverviewView(),
  overview: () => createOverviewView(),
  wall: () => createOverviewView(),
  reports: (route) => createReportsView(route),
  papers: (route) => (route.param ? createPaperView(route) : createPapersView(route)),
  topics: (route) => (route.param ? createTopicView(route) : createTopicsView(route)),
  activity: () => createActivityView(),
  models: () => createModelsView(),
  quality: () => createQualityView(),
  requests: () => createRequestsView(),
};

const app = {
  access: null,
  view: null,
  routeKey: null,
  timer: null,
  refreshing: false,
  again: false,
  lastSuccess: 0,
  failure: null,
  version: "",
};

function decodeSegment(segment) {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

function parseRoute() {
  const hash = window.location.hash.replace(/^#\/?/, "");
  const questionMark = hash.indexOf("?");
  const path = questionMark >= 0 ? hash.slice(0, questionMark) : hash;
  const queryText = questionMark >= 0 ? hash.slice(questionMark + 1) : "";
  const segments = path.split("/").filter(Boolean).map(decodeSegment);
  return { name: segments[0] || "", param: segments[1] || null, params: new URLSearchParams(queryText) };
}

function notFoundView() {
  const element = el("div", "view");
  element.append(
    el("h1", "", "No such page"),
    emptyState("This address does not name a part of the dashboard.", pageLink("Go to the overview", "")),
  );
  return { title: "Not found", refreshMs: 0, element, refresh: async () => {} };
}

// ---- navigation ---------------------------------------------------------------------------------------------------

// What this viewer may read: "results" (every view), "status" or "none". An operator reads everything.
function accessLevel() {
  const session = currentSession();
  if (!session.loaded) return "loading";
  return session.mayWrite ? "results" : session.viewerAccess;
}

function viewFor(route, access) {
  if (access === "status") return createStatusView();
  if (access === "none") return createLockedView();
  const factory = Object.hasOwn(VIEWS, route.name) ? VIEWS[route.name] : null;
  return factory ? factory(route) : notFoundView();
}

function navigate(initial, rebuild) {
  const popoverWasOpen = closeSignInPopover(); // its focus goes back to "Sign in", not to the new view
  let route = parseRoute();
  if (isWallMode()) route = { name: "wall", param: null, params: new URLSearchParams() };
  const access = accessLevel();
  const routeKey = access === "results" || access === "loading" ? `${route.name}/${route.param || ""}` : `:${access}`;
  app.access = access;
  showHeaderFor(access);
  if (!rebuild && app.view && app.routeKey === routeKey && app.view.setRoute) {
    app.view.setRoute(route);
    refreshNow();
    return;
  }
  if (app.view && app.view.dispose) app.view.dispose();
  app.view = viewFor(route, access === "loading" ? "results" : access);
  app.routeKey = routeKey;
  const container = document.getElementById("view");
  container.replaceChildren(app.view.element);
  document.title = `${app.view.title} · paperwatch`;
  for (const link of document.querySelectorAll("#nav a")) {
    const target = link.getAttribute("href").replace(/^#\/?/, "");
    if (target === route.name || (target === "" && route.name === "overview"))
      link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (!initial) {
    window.scrollTo(0, 0);
    if (!popoverWasOpen) container.focus({ preventScroll: true });
  }
  refreshNow();
}

// What the header offers: every view to a viewer who may read them; at "status" no views to choose from (every
// address shows the status view); at "none" only the name, the clock and "Sign in". The views stay hidden until the
// session says which, so a visitor at "none" never sees links that lead nowhere.
function showHeaderFor(access) {
  const locked = access === "none";
  document.getElementById("nav").hidden = access !== "results";
  document.getElementById("freshness").hidden = locked;
  document.getElementById("theme-switch").hidden = locked;
  document.getElementById("footer").hidden = locked;
  showBanner();
}

// ---- polling ------------------------------------------------------------------------------------------------------

function schedule() {
  clearTimeout(app.timer);
  app.timer = null;
  const every = app.view ? app.view.refreshMs : 0;
  if (every > 0 && !document.hidden) app.timer = setTimeout(refreshNow, every);
}

async function refreshNow() {
  if (document.hidden || !app.view) return; // picked up again when the tab is shown, or once a view is shown
  if (app.refreshing) {
    app.again = true;
    return;
  }
  app.refreshing = true;
  const view = app.view;
  try {
    const answer = await view.refresh();
    if (view === app.view) {
      app.lastSuccess = Date.now();
      showFailure(null);
      if (answer && typeof answer.version === "string") {
        app.version = answer.version;
        showFooter();
      }
    }
  } catch (error) {
    if (!(error instanceof ApiError)) console.warn("paperwatch: the view could not be updated", error);
    if (view === app.view) showFailure(error);
  } finally {
    app.refreshing = false;
  }
  if (app.again) {
    app.again = false;
    refreshNow();
    return;
  }
  schedule();
}

function showFailure(error) {
  app.failure = error;
  const notice = document.getElementById("connection");
  if (!error) {
    notice.hidden = true;
    notice.textContent = "";
    return;
  }
  const since = app.lastSuccess ? ` Showing what arrived at ${formatTime(new Date(app.lastSuccess))}.` : "";
  let text = `The dashboard server cannot be reached; retrying.${since}`;
  if (error instanceof ApiError && error.status === 503)
    text = `paperwatch's data cannot be read right now (${error.message}); retrying.${since}`;
  else if (error instanceof ApiError) text = `The dashboard answered with an error: ${error.message}.${since}`;
  notice.textContent = text;
  notice.hidden = false;
}

function showFooter() {
  document.getElementById("footer").textContent =
    `paperwatch${app.version ? ` ${app.version}` : ""} · times in ${currentTimeZone()}`;
}

function showZone() {
  document.getElementById("clock-zone").textContent = currentTimeZone();
  document.getElementById("clock").setAttribute("aria-label", `Current time in ${currentTimeZone()}`);
}

// Once a second: the clock, live durations, and how fresh the data is.
function tick() {
  tickLiveTimes();
  document.getElementById("clock").textContent = formatClock(new Date());
  const freshness = document.getElementById("freshness");
  if (!app.lastSuccess) {
    freshness.textContent = app.failure ? "no data" : "loading…";
    return;
  }
  const age = Date.now() - app.lastSuccess;
  const every = app.view && app.view.refreshMs ? app.view.refreshMs : 60000;
  const stale = age > every * 3 + 5000;
  freshness.textContent = stale ? `stale: updated ${formatDuration(age)} ago` : `updated ${formatDuration(age)} ago`;
  freshness.classList.toggle("stale", stale);
}

// ---- header -------------------------------------------------------------------------------------------------------

function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  else delete root.dataset.theme;
  const switcher = document.getElementById("theme-switch");
  switcher.textContent = `Theme: ${theme}`;
  switcher.setAttribute("aria-label", `Colour theme: ${theme}. Change it.`);
}

function setupTheme() {
  let theme = readValue(THEME_KEY);
  if (!THEMES.includes(theme)) theme = "system";
  applyTheme(theme);
  document.getElementById("theme-switch").addEventListener("click", () => {
    theme = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
    storeValue(THEME_KEY, theme);
    applyTheme(theme);
  });
}

function showBanner() {
  const banner = document.getElementById("banner");
  const text = app.access === "none" ? "" : currentSession().banner;
  banner.textContent = text || "";
  banner.hidden = !text;
}

// The server was upgraded under an open page. A wall screen reloads itself: the session answer that carried the new
// page_version shows that the server answers again. Any other view only says so: a form may be half filled.
function noticeUpdatedPage() {
  if (isWallMode()) {
    window.location.reload();
    return;
  }
  const notice = document.getElementById("update-notice");
  notice.textContent = "paperwatch was updated: reload the page";
  notice.hidden = false;
}

function start() {
  const searchWall = new URLSearchParams(window.location.search).get("wall") === "1";
  setWallMode(searchWall || parseRoute().name === "wall");
  document.documentElement.classList.toggle("wall", isWallMode());
  setupTheme();
  const sessionArea = document.getElementById("session-area");
  onSessionChange(() => {
    renderSessionArea(sessionArea);
    showBanner();
    if (app.view && app.access !== accessLevel()) navigate(true, true);
    else refreshNow();
  });
  onPageUpdated(noticeUpdatedPage);
  onVisibilityRulesChange(() => {
    renderSessionArea(sessionArea);
    refreshNow();
  });
  setAfterApplied(() => {
    refreshNow();
  });
  // Times are drawn in the report's zone: when the session names another one, draw the view again.
  onTimeZoneChange(() => {
    showZone();
    showFooter();
    if (app.view) navigate(true, true);
  });
  showZone();
  showFooter();
  setInterval(() => {
    if (!document.hidden) loadSession().catch(() => {});
  }, SESSION_EVERY_MS);
  window.addEventListener("hashchange", () => {
    const wall = parseRoute().name === "wall" || searchWall;
    if (wall !== isWallMode()) {
      setWallMode(wall);
      document.documentElement.classList.toggle("wall", wall);
      renderSessionArea(sessionArea);
    }
    navigate(false);
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(app.timer);
      app.timer = null;
    } else {
      loadSession().catch(() => {});
      refreshNow();
    }
  });
  loadSession()
    .catch(() => {})
    .finally(() => navigate(true));
  tick();
  setInterval(tick, 1000);
}

start();
