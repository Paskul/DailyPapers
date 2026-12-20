// The header's sign-in area: a token field when token sign-in is on and the viewer is not an operator (the token is
// sent once and never stored by the page; the server slows wrong tokens down but never refuses the right one); when signed in, who, until when, sign out, and the switch that hides
// private text for sharing a screen. Behind Tailscale identity there is nothing to type.

import { ApiError, currentSession, loadSession, signIn, signOut } from "./api.js";
import { button, el, h, prose } from "./dom.js";
import { formatDayTime, formatTimeWithWeekday } from "./format.js";
import { isWallMode, privateHidden, setPrivateHidden } from "./page.js";

// The open sign-in popover, if any: it closes on Escape, on a click outside it and when the view changes, and
// gives the focus back to its "Sign in" button (except after a click elsewhere, which puts the focus there).
let openPopover = null;

function closePopover(returnFocus) {
  if (!openPopover) return;
  const { form, opener } = openPopover;
  openPopover = null;
  form.hidden = true;
  opener.setAttribute("aria-expanded", "false");
  if (returnFocus && opener.isConnected) opener.focus();
}

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && openPopover) {
    event.preventDefault();
    closePopover(true);
  }
});
document.addEventListener("click", (event) => {
  if (openPopover && !openPopover.wrapper.contains(event.target)) closePopover(false);
});

// Called by the router when the view changes. True when a popover was open (the focus is back on "Sign in").
export function closeSignInPopover() {
  const wasOpen = openPopover !== null;
  closePopover(true);
  return wasOpen;
}

export function renderSessionArea(area) {
  openPopover = null;
  area.replaceChildren();
  if (isWallMode()) return;
  const session = currentSession();
  if (!session.loaded) return;
  if (session.mayWrite) {
    area.append(signedIn(session));
    return;
  }
  if (session.signIn && session.signIn.token) {
    area.append(tokenSignIn());
    return;
  }
  const readOnly = el("span", "session-state subtle", "Read-only");
  readOnly.title =
    session.signIn && session.signIn.tailscale
      ? "Open the dashboard through tailscale serve with a listed login to make changes."
      : "Sign-in is off. paperwatch dashboard token turns token sign-in on.";
  area.append(readOnly);
}

function signedIn(session) {
  const operator = session.operator || {};
  const wrapper = el("div", "session-signed-in");
  let who = "Signed in";
  if (operator.sign_in_method === "tailscale") {
    who = privateHidden() ? "Signed in via Tailscale" : `Signed in as ${operator.login}`;
  } else if (operator.session_expires_at) {
    who = `Signed in until ${formatTimeWithWeekday(operator.session_expires_at)}`;
  }
  const state = el("span", "session-state", who);
  if (operator.sign_in_method !== "tailscale" && operator.session_expires_at)
    state.title = `Signed in until ${formatDayTime(operator.session_expires_at)}`;
  wrapper.append(state);
  const privacy = button(privateHidden() ? "Show private text" : "Hide private text", () => {
    setPrivateHidden(!privateHidden());
  });
  privacy.setAttribute("aria-pressed", String(privateHidden()));
  privacy.title = "Hide topic questions, notes and request contents, e.g. while sharing your screen";
  wrapper.append(privacy);
  if (operator.sign_in_method === "token") {
    const status = el("span", "session-error");
    status.setAttribute("role", "status");
    const out = button("Sign out");
    out.addEventListener("click", () => {
      out.disabled = true;
      signOut().catch(() => {
        status.textContent = "Signing out failed; try again.";
        out.disabled = false;
      });
    });
    wrapper.append(out, status);
  }
  return wrapper;
}

function tokenSignIn() {
  const wrapper = el("div", "session-sign-in");
  const form = el("form", "sign-in-form");
  form.hidden = true;
  const field = el("input");
  const open = button("Sign in");
  open.addEventListener("click", () => {
    if (!form.hidden) {
      closePopover(true);
      return;
    }
    form.hidden = false;
    open.setAttribute("aria-expanded", "true");
    openPopover = { form, opener: open, wrapper };
    field.focus();
  });
  open.setAttribute("aria-expanded", "false");
  field.type = "password";
  field.id = "operator-token";
  field.autocomplete = "off";
  field.spellcheck = false;
  field.maxLength = 200;
  field.required = true;
  const label = el("label", "", "Operator token");
  label.htmlFor = field.id;
  const submit = el("button", "primary", "Sign in");
  submit.type = "submit";
  const status = el("p", "session-error");
  status.setAttribute("role", "status");
  const help = prose(
    "p",
    "field-help",
    "Made with `paperwatch dashboard token` on the server. It is sent once and not kept by this page.",
  );
  form.append(h("div", "field", [label, field]), help, h("div", "field actions", [submit]), status);
  open.setAttribute("aria-controls", "sign-in-form");
  form.id = "sign-in-form";
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const token = field.value.trim();
    field.value = ""; // the page never keeps the token
    if (!token) return;
    submit.disabled = true;
    status.textContent = "Signing in…";
    signIn(token)
      .then(() => {
        status.textContent = "";
      })
      .catch((error) => {
        submit.disabled = false;
        if (error instanceof ApiError && error.status === 401) status.textContent = "That is not the operator token.";
        else if (error instanceof ApiError && error.status === 403) {
          status.textContent =
            error.code === "token_sign_in_off" ? "Token sign-in is off on the server now." : error.message;
          loadSession().catch(() => {});
        } else if (error instanceof ApiError) status.textContent = error.message;
        else status.textContent = "No answer from the dashboard.";
        field.focus();
      });
  });
  wrapper.append(open, form);
  return wrapper;
}
