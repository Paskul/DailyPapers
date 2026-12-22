# The dashboard API

`paperwatch dashboard` serves a JSON API under `/api/v1/` beside its page (`/`) and the older `/api/snapshot`
and timeline. Everything the dashboard page shows comes from this API. This document is the contract between the
server and the page: it is enough to build every view without reading the server code.

- [Ground rules](#ground-rules)
- [Viewers, operators and privacy](#viewers-operators-and-privacy)
- [Paging](#paging)
- [Errors](#errors)
- [Read endpoints](#read-endpoints)
- [Writing: the request inbox](#writing-the-request-inbox)
- [Request kinds](#request-kinds)
- [What the page must do](#what-the-page-must-do)
- [Where coming features go](#where-coming-features-go)

## Ground rules

- **Origin.** The server listens on loopback (default `127.0.0.1:8765`) or this machine's Tailscale address, and
  answers only requests whose `Host` names it (`421` otherwise): `localhost`, `127.0.0.1`, `::1`, the listen
  address, and the names given with `--allow-host` or `[dashboard] allowed_host_names` (for example the machine's
  `*.ts.net` name behind `tailscale serve`). The machine's own host name is not allowed by itself: a page opened
  under it gets `421` until that name is added. Use relative URLs (`/api/v1/...`) from the page.
- **Methods.** `GET` for every read. `POST` only to the three write paths below. Everything else: `405`.
- **Format.** Every answer is `application/json; charset=utf-8`, UTF-8, with `Cache-Control: no-store`,
  `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`,
  `Cross-Origin-Resource-Policy: same-origin`, `Cross-Origin-Opener-Policy: same-origin` and a strict
  `Content-Security-Policy`; so is every refusal, including the plain-text ones of the HTTP layer (`400`, `405`,
  `421`, `501`, `505`). Times are UTC, ISO 8601 with a `Z`
  (`2026-12-19T01:07:15Z`). Dates are `YYYY-MM-DD`. Numbers are JSON numbers; absent values are `null`, never
  missing keys (except the operator-only keys described below).
- **Untrusted text.** Titles, abstracts, authors, review text, phrases, notes and messages come from papers,
  providers and models. They are returned exactly as stored, as JSON strings. **The page must insert them with
  `textContent` (or an equivalent that never parses HTML), never `innerHTML`**, and never put them in a URL.
- **Links.** The only links the server gives are in `links` objects: `arxiv` (`https://arxiv.org/abs/...`) and
  `doi` (`https://doi.org/...`), built from identifiers that match a strict pattern. Use only those for `href`, and
  open them with `rel="noopener noreferrer"`.
- **Consistency.** Each request reads the database once, read-only. Two requests may see different moments.
- **Limits.** At most 30 query parameters per request, 200 characters per value, 300 per cursor, 100 per path
  segment. A page holds at most 200 items (default 50). A whole request (line, headers and body) must arrive
  within 10 seconds, or the connection is closed. At most 32 connections at once from one address (all visitors
  through `tailscale serve` share one), 64 in all. `/api/snapshot?hours=` is rounded up to the smallest of 6, 12, 24,
  36, 48, 72 and 168 hours that covers it (168 for anything beyond, or not a number); without `hours`, the
  dashboard's own window. So the server builds and keeps at most eight snapshots.
- **Speed.** Every list is keyset-paginated over an index, so a page costs the same on a catalog of 100,000
  candidates as on 100. The only scans are the title search `q` (it walks the date index until it has a page of
  matches) and the overview's per-day funnel (bounded by the day's rows).

## Viewers, operators and privacy

Anyone who can reach the dashboard and is not signed in is a **viewer**. What a viewer may read is the operator's
choice, `[dashboard] viewer_access`, checked at one place that every answer passes:

| `viewer_access` | A viewer reads |
| --- | --- |
| `results` (default) | everything but the private fields below: papers and their readings, daily reports, topics by key with their phrases and activity, jobs, models, spend, the evaluation runs |
| `status` | `/api/v1/session` and `/api/v1/status` only: what the pipeline is doing, counts, models, spend and alerts; no title, topic, phrase or report text |
| `none` | `/api/v1/session` only |

Every other read answers a viewer `401 sign_in_required`. The page (`/`, its scripts and style sheet) and
`/healthz` are served at every level. Anybody who can open the address is a viewer: on a tailnet that is every
device and user the tailnet's access rules let through; with **Tailscale Funnel** it is the whole internet. Funnel
publishes the dashboard at the viewer level: set `viewer_access = "none"` before turning it on.

An **operator** may also read the private fields and make changes. There are two ways to be an operator:

| Way | How | Assumptions |
| --- | --- | --- |
| Tailscale identity | `[dashboard] tailscale_logins = ["you@example.com"]`, the dashboard on loopback, `tailscale serve` in front of it. `tailscale serve` adds `Tailscale-User-Login` to each request. | The header is believed only when the server listens on loopback only, the peer is loopback, exactly one such header names a listed login, and the kernel's socket table (`/proc/net/tcp`, `/proc/net/tcp6`, Linux only) shows that the connecting socket belongs to the account Tailscale's daemon runs as (`[dashboard] tailscale_daemon_account`, default `root`). Elsewhere (macOS, a sandbox that hides the table) the header is ignored, unless `[dashboard] trust_tailscale_header_from_any_local_process = true` says otherwise: then every local account and process (an ssh tunnel, a port forward, a local proxy) can act as the operator. `paperwatch doctor` and the dashboard's start-up lines say which applies and why. The deployment's `paperwatch-dashboard-ingress.nft` rule stays a second layer. |
| Operator token | `paperwatch dashboard token` prints a token once; the page posts it to `/api/v1/session` and gets a session cookie and the session's secret. | The token is a 256-bit secret, stored only as a salted SHA-256. The session cookie is `HttpOnly; SameSite=Strict; Path=/` (and `Secure` behind HTTPS), lasts `[dashboard] session_hours`, and is signed with a key that `dashboard token` and `dashboard sign-out-everywhere` replace. Wrong tokens are answered after a delay of about a second, with at most four checks at a time; the right token always signs in. |

Both ways need the **session's secret** in `X-Paperwatch-Csrf` on every request, reads included: a cookie is not
scoped by port, so a service on another port of the same host can receive it, but the secret is scoped by origin.
The sign-in answer carries it once; for a proved Tailscale login without it, `/api/v1/session` offers it in
`csrf_token`. A request with the cookie (or the login header) and without the secret is a viewer's.

**Private fields** (returned only to an operator; absent for a viewer):

- a topic's **question** (and every earlier revision's question), its **example papers** (seeds), its Zotero
  collections and CSL JSON files;
- an assessment's **rationale**, the **explanation** of each rating, `matched_seed_ids` and `compared_review_ids`
  (viewers get the rating numbers and the scoring; `content_is_complete` says which one you have);
- `closest_seed_ids` in a promotion explanation and in score signals;
- a feedback **note**;
- a request's **payload** and **result message** (it is built from what the operator typed), and the `paper_id`
  of a `paper_feedback` request;
- a topic revision's `relevance_sha256` and `change_note` (the hash of a private question can confirm a guess);
- the home directory (`meta.home` in the snapshot).

**Private papers.** A paper that is a topic's example, came from a seed library (Zotero or CSL JSON), or was marked
`seed` is absent for a viewer everywhere: from lists, details (`404`), report items, discoveries, possible matches,
the seed routes in `routes`, and every other place its id would appear (a reference becomes `null`).

As last steps, every answer to a viewer (the older `/api/snapshot` included):

- has every topic question (of 8 or more characters) replaced by `[private]` wherever it occurs as an exact copy,
  including inside titles or review text that happen to quote it. This is a guard against accidents, not a privacy
  control: a reworded, abbreviated or differently spaced copy is not caught, and report syntheses, comparisons and
  pending phrase suggestions are written with the question in view. A question that must stay private needs
  `viewer_access = "status"` or `"none"`;
- has every path under a directory of this installation (the home, its state, output and source directories, and
  the account's home directory) cut down to its file name, wherever it occurs (`now.report.latest.output_path`
  becomes `2026-12-19.md`; an error text `cannot open /srv/pw/state/x.pdf` becomes `cannot open x.pdf`);
- names the author of a change made from the dashboard (`requested_by`, `created_by`, `decided_by`, `given_by`
  of the form `dashboard:<login>`) as `dashboard:operator`: a viewer sees that the operator asked, not who.

Answers that hold private fields say so: `question_included` (topic list) and `private_fields_included` (topic
detail).

## Paging

Lists answer `{"items": [...], "next_cursor": "..." | null, "limit": 50, ...}`. To get the next page, repeat the
same query with `cursor=<next_cursor>`. A cursor is opaque; it is only valid with the same `sort`. Items never
repeat or go missing between pages, even while new rows arrive (new rows appear on the first page).

`limit`: 1 to 200 (default 50).

## Errors

Every error answers `{"error": {"code": "...", "message": "..."}}` (sometimes also `"hint"`). Messages never echo
the request. Codes:

| Status | Code | When |
| --- | --- | --- |
| 400 | `bad_parameter` | a parameter is malformed, out of range, repeated, or a cursor is not from this API; the message names the parameter |
| 400 | `bad_query` | the query string cannot be parsed or has more than 30 fields |
| 400 | `malformed_body` | a write body that is not a JSON object with exactly the expected keys |
| 401 | `not_signed_in` | a write without an operator, or without the session's secret |
| 401 | `sign_in_required` | a read that this dashboard's `viewer_access` keeps from viewers |
| 401 | `wrong_token` | a sign-in with the wrong token |
| 403 | `wrong_origin`, `missing_request_header`, `cross_site`, `token_sign_in_off` | the write checks below |
| 404 | `not_found` | no such endpoint, paper, report, topic or request |
| 500 | `snapshot_failed` | `/api/snapshot` (and so `activity` and `overview`) could not be built; the server log has the detail |
| 500 | `internal_error` | anything else failed unexpectedly; the server log has one line with the error's type |
| 405 | — | another method, or a `POST` to a read path (plain text) |
| 411 | `length_required` | a write without exactly one `Content-Length` of ASCII digits, or with `Transfer-Encoding` |
| 413 | `body_too_large` | a write body over 16384 bytes |
| 415 | `wrong_content_type` | a write that is not `Content-Type: application/json` |
| 421 | — | a `Host` this dashboard does not answer to (plain text) |
| 422 | `unknown_kind`, `invalid_request` | a request kind that does not exist, or a payload that does not pass its checks |
| 429 | `inbox_full` | 500 requests are already waiting |
| 503 | `unavailable`, `database_busy`, `inbox_unavailable` | the database or the inbox cannot be read now; try again |

Error messages are fixed texts: the detail of an unexpected failure (which can name files) goes to the server's log
only. A sign-in token or request text that is not valid Unicode (JSON can carry a lone surrogate such as
`"\ud800"`) is an ordinary refusal: `401 wrong_token` (delayed like any wrong token) or `400 malformed_body`. A
request the HTTP layer cannot read (a bad request line, an unknown method, a version other than HTTP/1.x) gets a
short plain-text refusal with the headers above, the connection is closed, and the server logs one line.

## Read endpoints

| Endpoint | Parameters | What |
| --- | --- | --- |
| `GET /api/v1/overview` | — | the home view: what is happening, today's funnel, queue, models, spend, alerts, latest report |
| `GET /api/v1/reports` | `limit`, `cursor` | published and draft daily reports, newest first |
| `GET /api/v1/reports/<date>` | — | one report: synthesis and its ranked items |
| `GET /api/v1/papers` | `sort`, `topic`, `status`, `triage`, `route`, `from`, `until`, `q`, `limit`, `cursor` | the catalog |
| `GET /api/v1/papers/<paper_id>` | `review_id` | everything about one paper |
| `GET /api/v1/topics` | `include_archived=0\|1` | topics with their funnels |
| `GET /api/v1/topics/<topic_id or key>` | — | one topic: phrases, revisions, coverage, fusion fit |
| `GET /api/v1/activity` | — | the live snapshot the timeline page draws (same as `/api/snapshot`) |
| `GET /api/v1/activity/log` | `component`, `limit`, `cursor` | the activity log, newest first |
| `GET /api/v1/activity/jobs` | `status`, `kind`, `limit`, `cursor` | jobs, most recently changed first |
| `GET /api/v1/activity/providers` | `hours` (1–336, default 24) | paper providers: requests, budgets, pauses |
| `GET /api/v1/models` | `days` (1–90, default 14) | model use per day, outcomes, durations, spend, batches |
| `GET /api/v1/quality` | `label_source`, `limit`, `cursor` | evaluation runs and labels per topic |
| `GET /api/v1/requests` | `status`, `limit`, `cursor` | requests made from the page, newest first |
| `GET /api/v1/requests/<request_id>` | — | one request |
| `GET /api/v1/status` | — | what the pipeline is doing, for viewers at `viewer_access = "status"` (and the operator) |
| `GET /api/v1/session` | — | who is looking, what viewers may read, and how to sign in |

### `GET /api/v1/overview`

```json
{
  "generated_at": "2026-12-19T01:07:38Z",
  "version": "0.1.0",
  "timezone": "UTC",
  "banner": "",
  "local_date": "2026-12-19",
  "now": { "worker": {...}, "collector": {...}, "report": {...}, "model": {...} },
  "next_events": [ { "at": "2026-12-19T06:30:00Z", "kind": "collect", "label": "Collect papers",
                     "source": "run", "installed": true, "past": false } ],
  "estimate": { "minutes_until_cutoff": 1371, "cutoff": "2026-12-19T23:59:00Z", "queued_readings": 0,
                "mean_minutes_per_reading": 0.0, "readings_before_cutoff": 0, ... },
  "budgets": [ { "label": "New candidates", "used": 0, "limit": null, "note": "..." } ],
  "queue": [ { "kind": "review_paper", "status": "queued", "job_count": 12, "earliest_due_at": "..." } ],
  "batch_work": { "parked_jobs": 0, "oldest_parked_since": null, "oldest_parked_age_seconds": null,
                  "requests_not_submitted": 0,
                  "open_batches": [ { "model": "...", "batch_id": "...", "status": "...", "requests": 40,
                                      "submitted_at": "...", "age_seconds": 900 } ] },
  "funnel": { "found": 72, "scored": 60, "ranked": 60, "promoted": 30, "text_ready": 0, "read": 30,
              "shortlisted": 90, "triaged": 42, "noted": 1, "noted_by_topic": { "battery-health": 1 },
              "in_report": 15,
              "promoted_by_reason": { "new_release": 6, "topic_share": 20, "spare_slot": 4 },
              "excluded_by_kind": { "possible_copy": 2, "work_type_or_language": 5 } },
  "triage": { "marked_at": "...", "listed": 90, "rated": 42, "waiting": 48, "given_up": 0, "empty_slots": 0, "slots_awaiting_ratings": 0,
              "topics_fell_back": 0, "jobs_open": 3,
              "topics": [ { "topic_key": "battery-health", "marked_at": "...", "pool_size": 60, "listed": 30,
                            "top": 24, "new_releases": 3, "exploration": 3, "rated": 14,
                            "rated_by_rating": { "0": 2, "1": 3, "2": 4, "3": 3, "4": 2 }, "waiting": 16,
                            "waiting_since": "...", "given_up": 0, "empty_slots": 0, "slots_awaiting_ratings": 0, "fell_back": false,
                            "last_fallback_at": null, "job_open": true } ] },
  "models": [ { "name": "default", "backend": "llama_cpp", "model": "...", "hosted": false,
                "roles": ["reviewer", ...], "state": "available", "paused_until": null,
                "consecutive_failures": 0, "last_error": null, "last_failure_at": null,
                "last_success_at": "..." } ],
  "spend": { "hosted_models_enabled": false, "today_usd": 0.0, "this_month_usd": 0.0,
             "today_parts": { "answered_usd": 0.0, "running_usd": 0.0, "unknown_usd": 0.0 },
             "this_month_parts": { "answered_usd": 0.0, "running_usd": 0.0, "unknown_usd": 0.0 },
             "may_still_arrive_usd": 0.0, "daily_limit_usd": 0.0, "monthly_limit_usd": 0.0,
             "day_starts_at": "...", "month_starts_at": "..." },
  "alerts": [ { "kind": "extractor_missing", "severity": "warning", "subject": "...", "message": "...",
                "next_step": "..." } ],
  "latest_report": { "report_date": "2026-12-19", "items": [ { "rank": 1, "paper_id": "...", "title": "...",
                     "entry_label": "new_release", "reading_priority": 75, "best_topic_key": "...",
                     "review_id": "r_...", "one_sentence_summary": "..." } ] }
}
```

- `now`, `next_events`, `estimate` and `budgets` are the same objects as in `/api/snapshot` (see
  `interfaces/dashboard/dashboard_server.py`); `now.worker.state` is one of `working`, `idle`, `paused`, `stopped`,
  `not_running`. `now.collector.last_run` is the last collect run that ended, however long ago; `null` in a home that
  never collected.
- `next_events`: `source` is what runs the moment: `daily` (the installed timers of this home), `run`
  (`paperwatch run`, while it lives) or `config` (nothing: it is only the configured time). `installed` is false for
  `config` alone. In `/api/snapshot`, `plan.schedule_source` is `daily`, `run` or `none`.
- `budgets` counts what was used since midnight in `timezone`, except the paper providers' requests: those count per
  UTC day, as the providers do, and their `note` says so.
- The next report (`now.report`'s cutoff, `estimate.cutoff`, the status answer's `next_cutoff` and
  `next_report_date`) is the first report whose cutoff is still ahead **and** whose date has no published report:
  after today's report was published early or by `report --now`, it is tomorrow's. `next_events` (and the
  Activity plan) leave out the report moment of a date whose report is published; a report still being written
  keeps its moment.
- `queue`: open jobs per kind and status. Status `waiting_for_batch` is a job **parked** until its batch answer
  arrives: show it as "waiting for a batch", not as stuck or failed. `batch_work` has the parked jobs' age and the
  open batches.
- `funnel` counts today's (in `timezone`) papers: `found` new candidates, `scored` and `ranked` by screening,
  `promoted` to reading, `text_ready` with a full text, `read` reviewed, `in_report` in today's report.
  `shortlisted` is the number of places taken on the topics' abstract-triage short lists now (as of the last promotion
  run) and `triaged` the abstracts the model rated today (once each, also when several topics asked); both are `null`
  when no topic has a short list (before the first collect). `noted` counts today's papers noted, not read (relevant by title, nothing to read), and `noted_by_topic`
  the same per topic key (`""` for a note without a topic). `promoted_by_reason` splits today's `promoted` by reason
  (`new_release`, `topic_share`, `spare_slot`, `direct`, `reference`, and `near_cutoff` in the rows of earlier
  versions; only reasons that occurred); `new_release` is the new-release share of the reading slots. `excluded_by_kind` counts the papers
  kept out of the ranking pools at the last promotion, per rule (`possible_copy`: may be a copy of an example
  paper or another candidate; `work_type_or_language`: a work type or language the settings do not admit). It is
  the current state, not today's.
- `triage`: `null` when no topic has a short list; otherwise the abstract triage of the active topics as of the
  last promotion run (`marked_at`): papers `listed` on the short lists, `rated` (current ratings), `waiting` for a
  rating, `given_up` (offered three times without a usable answer), reading slots left `empty_slots` at that run
  because no rated paper could fill them, `slots_awaiting_ratings` (reading slots the last collect kept open for a
  follow-up collect, until the new abstracts are rated; never counted as empty), topics whose run `fell_back` to the fused order, open triage jobs, and
  the same per topic (`top`, `new_releases` and `exploration` are the parts of the list). The same read as
  `paperwatch status`'s triage lines.
- `spend`: hosted model spend at today's and this month's rates. `today_usd` and `this_month_usd` are what counts
  against the limits; `today_parts` and `this_month_parts` split each into `answered_usd` (calls whose cost is
  known), `running_usd` (worst cases reserved for calls running now) and `unknown_usd` (worst cases of calls whose
  outcome is unknown: timed out, broken off, stopped, or their process died; the same liveness check as `paperwatch
  status`). `may_still_arrive_usd` is the most that batch requests already sent can still cost; it counts against
  the limits on top of `today_usd`/`this_month_usd` but is not spent yet. Show the parts apart.
- `alerts`: what needs the operator, the same list as `paperwatch status` prints (`app/operator_alerts.py`), errors
  first. Every alert has `kind`, `severity` (`warning` or `error`), `subject` and `message`; `next_step` (what to do,
  with commands in backticks; one that several alerts share stands in the first of them only), `count`,
  `paused_until`, `last_error` (stored error text) and `topic_key` stand in the alerts that have them. A time in a message is the stored UTC time: the page shows it in the report's zone. The kinds:
  - `run_gone` (`error`, `last_error` when it failed): `paperwatch run` kept the schedule and ended without being
    stopped.
  - `collect_overdue`, `report_overdue`, `readings_waiting` (all `error`): a scheduled collection has not followed two
    hours after its time, the report of a date is not published 20 minutes after the writer's deadline, or jobs wait
    and no worker has run for longer than a report takes. They are told only in a home whose schedule `paperwatch run`
    or the daily timers keep, or kept until they stopped; never in a new home, a demo home, or one run by hand.
  - `report_unfinished` (`error`, `report_date`): a report that was started and never published, and that no process is
    writing now.
  - `failed_jobs` (`count`, `latest`: up to 5 jobs), an `error` when one failed in the last 24 hours;
    `jobs_lost_their_worker` (`count`).
  - `model_paused` (`paused_until`, `last_error`) and `provider_paused` (also `provider_name`, `operation`: `null` for
    the whole provider). A provider's subject is the route in words ("OpenAlex", "OpenAlex semantic search"), never the
    stored `provider:<name>/<operation>` name. The message is the sentence `paperwatch status` prints ("OpenAlex
    semantic search is paused until ... after 2 refusals (HTTP 429); other OpenAlex requests continue"); the stored
    error text is only in `last_error`.
  - `provider_errors` (`count`, `last_at`, `last_error`), one per provider and outcome in the last 24 hours;
    `budget_exhausted`; `spend_limit_reached` (`error`).
  - `batch_results_unused` (`count`): paid batch results that no reading used; `batches_possibly_paid` (`count`):
    batches of the last 30 days that may have been paid without a result.
  - `triage_fell_back` (`count`): topics whose last collect promoted in the fused order because ratings waited longer
    than `max_wait_hours`.
  - `notes_never_written` (`error`, `count`): reviews or comparisons whose id is not an internal id, so their notes
    cannot be written; the database was changed outside paperwatch, and the log names each row.
  - `no_active_topic`; `topic_input_missing` (`topic_key`): what a topic lacks to be searched or ranked.
  - `embedding_model_missing` (`error`); `extractor_missing`.

### `GET /api/v1/reports` and `/api/v1/reports/<date>`

List item: `report_date`, `status` (`writing`, `pending`, `published`), `published_early`, `scheduled_cutoff_at`, `cutoff_at`,
`cutoff_kind`, `synthesis_status` (`model`, `fallback`, `not_needed`), `created_at`, `published_at`, `item_count`.

`published_early` is true for every report not cut off at its scheduled time, so it is also true for a one-off
run (`report --now`) after the scheduled cutoff. `cutoff_kind` tells them apart: `scheduled` (cut off at the
scheduled cutoff, or no scheduled cutoff stored), `early` (cut off before it), `one_off` (cut off after it). The
page says "Early" only for `early`.

Detail: the same fields, plus `synthesis` (the report writer's output: `writer_output.overview`,
`connected_findings`, `read_first`, `paper_reasons`, each with `statement` and `evidence` items
`{review_id, passage_id, excerpt}`; and `prompt_version`, `model_identity`), `fallback_reason`, and `items`:

```json
{ "rank": 1, "paper_id": "p_3e5dd3ce545ed85f", "title": "...", "review_id": "r_...",
  "entry_label": "new_release", "reading_priority": 75, "best_topic_key": "battery-health",
  "previous_review_id": null, "previous_report_date": null, "one_sentence_summary": "...",
  "coverage": "abstract_only", "revision_changes": [],
  "main_result": { "claim": "...", "conditions": "..." },
  "limitation": { "statement": "...", "inferred_by_reviewer": false },
  "links": { "arxiv": "https://arxiv.org/abs/..." },
  "feedback": [{ "verdict": "relevant", "topic_key": null }], "feedback_waiting": [] }
```

`entry_label` is `new_release`, `older`, `reference`, `update`, `undated` or `reassessed`; `coverage` is
`full_text`, `partial_text` or `abstract_only`.

`main_result` and `limitation` are the first result and the first limitation of the reported reading, or `null`;
`inferred_by_reviewer` is true when the authors did not state the limitation. `links` as in the paper list.
`feedback` holds the stored verdicts that count now (`topic_key` `null`: for every topic; `seed` verdicts for an
operator only). `feedback_waiting` holds the `paper_feedback` requests still pending, and is always empty for a
viewer.

### `GET /api/v1/papers`

| Parameter | Values |
| --- | --- |
| `sort` | `discovered` (default, newest first), `fused_score`, `raw_score`, `triage_rating` (highest first; all three need `topic`; `triage_rating` lists only papers with a current abstract rating for the topic) |
| `topic` | a topic id (`tpc_...`) or the key of a topic that is not archived; only papers scored for it |
| `status` | `screened_out`, `waiting_input`, `queued`, `reviewing`, `complete`, `failed`, or `noted`: relevant by its title but not read, because it has no abstract and no text to read (see the paper view's `note`) |
| `triage` | `shortlisted` (on the abstract-triage short list), `rated` (has a current abstract rating), `waiting` (on the short list, no current rating yet, still offered to the model); for `topic` if given, else for any topic |
| `route` | a discovery route name (the list's `routes` gives the known ones) |
| `from`, `until` | discovery dates, inclusive, UTC |
| `q` | words in the title (plain text; `%` and `_` are matched literally) |

Item:

```json
{ "paper_id": "p_fc17cdcb21405e56", "title": "...", "status": "screened_out",
  "discovered_at": "2026-12-19T01:07:15Z", "first_published_date": "2025-07-22",
  "origin_route": "fixture:graded-corpus", "work_type": null, "language": null,
  "best_fused_score": 0.525, "raw_score": 0.392, "promotion_reason": null,
  "review_count": 0, "latest_review_at": null, "arxiv_id": null, "doi": "10.5555/demo.0058", "noted": false,
  "triage_rating": 3, "links": { "doi": "https://doi.org/10.5555/demo.0058" } }
```

`triage_rating` is the paper's current abstract rating (0-4) for `topic`, or its best current rating over topics
without `topic`; `null` when it has none. A rating is current when it was made under the topic's present definition
(its effective relevance hash: the question, seed sources and marked example papers) and the triage role's present
prompt.

`noted` is `true` for a paper that was noted, not read: it ranked high enough for a reading slot, but it has no
abstract and no text that could be read, so it was listed by its title instead. Its `status` stays what it was
(usually `screened_out`); filter with `status=noted`.

`raw_score` is the best unnormalized score (for `topic`: that topic's). `promotion_reason` is one of the reasons
listed under the paper view, or `null`. The answer also has `routes`.

### `GET /api/v1/papers/<paper_id>`

`paper_id` is `p_` and 16 hex digits. Sections, all always present:

| Key | What |
| --- | --- |
| `paper` | `paper_id`, `title`, `authors` (list), `abstract`, `first_published_date`, `latest_revision_date`, `source_version`, `origin_route`, `discovered_at`, `status`, `updated_at`, `work_type`, `language` |
| `identifiers` | `[{scheme, value}]` (doi, arxiv, openalex, ...) |
| `links` | `{arxiv?, doi?}` |
| `editions` | each version seen: `edition_id`, `edition_key`, `version_label`, `title`, `published_date`, `announcement_kind`, `first_seen_route`, `first_seen_at`, `abstract_added_at` |
| `discoveries` | each time a route found it: `route`, `discovered_at`, `announcement_kind`, `reported_publication_date`, `reported_rank` |
| `citation_counts` | `[{counted_by, citation_count, reported_at}]` |
| `withdrawal` | `null` or `{notice_kind, reported_by_route, detected_at}`: the paper was withdrawn or retracted |
| `possible_matches` | other papers that may be the same work: `[{other_paper_id, match_reason, resolution}]` |
| `scores` | per topic: `topic_id`, `topic_key`, `topic_status`, `raw_score`, `signals` (`question_similarity`, `seed_similarity`, `phrase_match_fraction`, `lexical_relevance`, `feedback_similarity`, `discovery_evidence`, `citation_prior`, each a number or `null`), `fused_score`, `fusion`, `scored_at`, `ranked_at`, `matched_phrases`, `title_only`, `title_only_comparison` (for a title-only score a sentence saying it was scored on the title only and which candidates it was compared with; otherwise `null`) |
| `triage` | per topic that rated the paper or lists it: `topic_id`, `topic_key`, `rating` (0-4 or `null`), `current` (made under the topic's present definition and prompt; a stale rating is not the paper's rating), `rated_at`, `model_identity`, `shortlisted`, `inclusion` (`top`, `new_release`, `exploration` or `null`), `fused_rank`, and `reason` (the model's sentence; operators only, `null` for a viewer, because it argues from the private question) |
| `exclusion` | `null`, or why the paper is kept out of the ranking pools (so it is not promoted): `{kind, reason, related_paper_id}`. `kind` is `possible_copy` or `work_type_or_language`. `reason` (a sentence) and `related_paper_id` are for operators only (they may name a private example paper); a viewer gets them as `null` |
| `promotion` | `null` or `promotion_reason` (`new_release`, `topic_share`, `spare_slot`, `direct`, `reference`, or `near_cutoff` from an earlier version), `topic_key`, `best_topic_key`, `screening_score`, `unnormalized_score`, `normalization_pool_size`, `priority_class`, `promoted_at`, `fusion`, `explanation` (an object: `rank_in_topic`, `pool_size`, `redundancy`, `fused_score`, `fusion`, `fusion_note`, `matched_phrases`, `most_similar_taken_paper_id`, `signal_order`, and `signals` with per-signal `{raw, percentile, weight}` plus `standard_score` under `[screening] normalization = "standard"`; `closest_seed_ids` for operators only) |
| `note` | `null`, or the paper was noted, not read: `still_without_text` (`false` once an abstract or a usable text arrived: it is back in the ranking pools), `noted_at`, `note_reason` (`no_text_to_read`: no abstract and no text to read when promotion reached it; `text_did_not_arrive`: promoted for a full text that did not arrive), `reason_text` (a sentence), `topic_key`, `rank_in_topic`, `pool_size`, `triage_rating` (0-4 from the title, or `null`) |
| `source_texts` | per edition: `edition_id`, `acquisition_status`, `text_route`, `extraction_status`, `extracted_text_characters`, `attempts`, `last_error`, `acquired_at`, `updated_at` (no file paths) |
| `jobs` | the paper's jobs, newest first (at most 50): `job_id`, `kind`, `status`, `priority`, `attempts`, `max_attempts`, `due_at`, `last_error`, `created_at`, `updated_at` |
| `reviews` | every review, newest first: `review_id`, `edition_id`, `coverage`, `reading_generation`, `role_name`, `prompt_version`, `model_identity`, `completed_at` |
| `review` | the newest review (or the one `review_id=` names) in full, or `null`: the summary fields above plus `content` (`one_sentence_summary`, `research_question`, `method`, `evaluation_setting`, `assumptions`, `results`, `limitations`, `reviewer_inferences`, `ambiguous_passages`, `parser_problems`, `insufficient_evidence`; statements carry `evidence` passage ids), `reading_record` (which sections were read), `evidence_passages` (`passage_id`, `page_number`, `section_title`, `passage_text`), `topic_assessments` (per topic: `topic_id`, `topic_key`, `topic_score`, `reassessment`, `assessed_at`, `content` with `ratings` (`question_fit`, `method_fit`, `evidence_strength`, `relative_value`, each `{rating}`, plus `explanation` for operators) and `scoring`, `content_is_complete`), `comparisons` (`comparison_id`, `topic_key`, `other_review_id`, `other_paper_id`, `other_title`, `completed_at`, `content`: the comparison role's answer as an object) |
| `feedback` | verdicts given: `verdict`, `topic_key`, `given_by`, `given_at`, `note` (operators only) |
| `report_appearances` | `[{report_date, rank, entry_label}]` |

### `GET /api/v1/topics` and `/api/v1/topics/<ref>`

List item: `topic_id`, `topic_key`, `status` (`active`, `paused`, `archived`), `priority`, `expires_on`,
`revision`, `replaces_topic_id`, `created_at`, `updated_at`, `archived_at`, `funnel`, `phrases`
(counts per status: `proposed`, `approved`, `rejected`, `retired`), and `question` for operators. Archived topics
only with `include_archived=1`.

`funnel`: `scored_candidates`, `ranked_candidates`, `promoted_papers`, `assessed_reviews`, `reported_papers`,
`relevant_verdicts`, `not_relevant_verdicts`, `seed_verdicts` (the latest verdict per paper counts),
`noted_papers` (noted, not read, by the topic's selection, all time), and `shortlisted` and `triaged` (papers on
the topic's abstract-triage short list now, and of them with a current rating; `null` without a short list).

Detail (`<ref>` is a `tpc_` id, or the key of a topic that is not archived): the list fields plus
`arxiv_categories`, `phrase_notice` (show it beside the phrase controls: an approved phrase is sent to the paper
providers; the question never is, and the sentence says, for this installation's model routing, whether a role
sends it to a hosted model), `question_reaches_hosted_model` (whether any role runs on a hosted model), `triage`
(`null` without a short list; else the topic's line of the overview's `triage` plus `short_list`: `[{paper_id,
title, inclusion, fused_rank, rating, first_shortlisted_at}]`, best fused rank first, `rating` `null` while it
waits), `phrases` (`query_id`, `phrase`, `origin`, `status`, `suggestion_reason`, `suggested_from_paper_id`,
`suggested_from_title`, `created_at`, `decided_at`, `decided_by`), `revisions` (`revision`, `arxiv_categories`,
`relevance_sha256`, `change_note`, `created_at`, `created_by`, and `question` for operators), `coverage` (per
discovery route that searched for the topic: `coverage_key`, `route_family`, `topic_id`, `query_id`,
`public_value` (the phrase or category searched), `last_run_at`, `records_returned`, `new_records`, `outcome`
(`ran`, `idle`, `blocked`, `off`), `stop_reason`, `plan_progress` (historical search progress or `null`),
`left_out_by_reason` (new records the admission filter left out, per reason)), `fusion_fit` (`null` or the
learned-fusion decision: `decision`, `decision_reason`, `weights`, `relevant_labels`, `not_relevant_labels`,
`weak_negatives`, `learned_quality`, `default_quality`, `labels_sha256`, `fitted_at`), and
`private_fields_included`. Operators also get `question`, `example_papers`, `zotero_collections`, `csl_json_files`.

### `GET /api/v1/activity/log`, `/activity/jobs`, `/activity/providers`

Log item: `activity_id`, `parent_activity_id`, `component` (filter values: `collect`, `work`, `report`,
`scheduler`, `other`), `step`, `process_id`, `started_at`, `finished_at` (`null` while open), `outcome`, `note`, `detail`
(an object).

Job item: `job_id`, `kind`, `paper_id`, `paper_title`, `status` (`queued`, `running`, `waiting_for_batch`,
`done`, `failed`), `priority`, `attempts`, `max_attempts`, `due_at`, `last_error_component`, `last_error`,
`created_at`, `updated_at`. Filter with `status=failed` for the failures, `status=waiting_for_batch` for parked
jobs.

Providers: `since`, `hours`, and per provider: `provider_name`, `requests_by_outcome` (counts per outcome in the
window, e.g. `ok`, `rate_limited`, `error`), `budget_date` (UTC), `requests_reserved_today`,
`daily_request_budget`, `daily_request_budget_without_credential`, `cost_spent_today`, `daily_cost_allowance`,
`display_name` (the provider in words, e.g. "OpenAlex"), `paused_until` (`null` unless a pause of the whole
provider is in force now), `consecutive_failures`, `last_error`, and `paused_operations`: one item per paused
request kind of that provider whose pause is in force, `operation` (e.g. `semantic_search`), `operation_name` (in
words), `paused_until`, `consecutive_failures`, `message` (the `paperwatch status` sentence, ending "other
<provider> requests continue"). A provider with only a paused operation is not paused: its other requests go on.

### `GET /api/v1/models`

`since`, `days`, `models` (as in the overview), `spend` (as in the overview), `batch_work` (as in the overview),
`by_day` (per UTC day, model and role: `calls`, `hosted_calls`, `input_tokens`, `output_tokens`,
`cache_read_tokens`, `cache_write_tokens`, `cost_usd`, `fallback_calls`, `duration_seconds`), `outcomes` (per
model, role and outcome: `calls`; batch outcomes are `batch_errored`, `batch_expired`, `batch_canceled`,
`batch_duplicate`, and `refused`), `durations` (per model and role over successful calls: `p50_seconds`,
`p90_seconds`, `p99_seconds`, `max_seconds`).

### `GET /api/v1/quality`

`runs` (evaluation runs, newest first, paged: `run_id`, `run_at`, `label_source`, `label_source_detail`,
`embedder_identity`, `settings_fingerprint`, `relevance_threshold`, `topic_count`, and `scores`
`[{configuration, metric, value}]` such as `{"configuration": "full", "metric": "ndcg@10", "value": 0.61}`;
empty if no evaluation was run; filter with `label_source` = `graded_corpus`, `held_out_seeds`,
`assessor_ratings`, `operator_grades`), and `topics` (per active or paused
topic: `labels` `{relevant, not_relevant, seed}` and `fusion_fit`).

### `GET /api/v1/requests` and `/api/v1/requests/<id>`

Item: `request_id`, `requested_at`, `requested_by` (`dashboard:<login>` for an operator, `dashboard:operator` for a
viewer), `kind`, `status` (`pending`, `applied`, `rejected`, `failed`), `applied_at`, `topic_key`, `paper_id`, and
for operators `result_message` and `payload`. The list also has `pending_limit` (500). Filter with `status`.

### `GET /api/v1/status`

A part of the overview with nothing a paper, topic or report says: `generated_at`, `version`, `timezone`,
`local_date`; `parts` (`worker`: `state`, `running_jobs` (a count), `next_due_at`; `collector`: `state`, `since`,
`last_run` with `start`, `end`, `outcome`, `new_papers`, `promoted`, `failed_requests`; `report`: `state`,
`next_cutoff`, `next_report_date`, `latest` with `report_date`, `status`, `published_at`, `papers`; `model`: `state`,
`paused_until`, `consecutive_failures`, `calls_last_24h`); `next_events` (`at`, `kind`); `queue` (`kind`, `status`,
`job_count`, `earliest_due_at`); `funnel` (today's counts, numbers only); `triage` (the short-list sums, or
`null`); `models` (`name`, `backend`, `hosted`, `state`, `paused_until`, `consecutive_failures`,
`last_success_at`); `spend` (as in the overview); `alerts` (`kind`, `severity`, `subject`, `message`, `count`,
`paused_until`, as in the overview: no stored error text, no topic key);
`latest_report` (`report_date`, or `null`).

### `GET /api/v1/session`

```json
{ "viewer": "operator", "may_write": true,
  "operator": { "login": "token", "sign_in_method": "token", "session_expires_at": "2026-12-20T01:07:50Z" },
  "csrf_token": null,
  "viewer_access": "results",
  "sign_in": { "token": true, "tailscale": false },
  "banner": "",
  "timezone": "Europe/Berlin",
  "page_version": "3f9a1c2b7d4e8a60" }
```

`page_version` is a short hash of the page's files (every file under `static/`, by name and bytes), computed once
when the server starts and given to every viewer, also at `viewer_access = "none"`. A client that keeps a page
open should remember the first value it sees and, when a later answer differs, treat the server as upgraded: a
wall screen reloads, any other page tells its user to reload.

`banner` is `null` for a visitor at `viewer_access = "none"` (they see only the name, the clock and Sign in);
the operator always gets it.

`timezone` is the report's time zone (`[report] timezone`). The page shows every time in it, never in the
browser's zone, so a wall display and a phone agree.

A viewer gets `"viewer": "viewer"`, `"may_write": false` and `operator` `null`. `csrf_token` is `null`, except for
a request that is proved to come from a listed Tailscale login but did not send the session's secret: it is offered
the secret here (send it in `X-Paperwatch-Csrf` from then on). A token session's secret is never in this answer:
only the sign-in answer carries it. `viewer_access` says what a viewer may read. `sign_in` says which ways are on:
show the token field only if `token` is true.

## Writing: the request inbox

The dashboard **never writes the main database**. A change is a **request**: the server checks it and appends it
to `state/inbox/requests.sqlite3`. The scheduler (every few seconds), the worker (between jobs and while idle),
and `collect`, `work` and `report` (when they start) apply pending requests oldest first, with the same functions
the command line uses, and record the outcome. `paperwatch requests list|apply` shows and applies them by hand.
So a request is `pending` until one of those runs; with the scheduler running that is a few seconds.

### Every write

Every `POST` must carry all of these, or it is refused **before its body is read** (and the connection closed):

1. `Host` naming the dashboard (`421`);
2. a write path: `/api/v1/session`, `/api/v1/session/sign-out`, `/api/v1/requests` (`405`);
3. `Content-Type: application/json` (charset utf-8 or none) (`415`);
4. exactly one `Origin`, equal to the page's own origin (`http://127.0.0.1:8765`; `https://...` behind
   `tailscale serve`) (`403 wrong_origin`);
5. `X-Paperwatch-Request: 1` (`403 missing_request_header`);
6. `Sec-Fetch-Site`, if sent, `same-origin` or `none` (`403 cross_site`);
7. exactly one `Content-Length`, at most 16384, and no `Transfer-Encoding` (`411`, `413`);
8. except for signing in: an operator and the session's secret in `X-Paperwatch-Csrf` (`401 not_signed_in`).

Then the body must be a JSON object (`400 malformed_body`).

### `POST /api/v1/session` — sign in with the token

Body: `{"token": "<the operator token>"}` (exactly that key). Answer `200` with `Set-Cookie` and
`{"viewer": "operator", "may_write": true, "csrf_token": "...", "session_expires_at": "..."}`: `csrf_token` is the
session's secret, given only here. Wrong token: `401 wrong_token`, after a delay; token sign-in off: `403
token_sign_in_off`.

### `POST /api/v1/session/sign-out`

Body `{}`. Ends this session on the server (its cookie and secret no longer work anywhere, until the server
restarts or the session would have expired anyway) and clears the cookie. Needs the session's secret. To end every
session everywhere, also across restarts: `paperwatch dashboard sign-out-everywhere` (or make a new token).

### `POST /api/v1/requests`

Body: `{"kind": "<kind>", "payload": {...}}` (exactly those keys). The server checks the payload as the pipeline
will, and against the current state (the paper and topic exist, the phrase exists). Answer `202`:

```json
{ "request": { "request_id": 7, "requested_at": "...", "requested_by": "dashboard:token",
               "kind": "phrase_add", "status": "pending", "applied_at": null, "result_message": null,
               "topic_key": "rag-evaluation", "paper_id": null,
               "payload": { "topic_key": "rag-evaluation", "phrase": "faithfulness metrics" } } }
```

Then poll `GET /api/v1/requests/<request_id>` until `status` is not `pending`, and show `result_message`. A
request can still be `rejected` when applied (the state changed meanwhile, e.g. the topic was archived);
`failed` means an unexpected error, also with a message.

Example with curl (on the dashboard machine):

```sh
B=http://127.0.0.1:8765
curl -c jar -H 'Content-Type: application/json' -H "Origin: $B" -H 'X-Paperwatch-Request: 1' \
     -d '{"token": "<token>"}' $B/api/v1/session          # prints the csrf_token (the session's secret)
curl -b jar -H 'Content-Type: application/json' -H "Origin: $B" -H 'X-Paperwatch-Request: 1' \
     -H 'X-Paperwatch-Csrf: <csrf_token>' \
     -d '{"kind": "topic_pause", "payload": {"topic_key": "rag-evaluation"}}' $B/api/v1/requests
```

## Request kinds

All payloads are JSON objects; unknown fields are refused. Text may not hold control characters (newline and tab
are allowed in questions and notes). `topic_key`: lowercase letters, digits and `-`, as the command line accepts.
`change_note` (optional, at most 500 characters) is kept in the topic's history.

| Kind | Payload | Same as |
| --- | --- | --- |
| `topic_add` | `topic_key`, `question`, optional `arxiv_categories`, `public_queries`, `priority` (above 0, at most 100; default 1), `expires_on` (date), `change_note` | `paperwatch topic add` |
| `topic_edit` | `topic_key`, and `question` and/or `arxiv_categories`, optional `change_note` | `topic edit` |
| `topic_pause`, `topic_resume`, `topic_archive` | `topic_key`, optional `change_note` | `topic pause`/`resume`/`archive` |
| `topic_replace` | `topic_key`, `question`, optional `new_topic_key`, `arxiv_categories`, `public_queries`, `priority`, `expires_on`, `change_note` | `topic replace` |
| `topic_set_priority` | `topic_key`, `priority` (above 0, at most 100) | `topic priority` |
| `topic_set_expiry` | `topic_key`, `expires_on` (date, or `null` for never) | `topic expire` |
| `phrase_add` | `topic_key`, `phrase` (approved at once) | `topic phrase add` |
| `phrase_approve`, `phrase_reject`, `phrase_retire` | `topic_key`, `phrase` | `topic phrase approve`/`reject`/`retire` |
| `paper_feedback` | `paper_id`, `verdict` (`relevant`, `not_relevant`, `seed`), optional `topic_key`, `note` | `paperwatch feedback` |
| `paper_read_next` | `paper_id` | `paperwatch reread`'s priority: queue its reading before all other work |

Not offered from the page: a topic's example papers (seeds), Zotero and CSL JSON sources (they are private, and
the sources name local files and credentials), and
starting a collection, pausing or resuming the worker (no function exists for these yet).

## What the page must do

- Read `/api/v1/session` first. Show write controls only when `may_write` is true. Keep the session's secret (the
  sign-in answer's `csrf_token`, or the one the session answer offers) in `sessionStorage`, under one key, and
  send it in `X-Paperwatch-Csrf` with every request; send writes with `X-Paperwatch-Request: 1` and
  `Content-Type: application/json`, using `fetch(..., {credentials: "same-origin"})`. Forget it on sign-out and
  when the session answers `viewer` although it was sent. A wall screen never sends it.
- Show what `viewer_access` allows a viewer: every view, the status view, or only the sign-in.
- Insert every text from the API with `textContent`. Use only the `links` URLs as `href`.
- Show `phrase_notice` next to the phrase controls, and do not show a topic's question field to viewers (it is
  not there).
- After a write, poll the request until it leaves `pending`; say "waiting for the pipeline" meanwhile.
- On `401` or `403`, read the session again (it may have ended); on `503`, retry later.

The page that does this is `static/index.html` with its ES modules under `static/js/` and one style sheet,
`static/css/dashboard.css`. The server serves exactly the files in its fixed `STATIC_FILES` table (`/`,
`/css/dashboard.css`, `/js/<module>.js`); a request path is never turned into a file path, and a test checks that
the table and the files on disk agree. The page's hash routes (`#/`, `#/reports/<date>`, `#/papers/<paper_id>`,
`#/topics/<key>`, `#/activity`, `#/models`, `#/quality`, `#/requests`, and `#/wall` or `/?wall=1` for wall
mode) are client-side only: the server sees only `/` and the API.

## Where coming features go

These do not exist yet; their place in the API is fixed so the page can be built now:

- **Batches and parked jobs** (exist): `overview.batch_work`, `overview.queue` (status `waiting_for_batch`),
  `activity/jobs?status=waiting_for_batch`, `models.batch_work`, `models.outcomes` (batch outcomes),
  `spend.may_still_arrive_usd`.
- **Promotion exclusions** (exist): the paper view's `exclusion` and `overview.funnel.excluded_by_kind`. Still to
  come: an `excluded` value for the papers list `status` filter, and an `excluded` count in each topic's `funnel`
  (queries in `storage/dashboard_paper_queries.py` and `dashboard_topic_queries.py`).
- **The new-release share** (exists as a promotion reason): `overview.funnel.promoted_by_reason.new_release` and
  `promotion.promotion_reason` on the paper. Still to come: a budget line in `overview.budgets`
  (`{"label": "New-release share", "used": n, "limit": m}`) once the share's limit is a setting the plan reports.
- **Triage** (exists): `overview.triage`, `overview.funnel.shortlisted`/`triaged`, each topic's
  `funnel.shortlisted`/`triaged` and `triage`, the papers list's `triage` filter, `triage_rating` and
  `sort=triage_rating`, and the paper view's `triage`.
