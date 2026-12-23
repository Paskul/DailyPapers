# Changelog

Notable changes. The [Unreleased] section is written by hand; the notes of a GitHub release are generated from the
Conventional Commit messages with [git-cliff](https://git-cliff.org) (`cliff.toml`). Versions follow
[Semantic Versioning](https://semver.org); before 1.0.0, a minor version may change behavior.

## [Unreleased]

The first version meant for other people. It is not tagged yet; the package version is 0.1.0.

### Breaking changes

An installation made from an earlier development version needs the steps in
[docs/UPGRADING.md](docs/UPGRADING.md).

- **A new database layout, with no migration.** A database of the earlier layout is refused with a message and never
  modified. Move `state/` aside and run `paperwatch init`; notes and reports under `output/` stay readable.
- **Five settings were removed** and are refused with what replaced each: `collection.daily_new_candidate_budget`,
  `collection.current_release_reserved_candidates`, `collection.category_feed_candidate_limit` and
  `collection.historical_reserved_candidates` (replaced by `collection.candidate_safety_limit_per_run`), and
  `model.required_context_tokens` (renamed `model.context_window_tokens`).
- The command `paperwatch monitor` is now `paperwatch dashboard`, and `[setup] monitor_port` is now `dashboard_port`.
  The old names still work for now, with a note.
- `[setup] mode` defaults to `"local"`: everything runs as you, without sudo, on Linux or macOS. The hardened
  deployment is opt-in with `mode = "hardened"`.
- `[report] timezone` is no longer set by the template: the machine's zone is used, and `paperwatch init` writes it
  into a new home's settings. `[screening] embedding_threads` defaults to 0, every core.
- The loader refuses unknown tables and keys and values that cannot work, and reports every problem in one run.

### Getting started

- `paperwatch demo`: the whole pipeline on 72 invented papers, offline, in about a second, then the dashboard.
- `paperwatch run`: the daily schedule (collect, work, report, and with `--dashboard` the dashboard) in one command,
  without systemd. `run --once` shows each step as it happens, ends with a summary (its counts include the other
  readings), and publishes a report with what it just read.
- The daily report ends with an "Also read" section: every other paper read since the previous report, with its
  reading priority, a link to its note, its topic, its paper id and, when it is not simply below the threshold, why it
  was not ranked.
- `paperwatch report --now` publishes today's report cut off at the current time.
- `paperwatch embedder install` and `embedder status` download and verify the pinned screening model.
- `paperwatch init` makes a home that other accounts cannot read, writes the detected time zone, and points at the
  demo. `doctor` checks the container runtime and the extractor image, names the report time zone, and lists what a
  hosted model would receive.
- `paperwatch status` prints a short summary by default; `--all` or a section name prints more.
- macOS is supported for the local mode.

### Topics

- Topics live in the database with numbered revisions, a life cycle (active, paused, archived), priorities and
  expiry dates: `paperwatch topic` adds, edits, pauses, replaces, archives, and applies or exports a topics file.
- A topic's example papers are its seeds. Readings of a paused topic wait; archiving ends them.
- When a topic's question or seeds change, saved readings are re-assessed against it.
- The model may propose public search phrases from well-rated readings; they are sent nowhere until approved.

### Finding papers

- New discovery routes: citing works, OpenAlex semantic search, related works, Semantic Scholar recommendations,
  and the core references of each topic's best candidates (the works several of them cite).
- Every provider record becomes a candidate, bounded only by a per-run safety limit; candidates that never mattered
  are deleted after 90 days, except what the historical search of an active or paused topic found. Works of
  non-research types and other languages are left out.
- Each approved phrase gets its own historical search, weighted toward recent years. It looks at up to 8,000 works
  per topic, spread over many runs (`[collection] historical_candidates_per_topic`, 300 before). A search that had
  ended at the old limit goes on, and a settings file that still holds the old default of 300 gets the new one.
- A weekly search finds the works that OpenAlex lists up to 90 days after their publication, which a daily search by
  date never sees (`[collection] openalex_late_window_days`). The weekly look at who cites a paper finds late works too.
- Without an OpenAlex key, the keyless daily allowance is spent on discovery and the collector stops when it is
  spent.
- A refusal that may pass is retried once; a repeated 429 pauses only the refused operation. `status` and `doctor`
  show the pauses.
- A work, phrase or batch whose own request was sent and failed waits a week before it is asked again, instead of
  stopping its stage on every run. A pause in force, a used-up budget or a rate limit (HTTP 429) never counts against
  the record asked.
- A reviewed paper whose references were blocked by a provider pause or a used-up budget is no longer given up; one
  whose own lookup always fails is given up after three attempts instead of stopping reference following and pausing
  OpenAlex on every run.
- A `reference_lists` answer that does not hold a parent's work no longer drops that parent for good: it is asked for
  again on later runs (at most 100 such parents per run) and stored as having no provider record after three answers
  without it.
- The full-text stage waits out a short pause of the downloads it needs even while another operation of the same
  provider is paused for longer.

### Ranking and selection

- Seven signals (question and seed similarity, phrase match, BM25 lexical relevance, your feedback, discovery
  evidence, a citation prior), three fusions (`weighted`, `rrf`, `learned`) and standard-score normalization by
  default. `paperwatch feedback` and `paperwatch explain`.
- Abstract triage: the model rates each topic's short list 0 to 4 before anything is read; only papers rated 2 or
  higher are promoted, the best ratings first. A paper rated lower leaves the list and the next one takes its place, so
  older papers are reached after the first days too. A topic sends the model at most two short lists a day, plus its
  new releases.
- The daily limits start over at midnight in the report's time zone, no longer at midnight UTC.
- Choosing papers holds the database lock for seconds on a large database, no longer for up to a minute.
- The collect that searches keeps reading slots open for the ratings it asks for (`collect --await-ratings`): a topic
  whose newly found papers wait for a rating spends none of its share yet, and the follow-up `collect
  --skip-searches` fills the slots from all ratings, best first. The follow-up pass is guaranteed in `run` and
  `run --once`: it runs as soon as the ratings arrive, at the latest 60 minutes after the collect started, unless the
  day's slots are used.
- Comparisons are queued only for reviews whose best topic score reaches `[report] minimum_reading_priority`, so the
  daily limit goes to papers the report shows.
- Promotion takes the best-ranked papers and skips only near-duplicates. Possible copies of a paper are kept out of the
  ranking, and a paper with a confirmed identifier wins such a pair.
- Choosing papers without the model's ratings is gone, because it chose worse ones, and with it `[screening.triage]
  enabled`, `near_cutoff_promotions`, `diversity`, `new_release_minimum_score`, `new_release_rank_window` and the
  `+diversity` rows of `evaluate ranking`. A settings file with these lines still loads; only `enabled = false` is
  refused. While no model answers, papers are still chosen by the ranking alone.
- Candidates without an abstract are ranked against each other and, when no text can be read, listed in the report
  by title instead of being read from the title.
- `paperwatch evaluate ranking` measures the production ranking path on a graded corpus, held-out seeds or the
  assessor's ratings, and with `--labels FILE.csv` against your own yes/no grades: `label-sample` writes the sheet to
  fill in. Grades never train the ranking. `screening-calibration` helps to check it too.

### Reading papers

- A paper on arXiv is read from arXiv's HTML version, in which tables, exponents and subscripts survive. Its PDF is
  used when there is no HTML version or a broken one. This needs no container, so a home without the PDF extractor now
  reads most new arXiv papers in full.
- The papers chosen after the ratings get their full text. Before, the pass that chooses most of a day's papers
  downloaded nothing, so `run` and `run --once` read nearly all of them from their abstracts, also with a working PDF
  extractor. `collect --skip-searches` now skips only the searches; `[collection] daily_source_text_budget = 0` keeps
  every run from downloading full texts.
- The headings of ICLR and IEEE papers are recognized in the text of a PDF, so their reference lists no longer go to the
  model as if they were part of the paper. Table cells that look like page numbers are kept, and "10⁶" stays 10^6
  instead of becoming 106.

### Models

- Named models and per-role routing: `[models.<name>]` and `[roles.<name>] model`.
- A hosted backend for the Anthropic API, off unless `[privacy] allow_hosted_models = true`, with daily and monthly
  spend limits that reserve each call's worst case, the provider's refusal fallback, and an optional batch route at
  half the price.
- Claude Opus 5.6 and Claude Sonnet 5.6 are known models. The lists of their answers have a closing item, because
  these models may stop a list after its first item. Opus 5.6 needs 30-day data retention at Anthropic.
- An answer that a hosted model did not finish is discarded and asked for once more, instead of being read as complete.
- `paperwatch evaluate reading OUTPUT.md` reads papers in one call and section by section, and writes both readings
  side by side without saying which is which, so that you can judge which way your model reads better.
- The worker runs several jobs at once, bounded by each model's slots, and reads a paper's sections side by side.
- The host corrects citations where that needs no guessing before it rejects an answer, and keeps the answers it
  rejected or corrected. A number in a claim must be stated by a cited passage.
- The check of numbers no longer lets a wrong one through after words such as "level", "step" or "case", and no longer
  refuses a true one for its spelling in the PDF ("10, 000", "1 × 10−4", "3-5x", a superscript the PDF text lost). A
  quotation may differ in spacing or leave out a citation mark; one that is cut inside a word or a number is refused.
- `repair_attempts` of a model (1 by default, 0 to 5) says how often an answer that fails the automatic checks is sent
  back for correction before its job fails.

### Dashboard

- A new dashboard on a JSON API ([docs/DASHBOARD_API.md](docs/DASHBOARD_API.md)): overview, reports, papers,
  topics, activity, models and spend, ranking quality, requests, and a wall mode.
- An operator signs in with a token or a proved Tailscale login and can steer topics and papers; changes go through
  a separate request inbox. `[dashboard] viewer_access` (`results`, `status`, `none`) sets what everyone else reads.
- `[display] banner` adds a line to every report, note and the dashboard.
- The daily report gives each paper's main result and one limitation, each with its evidence. The report page shows
  them too, links to the paper itself, and has the buttons Relevant and Not relevant.
- The paper page shows the reading priority that counts, not the one the model proposed, and the papers list keeps
  the rows you loaded when it refreshes.
- Reading slots that a collect keeps open while new abstracts await their ratings are shown as kept open, never as
  empty, on the dashboard and in `paperwatch status`; a triage fallback to the fused order is an alert, so it also
  shows on the wall screen.
- The wall screen shows every panel whole (health checks one per item and never shortened, "Today" without its
  sentences, as many whole alerts as fit and a count of the rest). The header names the weekday a token session ends.
- The session answer carries `page_version`, a hash of the page's files: a wall screen left open across an upgrade
  reloads itself, and any other open page says "paperwatch was updated: reload the page".

### Keeping it running

- `paperwatch status` and the dashboard show one list of alerts. New in it: a collection or report that is overdue, a
  `paperwatch run` that died, readings that no worker takes, and a report that was started and never published. The
  dashboard says whether `paperwatch run` keeps the schedule.
- A report that crashed is finished before the next one, with the papers it had chosen. After three failed tries it is
  set aside and named. Only a published report counts as having recommended a paper.
- `paperwatch run` stops a collect after two hours, and a report 20 minutes after the writer's deadline, and tries
  again. Closing its terminal stops the worker and the dashboard too.
- A database of version 1 is migrated by `paperwatch init` ([docs/UPGRADING.md](docs/UPGRADING.md)). Version 2 makes
  the dashboard and the clean-up of old candidates faster. `init` first writes a copy to `state/backups/` and keeps the
  newest three; it migrates nothing while paperwatch still runs or when the database does not match its version.
- A full disk is named as the cause. The reading it interrupts is not counted as failed, and the worker waits ten
  minutes before it goes on.
- `paperwatch backup` no longer writes an empty copy when the path of the home holds `#` or `?`.
- A paper comes back into a report as an update only when the text of its new version changes a result's number or an
  assumption, not when the second reading words them differently or the PDF of one version lost a superscript.

### Security

- A hosted model is accepted only at the Anthropic API or a loopback address, and its key file only when it is
  private to the account.
- No request to a provider is built from your own papers while seed lookups are off.
- Identifiers and paths with dot segments are refused; numbers in the evidence checks are read within bounds;
  addresses are defanged and hiding characters removed from untrusted text, in linear time; an XML document with a
  document type or entity declaration is refused.
- A record joins another paper only through an own or confirmed identifier.
- Note and report paths are built only from internal ids; no state or output file is opened through a link;
  `paperwatch backup` copies nothing through a link.
- The dashboard proves the operator, scopes sessions by origin, keeps private text, paths and logins from viewers,
  and bounds what a visitor can make it do.
- The hardened deployment keeps other local accounts off the dashboard port, and can open the hosted model API to
  the worker account alone as an explicit opt-in.

### Packaging and documentation

- The one-day pilot scripts and units are removed. A server that still has the pilot units of 0.1 is told by
  `setup.sh` to finish them first with `sudo systemctl start paperwatch-pilot-finish.service`.
- The hardened deployment's checklist moved to [docs/HARDENED_CHECKLIST.md](docs/HARDENED_CHECKLIST.md).
- A `Dockerfile` and `compose.yaml` for the local mode, and a macOS test job in CI. The Deployment workflow starts the
  Docker setup and installs the hardened deployment on a fresh Ubuntu machine, every week and when their files change.
- The hardened deployment installs under a strict umask, does not fail its access check when no PDF extractor is set
  up, leaves a running worker alone when `./setup.sh` runs twice before you log in again, and stops before it changes
  anything when `sudo`, `systemctl` or `nft` is missing.
- The README, SECURITY.md, CONTRIBUTING.md and the documents under `docs/` were rewritten to match the code; the
  README shows the dashboard and its wall mode on the demo's data.
- A test records a digest of the database schema, so a schema change is always deliberate.

## Before 0.1.0

The project was built before it used Conventional Commits; its earlier history is in `git log`.
