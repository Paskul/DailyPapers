# DailyPapers (`paperwatch`)

[![CI](https://github.com/Paskul/DailyPapers/actions/workflows/ci.yml/badge.svg)](https://github.com/Paskul/DailyPapers/actions/workflows/ci.yml)
[![CodeQL](https://github.com/Paskul/DailyPapers/actions/workflows/codeql.yml/badge.svg)](https://github.com/Paskul/DailyPapers/actions/workflows/codeql.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12 | 3.13 | 3.14](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue.svg)

paperwatch finds new and older research papers for questions you care about, every day. It ranks every candidate
on your own computer, has a language model read the best ones and check every claim against the paper's text, and
writes one Markdown report per day plus a note per paper. A web dashboard shows what it is doing and what it found.

![The dashboard's overview, showing the offline demo's invented papers](docs/images/dashboard-overview.jpg)

paperwatch is early software. Read [Status](#status) before you rely on it.

## Contents

- [Quick start](#quick-start): try it in a minute, then set up your own topics
- [How it works](#how-it-works)
- [Topics](#topics)
- [Choosing a model](#choosing-a-model): local, hosted, or one per role
- [Full text](#full-text): the PDF extractor
- [Running every day](#running-every-day)
- [The dashboard](#the-dashboard), over Tailscale or an SSH tunnel
- [Security and privacy](#security-and-privacy): what leaves your machine, and when
- [Commands](#commands)
- [Configuration](#configuration), section by section
- [Troubleshooting](#troubleshooting)
- [Setup script and the hardened Linux deployment](#setup-script-and-the-hardened-linux-deployment) (optional)
- [Containers](#containers)
- [Status](#status): what was tested, and what was not
- [Project layout](#project-layout), [development](#development), [licence](#licence)

Further documents: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (how the code is put together),
[docs/RANKING.md](docs/RANKING.md) (how papers are ranked, with measurements),
[docs/PERFORMANCE.md](docs/PERFORMANCE.md) (time and cost of a day), [docs/DASHBOARD_API.md](docs/DASHBOARD_API.md)
(the dashboard's JSON API), [docs/UPGRADING.md](docs/UPGRADING.md) (updating an installation),
[SECURITY.md](SECURITY.md), [CONTRIBUTING.md](CONTRIBUTING.md), [CHANGELOG.md](CHANGELOG.md).

## Quick start

You need Linux or macOS and Python 3.12, 3.13 or 3.14. Windows is not supported (the code uses POSIX file locks).
The prebuilt packages paperwatch depends on exist for Linux on x86-64 or arm64 (glibc 2.28 or newer) and for macOS 14
or newer on Apple silicon.

### 1. Install from a clone

paperwatch is installed from its repository; it is not published on a package index.

```bash
git clone https://github.com/Paskul/DailyPapers.git
cd DailyPapers
uv sync                       # with uv (https://docs.astral.sh/uv/): the exact versions in uv.lock
source .venv/bin/activate
```

Without uv, use a virtual environment and pip (this resolves the newest allowed versions instead of the locked
ones):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 2. Try it in a minute

```bash
paperwatch demo
```

The demo needs no settings, no model server, no download and no network. It makes a temporary home, loads 72
invented papers for three invented topics, ranks them, lets an offline stand-in model "read" the best 30 (its
answers are sentences copied from each abstract), writes a report, and serves the dashboard on
`http://127.0.0.1:8765/` until you press Ctrl+C. Then it deletes the home. A shortened run:

```text
[1/4] Loading 72 example papers and 3 topics ...
[2/4] Collecting: screening every paper against each topic and queueing the best for reading ...
      Promotion: 30 papers queued for review now (3 as new releases, 26 by topic share, 1 by spare slot, ...)
[3/4] Reading: the stand-in model works through 33 queued reading jobs ...
[4/4] Reporting: writing today's report ...

Done in 0.3 s. What it wrote:
  report  .../output/daily/2026-12-20.md  (15 papers)
  notes   .../output/papers  (30 notes, one per paper read)
```

`paperwatch demo --keep --no-dashboard` keeps the files so you can read them. The demo ranks with a word-hashing
stand-in instead of the real embedding model, so its ranking figures understate the tool; it does not show a real
model, the paper providers, full-text reading or the daily schedule.

### 3. Your own home and topics

A **home** is one directory that holds everything: the settings (`config.toml`), the database (`state/`), the
reports and notes (`output/`) and the screening model (`models/`).

```bash
paperwatch --home ~/paperwatch init        # creates the home, readable by you only
export PAPERWATCH_HOME=~/paperwatch        # so later commands need no --home

paperwatch topic add team-safety \
    --question "Can a runtime monitor reject a joint robot plan before it blocks a human exit?" \
    --phrase "multi-robot runtime assurance" --phrase "runtime verification mobile robots" \
    --category cs.RO --category cs.MA
```

A **topic** is one research interest. Its **question** is private: it is never sent to a paper provider. Its
**phrases** and **arXiv categories** are public: the collector sends them to arXiv, OpenAlex and Semantic Scholar.
See [Topics](#topics).

### 4. The screening model and a language model

```bash
paperwatch embedder install    # downloads the pinned embedding model once: about 436 MB, hash-checked
```

paperwatch ranks every candidate with this small embedding model on your CPU. On a first run, embedding about 1,400
abstracts takes about 3.5 minutes on 8 cores; each paper is embedded once and the result is kept.

Reading needs a language model. The default is a local [llama.cpp](https://github.com/ggml-org/llama.cpp) server
on this machine, with a model that supports JSON-schema output and has 81,920 tokens of context per slot:

```bash
llama-server -m <your-model>.gguf --alias qwen-local --host 127.0.0.1 --port 8080 \
    --ctx-size 81920 --parallel 1 --offline
```

`--parallel 1` matters: llama.cpp splits `--ctx-size` between its slots, and paperwatch checks the context of one
slot against `[model] context_window_tokens` (81920 by default). Run the server without `--tools`, `--agent`,
`--mcp-servers-*`, `--ui-mcp-proxy`, `-hf` or `--model-url`; `doctor` fails if the server offers the model tools.
A hosted model is the other choice ([Choosing a model](#choosing-a-model)).

### 5. Check, then run once

```bash
paperwatch doctor          # PASS / WARN / FAIL for every part, with a hint under each failure
paperwatch run --once      # collect, rate abstracts, read the best papers, publish today's report
```

`run --once` collects, reads every job that is due, and publishes today's report with everything it has read (its
cutoff is the moment it publishes). The terminal shows each step as it happens; the full output of each command is in
`<home>/state/logs/<command>.log`. It ends with a summary. Shortened, for a home without the PDF extractor (the
lines have their real form; the times and numbers are an illustration, yours will differ):

```text
paperwatch run --once: /home/you/paperwatch; full logs in /home/you/paperwatch/state/logs
09:12:03 Collecting papers
09:12:41   OpenAlex recent (battery cycle life prediction): 1 page, 100 records, 96 new ...
09:15:10   Screening: 512 of 2,480 papers embedded (about 3 min left at the rate so far)
09:17:20   Abstract triage: 128 papers on the short lists, 0 rated, 128 waiting for a rating
09:17:25 Rating abstracts
09:24:30 Promoting from the ratings
09:25:02 Reading: 30 jobs due now (more may follow from them)
09:41:47   reading: review saved for paper p_57f496b17f27fec6 (full_text, 4 reading sections, best reading priority 65/100)
14:52:10 Publishing today's report
Done in 5 h 40 min. 2,480 papers found, 128 abstracts rated, 30 read (4 from the abstract only: the PDF extractor is not set up), 5 comparisons, 0 failed.
Report: /home/you/paperwatch/output/daily/2026-12-19.md (3 papers; 27 more read, listed under "Also read")
Needs attention:
  - the PDF extractor is not set up, so papers without an HTML version on arXiv are read from their abstracts: `paperwatch --home /home/you/paperwatch status collection` says how to set it up
Next: `paperwatch --home /home/you/paperwatch run --dashboard` keeps this running every day, with the dashboard;
      `paperwatch --home /home/you/paperwatch status` shows where everything stands; logs are in /home/you/paperwatch/state/logs
```

The "Abstract triage" line is cut in the terminal; in `collect.log` it goes on to say how many slots the collect kept
open for the ratings it has just asked for. That is why the first collect promotes nothing for a topic whose new
papers still wait for a rating: the pass after the ratings, "Promoting from the ratings" (`collect --skip-searches`),
fills the slots from all ratings, best first, and fetches the full text of the papers it chooses, so the best papers
found today are read today.

If today's report was already published, it is not changed: the run says how many finished readings wait for the
next report and where to read them now (the paper notes in `<home>/output/papers/` and the dashboard).

How long a first run takes depends mostly on the model. With a local model, one full-text reading took a median of
28 model-minutes on a 27-billion-parameter model with two workstation GPUs ([docs/PERFORMANCE.md](docs/PERFORMANCE.md)).
For a short first look, read abstracts only: set `[collection] daily_source_text_budget = 0` in `<home>/config.toml`.

### 6. Optional, and worth it

- **A free OpenAlex key.** Without a key, every client behind the same public address shares $0.10 of OpenAlex use
  per day, and only the first page of a recent search is served. A free key gives you your own $1 per day and paging:
  ten times the room. Request it yourself at openalex.org (paperwatch never does), then put it in the collector
  credentials file, `<home>/credentials/collector.toml` (mode 0600; start from
  [settings/collector_credentials.example.toml](settings/collector_credentials.example.toml)). Without a key the
  historical search advances slowly by design (a few pages per topic per run); older core literature then arrives
  mainly through the [core references](#how-it-works) and the references of papers that were read.
- **Full text from PDFs.** arXiv makes an HTML version of nearly every paper sent in as LaTeX since December 2023, and
  is adding older ones. It is read in full without further setup. PDFs need a container runtime; without one, all other
  papers are read from their abstracts. See [Full text](#full-text).
- **The dashboard and the daily schedule.** `paperwatch run --dashboard` keeps everything running. See
  [Running every day](#running-every-day).

There is also a setup script that does all of the above from one settings file, and can install a hardened Linux
deployment: see [Setup script](#setup-script-and-the-hardened-linux-deployment).

## How it works

```text
 arXiv, OpenAlex,                    your CPU                     a language model                output/
 Semantic Scholar, Zotero
 ──────────────────────    ─────────────────────────────   ──────────────────────────────   ──────────────────────
 collect ──► catalog ────► rank (embeddings, 7 signals) ──► rate abstracts (triage) ──┐      papers/<id>/*.md
 (fixed requests,          shortlist per topic              read · check · score ◄────┘ ──► comparisons/*.md
  spaced and budgeted)                                      compare · write the report  ──► daily/<date>.md
```

1. **Collect** (`paperwatch collect`) asks the paper providers for candidates: each topic's arXiv categories, keyword
   searches for its approved phrases (recent work, a weekly second look for work OpenAlex lists late, and, with a
   bounded budget, older work), papers that cite or are related to papers the topic already values, recommendations,
   and the **core references**: the works that several of a topic's best candidates cite, which are mostly the older
   papers a field builds on. Every paper is stored once, however many routes report it.
2. **Rank.** Every candidate gets a score for every active topic, on your CPU: similarity to the question and to the
   topic's example papers, word overlap, your feedback, how it was found, and citations, fused into one number
   ([docs/RANKING.md](docs/RANKING.md)).
3. **Triage.** The model rates the abstracts of each topic's short list from 0 to 4 against the question. Only
   papers rated 2 or higher get a reading slot, the best ratings first. This step is called **promotion**: a promoted
   paper is queued for a full reading. A paper rated lower leaves the short list and the next best one takes its place.
   Slots that no well-rated paper fills stay empty. `paperwatch run` and `run --once` start the collect that searches
   as `collect --await-ratings`. A topic whose newly found papers still wait for a rating keeps its reading slots
   open, and the follow-up `collect --skip-searches` fills them from all ratings, best rated first, and fetches the
   full text of the papers it promotes, so the day's best papers are read the same day. The follow-up runs as soon as
   the ratings arrive, at the latest 60 minutes after the collect started, and not at all once the day's reading slots
   are used.
4. **Read.** The worker (`paperwatch work`) reads each promoted paper (its full text when the collector could get it,
   else its abstract) in bounded sections, and writes a review in which every claim quotes the passage it comes from.
   Code checks every quotation, and the value of every number written in digits, against the passages the claim cites,
   and rejects what it cannot find there. The spelling may differ ("1e-4" for "1 × 10−4"). Not checked: units and
   percent signs, numbers written as words ("three"), digits that only name something ("Table 3", "GPT-4"), and the
   exponent of a letter ("n^2"); a label of one digit, such as "step 2", is refused only when the cited passages
   number their steps and have no step 2. The worker also scores
   the paper 0 to 100 for each topic, follows important references and compares papers on the same question. A
   comparison is queued only for a review whose best topic score reaches `[report] minimum_reading_priority`, so the
   daily comparison limit goes to papers the report shows; its partner is the closest comparable review and need not
   reach the threshold.
5. **Report** (`paperwatch report`) freezes the reviews finished before the daily cutoff (07:00 by default), has the
   model write an overview whose every claim is checked against the cited passages, and publishes
   `output/daily/<date>.md`. A published report never changes. Each ranked paper comes with its main result and one
   limitation from the reading, each cited to its passages. After the ranked papers, the report lists under "Also
   read" every other paper read since the previous report: its reading priority, a link to its reading note, its
   topic and its paper id, and why it was not ranked when the reason is not simply a score below
   `report.minimum_reading_priority` (at most 30 lines; a last line counts the rest). If one deserved better,
   `paperwatch feedback <paper id> relevant` tells the ranker.

A **role** is one kind of model task: `abstract_triage`, `section_reader`, `reviewer`, `topic_assessor`,
`research` (references to follow), `comparison`, `writer` (the report), `phrase_suggester` and `healthcheck`. Each
role can run on its own model. The model never gets tools: it receives plain text and answers in a fixed JSON form
that code checks.

All state lives in one SQLite database in `state/`. Notes and reports are plain Markdown with relative links, so
`output/` works as, or inside, an Obsidian vault.

## Topics

Topics live in the database. You change them with `paperwatch topic` (or from the dashboard), or write many at
once in a topics file and apply it.

```toml
[[topics]]
id = "team-safety"
question = "Can a runtime monitor reject a joint robot plan before it blocks a human exit?"   # private
public_queries = ["multi-robot runtime assurance", "runtime verification mobile robots"]       # sent to providers
arxiv_categories = ["cs.RO", "cs.MA"]                # categories to watch
zotero_collections = []                              # seed papers from Zotero (key in the credentials file)
csl_json_files = []                                  # seed papers from a CSL JSON export
example_papers = ["arxiv:2401.01234"]                # private example papers
priority = 1.0                                       # relative share of reading slots and search budget
expires_on = "2027-03-31"                            # the topic pauses itself after this date
```

```bash
paperwatch topic apply topics.toml      # add new topics, revise changed ones (--prune archives the ones left out)
paperwatch topic export topics.toml     # write the current topics (mode 0600: it holds your questions)
paperwatch topic list                   # status, revision, priority, phrases
```

- The **question** is shown only to your models: the local one, and a hosted one if you route a role to it. It is
  never sent to a paper provider.
- **Phrases** and **categories** of active topics are sent to providers. A phrase you add is approved at once. The
  model may *propose* phrases from good readings; a proposed phrase is sent nowhere until you approve it
  (`paperwatch topic phrase approve KEY PHRASE`).
- A **seed** is a paper that defines what a topic is about: an item of a Zotero collection or CSL JSON file, or an
  example paper. Seeds are reference points for ranking ("is this close to what I already value?") and are never
  recommended back to you. A topic needs a question, phrases, seeds, or a combination.
- With `[collector] allow_lookup_by_seed_identifier = false` (the default), no request to a provider is built from a
  paper you named or rated, even when a public search also found it. See [SECURITY.md](SECURITY.md), "What providers
  learn".
- `paperwatch topic edit` adds a revision; `topic replace` archives a topic and starts a new one without its scores.
  When a topic's question or seeds change, the next `collect` scores its candidates again and re-assesses up to
  `[reading] reassessments_per_topic_change` earlier readings against it.
- **Pausing** a topic stops its searches, screening, reports and readings: queued readings of papers that only paused
  or archived topics promoted wait until a topic of theirs is active again, and new editions of those papers are not
  read. Archiving or replacing a topic ends those queued readings (a reading already running finishes). A paper that
  an active topic also promoted is still read. Direct promotions and `paperwatch reread` are not affected.
- **Feedback.** `paperwatch feedback PAPER relevant|not-relevant|seed [--topic KEY]` records your verdict; it changes
  the ranking at the next `collect`. `paperwatch explain PAPER` says why a paper ranks where it does.
- To use a PDF you already have, put it into `<home>/local_sources/` named after its arXiv id or DOI
  (`2401.01234v2.pdf`, `10.1109_xyz.pdf`). It is used instead of a download.
- Papers from publishers that release no abstract are ranked against each other and listed in the report by title
  ("Relevant by title, not read") when no full text can be read; they are never read from the title alone.

## Choosing a model

Every role runs on a named model. `[model]` is the model called `default`; more models are `[models.<name>]`
tables, and `[roles.<name>] model = "<name>"` routes a role to one.

| Backend | What it is | Notes |
| --- | --- | --- |
| `llama_cpp` (default) | a local llama.cpp server on this machine | free; one request at a time; needs 81,920 tokens of context per slot by default |
| `anthropic` | the hosted Anthropic API | needs the optional dependency (`uv sync --extra anthropic` or `pip install -e '.[anthropic]'`), an API key, `[privacy] allow_hosted_models = true` and a spend limit above 0 |
| `fake` | an offline stand-in | for tests and the demo |

A local model never falls back to a hosted one. If a model stops answering, only the jobs of that model wait.

### A hosted model, and what it sends

```toml
[privacy]
allow_hosted_models = true

[spend]
daily_limit_usd = 2.0
monthly_limit_usd = 30.0

[models.hosted]
backend = "anthropic"
model = "claude-sonnet-5-6"
api_key_file = "secrets/anthropic_api_key"   # relative to the home; mode 0600, owned by you

[roles.abstract_triage]
model = "hosted"
```

By default nothing is sent to a hosted AI service. If you turn on a hosted model, each role routed to it sends its
instructions and input to the Anthropic API with your API key: topic questions (for the roles that read them), paper
titles, abstracts, full-text passages, and the section notes and reviews made from them. Roles you do not route stay
on the local model. `paperwatch doctor` lists every model, says which roles are hosted and what they receive, and
checks the key file. The key is read from `api_key_file` (only when it is a regular file of yours with no group or
world access) or from `ANTHROPIC_API_KEY`; never put it in `config.toml`.

**Cost.** Built-in prices, in US dollars per million tokens of input / output: `claude-opus-5-6` and `claude-opus-5-5`
4 / 20, `claude-sonnet-5-6` and `claude-sonnet-5-5` 2 / 10, `claude-haiku-5-5` 0.10 / 0.50 (prompts up to 100,000
tokens). The provider requires 30-day data retention for `claude-opus-5-6`. The 5.6 models always think, at the role's
`reasoning_effort` (`medium` where it is `server-default`); thinking is billed as output. A full reading of a long
paper takes about six calls; with the mean token counts measured on a local reasoning model
([docs/PERFORMANCE.md](docs/PERFORMANCE.md)), four section readings, a review and an assessment come to about 60,000
input and 34,000 output tokens, which would cost about $0.46 at Sonnet prices. This is an estimate from local token
counts, not a measurement against the API; a hosted model's answers may be shorter or longer. Abstract triage rates
at most two short lists a day for each topic, plus its new releases: for a topic with 10 daily slots 60 to 90
abstracts, an estimated 25,000 to 40,000 input and 4,000 to 7,000 output tokens. With `batch = true` on a hosted
model, calls that can wait go through the provider's batch interface at half the price; their jobs wait (most batches
end within an hour, all within 24 hours). The report writer is never batched.

**Spend limits.** `[spend] daily_limit_usd` and `monthly_limit_usd` (report time zone; 0 = no hosted spending at
all). Every hosted call reserves its worst case before it is sent; a call whose worst case does not fit is not sent,
and its job waits without using an attempt. The counted spend of a day or month never passes its limit. The
provider's bill for that period passes the limit only where a request cost more than its worst case: a prompt with
more tokens than UTF-8 bytes plus a framing allowance, a price above the configured one (or, for a refusal-fallback
attempt, above the dearest model in the price table), or a provider that bills more than one attempt per request for
a model the table says has no fallback. Batch requests count at an estimated maximum, so a batch adds to the bill
beyond the limit only where its prompts were larger than estimated.

**Refusals.** When a hosted model declines a request, the provider's fallback answers it with another of its own
models (`refusal_fallback = "default"`); `claude-haiku-5-5` has no fallback, and `"off"` turns it off. A refusal that
stands fails that paper's job.

Use an API key that this installation alone uses: batches created with the same key by another tool can be mistaken
for paperwatch's, and are then counted as possibly paid.

## Full text

For a paper on arXiv, paperwatch first asks for arXiv's HTML version of it: tables and formulas survive in it, and it
is read without further setup. When there is none, or it is broken, and for papers from elsewhere, paperwatch uses the
PDF.

PDFs and XML are parsed only inside a container with no network, a read-only root, no capabilities, a non-root user
and limits on memory, processes and time. Without a container runtime and the extractor image, a paper without an HTML
version on arXiv is read from its abstract only, and its review says so. To set the container up:

1. Install a container runtime. Linux: rootless Podman from your distribution (`sudo apt install podman`). macOS:
   `brew install podman`, then `podman machine init` and `podman machine start`. Docker also works in local mode:
   set `[extractor] container_runtime = "docker"` (Docker's daemon runs as root, so membership in the docker group
   is root-equivalent on that machine).
2. Build the image (it downloads a Debian base image once): `PAPERWATCH_CONTAINER_RUNTIME=podman
   deploy/build_extractor_image.sh ""`. It prints `image = "<64-hex id>"`.
3. Put that line into the `[extractor]` table of `<home>/config.toml`.
4. `paperwatch doctor` reports whether the runtime answers and has the image (it runs `<runtime> image inspect
   <image>`; it never pulls or builds).

The setup script does steps 2 and 3 for you. Source files that waited are extracted on the next `collect`. If the
extractor is configured but cannot run, `collect` prints `Extractor: NOT usable ...` once per run, downloads no PDF
in that run, and keeps the files that wait; nothing is marked failed. HTML versions are read meanwhile.

## Running every day

`paperwatch run` keeps the daily schedule in one long-running command:

- `collect` at each `[schedule] collect_times`, `work` all the time, and `report` at `[report] publish_time`, all in
  `[report] timezone` (`paperwatch init` writes the machine's zone there). A collection or report missed while the
  machine was off runs once when `run` starts.
- A report that was started and never published (a crash, a full disk, a power cut) is finished before the next one,
  with the papers it had chosen. If that fails 3 times, the later reports go on without it and may list its papers;
  `paperwatch status report` names it, and `paperwatch report --date D` tries it again.
- Each command runs as its own child process with its own network policy: only `collect` may reach paper providers.
  `run` itself opens no connection.
- With a local model, the worker is stopped while the report is written and started again afterwards.
- The collect that searches runs as `collect --await-ratings`, and a follow-up `collect --skip-searches` follows as
  soon as the ratings arrive, at the latest 60 minutes after it started: the day's best papers are read the same day.
  Ratings that arrive when the day's reading slots are used wait for the next collect time.
- A command that exits unexpectedly is started again after a growing delay. A failed `collect` is retried up to 3
  times for one scheduled collect time. A `collect` that runs longer than 2 hours is stopped and counts as failed; so
  is a `report` that runs 20 minutes longer than `[report] writer_deadline_minutes` (50 minutes by default).
- Ctrl+C, SIGTERM or closing the terminal stops the commands in order; one that does not stop within 60 seconds is
  killed. `nohup paperwatch run &` goes on without its terminal. Only one `run` per home: a second one exits with
  code 16.
- While `run` lives, `paperwatch status` and the dashboard say that it keeps the schedule. When something stops, they
  say so: `run` itself was killed or crashed, a collection or report should have ended by now (counted from the
  configured times), readings that no worker takes, an unfinished report. That holds for a home that `run` or the
  daily timers keep. In a home you run by hand, or from cron with `run --once`, nothing is ever called late: both
  say when papers were last collected.
- `--dashboard` also keeps the dashboard running; `--port`, `--listen-address` and `--allow-host` are passed to it.
- Each command's output goes to `<home>/state/logs/<command>.log`.

To keep `run` running on Linux, a systemd user unit (`~/.config/systemd/user/paperwatch-run.service`, then
`systemctl --user enable --now paperwatch-run` and `loginctl enable-linger` to keep it after logout):

```ini
[Unit]
Description=paperwatch daily schedule

[Service]
ExecStart=%h/DailyPapers/.venv/bin/paperwatch --home %h/paperwatch run --dashboard
Restart=on-failure
RestartSec=60
TimeoutStopSec=300
KillMode=mixed

[Install]
WantedBy=default.target
```

On macOS, a launchd agent that runs the same command with `RunAtLoad` and `KeepAlive` does the same. For one run a
day instead of a long-running process, cron works:
`15 7 * * * /path/to/.venv/bin/paperwatch --home /path/to/home run --once >> /path/to/home/state/logs/cron.log 2>&1`.

To run the steps by hand instead:

```bash
paperwatch collect
paperwatch work                # runs until stopped; --once runs one job; --concurrency N runs N jobs at once
paperwatch report --now        # publish today's report now, with everything read so far
```

A `collect` run by hand promotes from the ratings that exist, so the papers it finds are read after the next pass.
Add `--await-ratings` only when a `collect --skip-searches` will follow, which promotes from the ratings and fetches
the full text of the papers it chooses.

## The dashboard

```bash
paperwatch dashboard           # http://127.0.0.1:8765 ; a wall screen: http://127.0.0.1:8765/#/wall
```

The dashboard has views for the overview, reports, papers, topics, activity, models and spend, ranking quality and
requests. It listens only on loopback or on this machine's Tailscale address, opens the database read-only, and loads
nothing from other hosts.

**Who can do what.** The **operator** reads everything and can make changes; **viewers** are everybody else who can
open the address. What viewers may read is set with `[dashboard] viewer_access`:

- `results` (the default): papers and their readings, daily reports, topics by their key with their phrases and
  activity, jobs, models, spend and evaluation runs. Not a topic's question, example papers, notes, request
  contents, reasons the model gave from the question, or which papers are your examples or seeds. Report summaries,
  paper comparisons and suggested phrases are written with the question in view and can reveal what it is about;
  replacing exact copies of the question is a safeguard against accidents, not a privacy control. If your questions
  must stay private, use `status` or `none`.
- `status`: only what the pipeline is doing: whether the worker, collector and report are running, the queue, today's
  counts, models, spend and alerts. No paper, topic or report text.
- `none`: nothing but the sign-in.

On the dashboard machine every local account and program that can reach the port is a viewer. Behind
`tailscale serve`, every device and user your tailnet's access rules let through is a viewer. **Tailscale Funnel**
publishes the page to the whole internet: set `viewer_access = "none"` before you turn Funnel on.

**Becoming the operator.**

- *With the operator token, anywhere:* `paperwatch dashboard token` prints a token once; paste it into the page's
  sign-in. The page keeps the session's secret in that browser tab only, so a reload keeps you signed in and closing
  the tab ends it there. Signing out ends that session on the server (until the dashboard restarts or the session
  would have expired). You cannot end one other session on its own: `paperwatch dashboard sign-out-everywhere` ends
  every session, also across restarts. A wrong token is answered after about a second; there is no lockout.
- *With `tailscale serve` on Linux:* list your login in `[dashboard] tailscale_logins`, keep the dashboard on
  loopback, and put `tailscale serve` in front of it. The dashboard believes Tailscale's login header only from a
  connection made by `tailscaled` itself: it checks the owner of the connecting socket in `/proc/net/tcp`
  (`tailscaled` runs as `root` unless `[dashboard] tailscale_daemon_account` names another account). Another local
  account, an SSH tunnel or a local proxy that sends the same header is a viewer.
- *With `tailscale serve` elsewhere (macOS and other systems):* the owner of a connection cannot be checked, so the
  header is ignored and you sign in with the token. `trust_tailscale_header_from_any_local_process = true` makes the
  dashboard believe the header anyway; then every local account and process on the machine can act as the operator.
- *Without Tailscale:* from another machine, use an SSH tunnel and sign in with the token:
  `ssh -L 8765:127.0.0.1:8765 <host>`, then open `http://localhost:8765`.

The developers have not tried `tailscale serve` or the Linux socket-owner check against a real `tailscaled`: the
check was tested against crafted kernel tables only.

**Host names.** The dashboard answers only to `localhost`, `127.0.0.1`, `::1`, its listen address and the names you
add. To open it as `https://<machine>.<tailnet>.ts.net/` behind `tailscale serve`, add that name with
`paperwatch dashboard --allow-host <name>` or `[dashboard] allowed_host_names`.

**Changes from the page** (pause a topic, approve a phrase, mark a paper, read a paper next) are written to a
separate request inbox (`state/inbox/requests.sqlite3`), never to the main database. They are applied within seconds
under `paperwatch run`, otherwise by the next `collect`, `work` or `report`, or by `paperwatch requests apply`. A
change that would send text to the paper providers (a search phrase) shows that text first and waits for "Send".

The Reports view says "Early" for a report published with `report --early` and "Off schedule" for a one-off run
(`report --now` after the scheduled cutoff), with both cutoffs. Once today's report is published, the countdown, the
plan and the status answer name the next report that is not yet published. A paused provider operation (for example
OpenAlex's semantic search) shows as an alert that names the route in words, says that other requests of the provider
continue, and gives the end of the pause in the report's time zone. A visitor at `viewer_access = "none"` sees only
the name, the clock and Sign in; at `status`, the header has no links to views. The header of a signed-in operator
says "Signed in until" with the weekday and time a token session ends. After a change is queued, the form's fields are
empty again.

The page polls the server (the overview every 5 seconds, other views every 10 to 60 seconds, nothing while the tab is
hidden), shows every time in the report's time zone, and follows the system's light or dark theme. Wall mode
(`#/wall`) shows the overview in large type, without controls or private text; on any landscape screen from 1200 by
700 pixels it fits the screen and every panel shows its content whole, without the "Today" sentences. A page left
open across an upgrade notices it: a wall screen reloads by itself, any other page asks you to reload.

![Wall mode on a 1920 by 1080 screen, showing the offline demo's invented papers](docs/images/dashboard-wall.jpg)

## Security and privacy

Papers are untrusted input: a PDF can contain text written to manipulate a language model. paperwatch is designed so
that even a fully manipulated model cannot make it reach the network, run programs or write outside its folders.

- **The model has no tools.** It receives plain data in a fresh context per call and must answer in a fixed JSON
  schema. Unknown fields, invented ids and invented links are rejected.
- **Requests are built by code, not by the model.** The collector can only call a fixed set of operations (search an
  approved phrase, poll a category, fetch a catalogued work). A model can only choose among ids it was offered.
- **Only the collector talks to paper providers**, over HTTPS to an allow-list of hosts, with spacing between
  requests and daily budgets. Every request is logged with credentials redacted. The model commands (`work`,
  `report`, `reread`, `status`, `doctor`) reach only the configured models: the local model port, and with a hosted
  model the Anthropic API (or the one host you named with `send_api_key_and_prompts_to_base_url_host`).
- **PDFs are parsed in a sandbox** without network. Of arXiv's HTML versions only the text is taken: no script runs,
  and nothing they link to is loaded.
- **Untrusted text is inert.** It never becomes a file name, a path or a shell command; it is escaped in notes and
  reports (web addresses are defanged), and the dashboard inserts it only as text.
- **Your files.** `paperwatch init` makes the home, its settings and the database readable by you only.

What leaves your machine, and when:

| What | To whom | When | How to turn it off |
| --- | --- | --- | --- |
| Approved phrases, arXiv categories | arXiv, OpenAlex, Semantic Scholar | every `collect` | pause the topic, retire the phrase |
| Ids of papers found through public routes (to follow citations, related works, recommendations, references) | OpenAlex, Semantic Scholar | `collect` | the switches in `[discovery]`, `[references]` |
| Core references: ids of each topic's best candidates and of works they often cite | OpenAlex | `collect` | `[discovery] core_references_enabled = false` |
| Full-text downloads of promoted papers | arXiv, OpenAlex's content host | `collect` | `[collection] daily_source_text_budget = 0` |
| Your Zotero library's items (read) | Zotero | `collect`, with a Zotero key | leave `zotero_collections` empty |
| Ids of your seeds, example papers and rated papers | OpenAlex, Semantic Scholar | only with `[collector] allow_lookup_by_seed_identifier = true` | off by default |
| Prompts of hosted roles: paper text, and a topic's question for the roles that read it, with your API key | Anthropic | only with `[privacy] allow_hosted_models = true` and a role routed to a hosted model | off by default |
| Two pinned model files are downloaded (nothing about you is sent) | the model's host (Hugging Face) | `paperwatch embedder install` | |

Which candidates rank best follows from your private question, so the set of ids the core-references route and the
reference fetches send says something about the question. No title, question or phrase is sent by them. Every
request also shows the provider your network address and the time.

**Towards providers**, the collector spaces its requests (arXiv 3.5 s, OpenAlex 0.2 s, its semantic search and
full-text downloads 1.5 s, Semantic Scholar 1.5 s, Zotero 1 s). A request refused with HTTP 429, 502, 503 or 504 is
sent once more after a short wait (the provider's `Retry-After` if it is at most 30 seconds, else twice the spacing, at
least 2 seconds); no retry is made when the provider reports the day's allowance spent or asks for a longer wait. If
the retry is refused too, a 429 pauses only that operation, unless another operation of the provider is paused
already, which pauses the whole provider; a server error (5xx), a timeout, a connection error, HTTP 401 or 403 pauses
the provider at once, and an allowance reported spent pauses it until the next UTC day. Other pauses last five
minutes, double with each consecutive failure up to six hours, and are never shorter than a `Retry-After`; a success
ends them. `paperwatch status` and `doctor` show every pause. A request that was sent and failed makes its work,
phrase or batch wait a week before it is asked again (a reference lookup uses one of its three attempts); a pause in
force, a used-up budget or a rate limit (HTTP 429) never counts against the record asked.

The [hardened deployment](#setup-script-and-the-hardened-linux-deployment) adds operating-system enforcement:
separate service accounts and firewall rules. [SECURITY.md](SECURITY.md) has the threat model, every guarantee with
its limits, and how to report a vulnerability (privately, please).

## Commands

Run `paperwatch <command> --help` for every option. Every command takes `--home DIR` (default: `$PAPERWATCH_HOME`,
else the current directory) and `-v` for progress details.

| Command | What it does |
| --- | --- |
| `init` | Create the home: `config.toml`, `topics.toml`, directories and the database. Never overwrites a file. After an update, bring the database to the new version; a copy from before goes to `state/backups/`. |
| `doctor [--live]` | Check the settings, database, screening model, extractor, dashboard and every model (PASS / WARN / FAIL with a hint). `--live` also sends a billed test request to hosted models. |
| `demo` | Run the whole pipeline on invented papers, offline, then serve the dashboard (`--keep`, `--no-dashboard`, `--home DIR`). |
| `run [--once] [--dashboard]` | Keep the daily schedule running (collect, work, report, the dashboard), or `--once`: one collect, the readings that are due, today's report. |
| `collect [--skip-searches] [--await-ratings] [--fixture FILE]` | Sync seeds, collect new and older papers, follow references, rank, triage and queue the day's readings. `--skip-searches`: ask no provider for new papers; promote from the ratings that exist and fetch the full text of the papers chosen. `--await-ratings`: with abstract triage, keep the slots of a topic whose new papers wait for a rating open for a later `collect --skip-searches` (`run` passes it). |
| `work [--once] [--concurrency N] [--now]` | Run queued jobs until stopped. `--now`: send every model call directly instead of waiting for a batch. |
| `report [--date D] [--early \| --now]` | Publish the daily report for a date (default: the latest date whose cutoff has passed). `--now`: today's report, cut off at the current time (before or after the scheduled cutoff). `--early`: today's report before its scheduled cutoff. |
| `status [--all] [SECTION ...]` | A short summary: what runs, today's funnel, the queue, what needs attention. `--all` prints everything; a section (topics, papers, jobs, queue, screening, reading, models, collection, providers, report) prints one part. |
| `topic ...` | List, add, edit, pause, resume, replace, archive, prioritize topics; add, approve, reject, retire phrases; example papers; apply or export a topics file. |
| `feedback PAPER VERDICT` / `feedback list` | Mark a paper `relevant`, `not-relevant` or `seed`; list verdicts. |
| `explain PAPER` | Why a paper ranks where it does: its signals, abstract rating and promotion. |
| `reread PAPER` | Queue a fresh reading of one paper. |
| `retry-failed` | Put failed jobs back in the queue with fresh attempts, keeping their saved reading stages. |
| `embedder install` / `embedder status` | Download and verify the pinned screening model; show which files are present and verified. |
| `dashboard [token \| sign-out-everywhere \| token-off]` | Serve the dashboard; print a new operator token; end every session; turn token sign-in off. `--json` prints one snapshot. (`monitor` is an old name for it.) |
| `requests list` / `requests apply` | List or apply the changes made from the dashboard. |
| `capacity` | Measured model time per role and per reading, and how many readings fit in a day. |
| `evaluate ranking [--labels FILE.csv]` | Measure the ranker against graded papers (offline, no model; [docs/RANKING.md](docs/RANKING.md)). `--labels`: against your own grades, the filled-in sheet of `label-sample`. |
| `evaluate reading OUTPUT.md [--papers N]` | Read papers again in one call and section by section (10 by default) and write both readings side by side for you to judge, without saying which is which before the end. Calls the model and takes hours; Ctrl+C stops it, the same command continues. |
| `label-sample OUT.csv` | Write a shuffled sample of candidates without scores, for grading by hand (yes or no in `would_read`). |
| `screening-calibration` | How a floor on the raw screening score would have changed which papers were read, and the floor it recommends. |
| `backup DIR` / `backup --check-restore DIR` | Write a consistent snapshot (no credentials, no raw PDFs, no links followed) / check that a copy restores. |
| `access-check --component collector\|worker` | Verify the hardened deployment from a service account (Linux). |

Failures print `paperwatch: FAILED [<component>] ...` with a hint and exit with a code per component: 1 other, 2 settings,
3 model unavailable, 4 database, 5 model answer, 6 inference slot timeout, 7 paper provider, 8 output files,
9 unexpected worker error, 10 provider access or budget, 11 extractor, 12 screening model, 13 report not due or in
progress, 14 spend limit, 16 another `run` supervises this home, 17 the demo refused a directory. `run --once` and
`evaluate reading` exit with 130 when stopped.

## Configuration

`<home>/config.toml` holds the configuration. Every key has a comment and its default; a fresh home gets the full
template from `paperwatch init`. [settings/paperwatch.example.toml](settings/paperwatch.example.toml) shows the same
template inside the setup script's settings file. The loader refuses unknown tables and keys (naming the closest
valid one), values that cannot work, and keys of an earlier layout ([docs/UPGRADING.md](docs/UPGRADING.md)), and
reports every problem in one run.

| Table | What it sets |
| --- | --- |
| `[paths]` | where the database (`state_dir`) and the notes and reports (`output_dir`) go |
| `[model]` | the default model: backend, address, alias, context window, timeouts, and how often a rejected answer is sent back (`repair_attempts`) |
| `[models.<name>]` | more models, local or hosted, with hosted-only keys (`model`, `effort`, `api_key_file`, `batch`, `refusal_fallback`, prices) |
| `[privacy]` | `allow_hosted_models` (off) |
| `[spend]` | hosted spending per day and month (0 = none) |
| `[roles.<name>]` | per role: output limit, timeout, reasoning effort, `model`, `batch` |
| `[worker]` | attempts, retry delay, leases, `concurrency` |
| `[report]` | `timezone` (also the day that every daily limit counts), `publish_time` (the cutoff), papers per report, the minimum reading priority |
| `[schedule]` | `collect_times` |
| `[collector]` | credentials file, user agent, `allow_lookup_by_seed_identifier`, OpenAlex cost limit |
| `[collection]` | per-run safety limit, retention, work types and languages, the historical search, full-text downloads |
| `[discovery]` | citing works, semantic search, recommendations, related works, core references, phrase suggestions: each with its switch |
| `[screening]` | the embedding model, signal weights, fusion, normalization, daily promotions, near-duplicates, new releases |
| `[screening.triage]` | abstract triage: the minimum rating, the short list |
| `[reading]` | section sizes, passages, comparison anchors, re-assessments |
| `[references]` | following references of reviewed papers |
| `[comparisons]` | comparisons of two reviews per day |
| `[extractor]` | container runtime, image id, limits |
| `[access]` | service account names (hardened deployment) |
| `[display]` | a banner line on every report, note and the dashboard |
| `[dashboard]` | `viewer_access`, Tailscale logins, session length, allowed host names |
| `[batch]` | the batch route of hosted models |

The setup script's settings file adds a `[setup]` table (home, `mode`, schedule, dashboard service and port) and the
`[[topics]]` blocks. API keys never go into these files: provider keys live in the collector credentials file,
a hosted model's key in its own file.

## Troubleshooting

Start with `paperwatch doctor`. Each line is one check, grouped by part: `config`, `topics`, `paths`, `database`,
`screening`, `extractor`, `providers`, `dashboard`, `model:<name>` and `privacy`. Every failed check has a `hint:`
line below it. The usual ones:

| Doctor says | What to do |
| --- | --- |
| `screening embedding model: ... model.onnx is missing` | `paperwatch embedder install` |
| `model:default health: cannot connect to the llama.cpp server` | start `llama-server`, or fix `[model] base_url` |
| `context budget: ... tokens per slot` too small | start the server with `--ctx-size 81920 --parallel 1`, or lower `[model] context_window_tokens` |
| `tools and MCP` | restart `llama-server` without `--tools`, `--agent` or MCP options |
| `extractor sandbox: no container runtime` (WARN) | PDFs are not read, only arXiv's HTML versions; see [Full text](#full-text) |
| `topics active topics: no active topic` (WARN) | `paperwatch topic add` or `paperwatch topic apply FILE` |
| `home privacy` (WARN) | run the `chmod go-rwx ...` it prints |
| `providers pauses` (WARN) | nothing to do: the operation resumes by itself; `paperwatch status providers` says when |
| `dashboard tailscale identity` (WARN) | the login header is ignored here; sign in with the token |
| `database schema version is 1, this code expects 2` | after an update, stop paperwatch and run `paperwatch init`: see [docs/UPGRADING.md](docs/UPGRADING.md) |
| `... and does not upgrade it` | a database of an earlier layout: see [docs/UPGRADING.md](docs/UPGRADING.md) |

Then `paperwatch status` lists what needs attention (a missed collection or report, failed jobs, paused providers and
models, a part that is not installed) with the command that tells more; the dashboard's alerts are the same list.
`paperwatch status jobs` shows why jobs failed and `paperwatch retry-failed` queues them again. Logs of `paperwatch run` are in `<home>/state/logs/`.

## Setup script and the hardened Linux deployment

`./setup.sh` installs everything from one settings file, `settings/paperwatch.toml`. It needs uv.

```bash
./setup.sh                         # first run: creates settings/paperwatch.toml from the example and stops
$EDITOR settings/paperwatch.toml   # [setup] home and mode, the configuration, your [[topics]]
./setup.sh                         # installs everything the file describes, then runs doctor
```

`./setup.sh --check` validates the file and changes nothing (it needs only a Python 3.12 or newer and never runs uv to
install anything). `./setup.sh --settings-only` re-applies the settings, topics and keys (the quick path after
editing topics) and keeps the PDF extractor that the last full run installed. Setup applies `[[topics]]` to the
database: new ids are added, changed topics get a new revision, and a topic removed from the file is kept until you
archive it.

`[setup] mode = "local"` (the default) runs everything as you from the repository, without sudo, on Linux or macOS.
Setup creates the home readable by your account only, installs the screening model, builds the extractor image when
Podman or Docker is installed, and with `daily_schedule = true` installs systemd user units on Linux; otherwise keep
`paperwatch run --dashboard` running.

### The hardened deployment (optional, Linux only)

`mode = "hardened"` installs paperwatch read-only under `/opt/paperwatch`, with the home in `/srv/paperwatch`,
separate collector and worker accounts sharing a `paperwatch-state` group, nftables egress rules (the worker reaches
the configured local model servers only; the collector DNS and public HTTPS only) and sandboxed systemd services.
Setup asks for sudo where a step needs it:

| Step | Script |
| --- | --- |
| install the application read-only in `/opt/paperwatch` | `deploy/install_application.sh` |
| create the service accounts, the shared group and permissions | `deploy/setup_service_accounts.sh` |
| build the PDF extractor image if it is missing | `deploy/build_extractor_image.sh` |
| install `config.toml`, `topics.toml`, keys and seed files with the right owners | (setup itself) |
| create the database as the worker account, then apply the topics | `paperwatch init`, `paperwatch topic apply` |
| install the pinned screening model | `deploy/install_embedding_model.sh` |
| load the egress rules and the dashboard port rule | `deploy/apply_egress_rules.sh` |
| verify the access limits from both accounts, then `doctor` | `deploy/check_access_as_service_accounts.sh` |
| daily schedule and dashboard service on or off | `[setup] daily_schedule`, `monitor_service` |

Hardened mode supports the default account names, the default `state/`, `output/`, `credentials/collector.toml` and
`local_sources/` inside the home, and local model servers on this machine. Setup refuses other values and a model
server on another machine; use local mode for those. `deploy/install_application.sh` installs the dependencies with
the exact versions and hashes from `uv.lock`; the paperwatch wheel itself is built with hatchling, which pip
downloads for the build without a hash check. It needs a system Python 3.12 or newer with its venv module (Debian 13
or Ubuntu 24.04: `python3`, `python3-venv`).

With `daily_schedule = true`, `paperwatch-collect.timer` collects at `[schedule] collect_times`,
`paperwatch-worker.service` reads from boot on, and `paperwatch-report.timer` publishes at `[report] publish_time`.
A collect never starts the worker; the report stops the worker while the writer runs and starts it again afterwards.
The systemd collect unit runs a plain `collect`, so there newly found papers are rated and read one pass later.
Logs: `journalctl -u 'paperwatch-*' -f` (keys and paper text redacted). The egress rules are loaded by their own
`paperwatch-egress.service`; do not persist them through the stock `nftables.service`, whose configuration begins
with `flush ruleset` and would also remove other firewall rules.

If setup adds you to the shared group, the run still goes to the end; log out of every session and in again before
you use `paperwatch status` or the dashboard, then run `./setup.sh --settings-only` if the dashboard service is on.

**A hosted model in hardened mode** is an explicit opt-in. Set `[privacy] allow_hosted_models = true`, route a role
to the model, keep its `base_url` at the provider's API, set `api_key_file = "model-credentials/<file>"`, put the key
alone on one line in `settings/model-credentials/<file>` (yours, mode 0600), and make sure `uv.lock` pins the
`anthropic` extra (`uv lock`, which needs the network). Then `./setup.sh` says what will leave the machine, installs
the SDK and the key (readable by the worker account only), and lets the worker account reach the API's published
addresses over HTTPS (port 443) and the local DNS resolver. The DNS rule lets the worker resolve any name; to close
that channel, pin the API's address in `/etc/hosts` and delete the two DNS lines, as
`deploy/nftables/paperwatch-egress.nft` explains. [SECURITY.md](SECURITY.md) lists exactly what is opened.

### Verify after installing

The developers have not run this version's hardened deployment on a server of their own; an earlier version (0.1) ran
one-day trials on one server in this mode. The [Deployment workflow](.github/workflows/deployment.yml) is set up to
install it on a fresh Ubuntu machine of GitHub's and to check it without a model; see its latest run.
[docs/HARDENED_CHECKLIST.md](docs/HARDENED_CHECKLIST.md) lists what to check on your server
after installing, step by step: setup's refusals, file owners, firewall rules, the access check from both accounts,
the units, and the hosted-model opt-in.

## Containers

`Dockerfile` and `compose.yaml` run the simple mode in a container: `paperwatch run --dashboard` as a non-root user,
with the home on a volume. The developers have not run them on a machine of their own; the
[Deployment workflow](.github/workflows/deployment.yml) is set up to build the image and start it on GitHub's
machines (see its latest run). Read both files before you use them; their header comments say how. Inside the
container there is no PDF extractor, so papers without an HTML version on arXiv are read from their abstracts.

## Status

paperwatch is early software (version 0.1.0). It has not run unattended for weeks anywhere. What the developers
exercised, by December 2026:

- The offline test suite (about 2,700 tests) and the demo, on macOS. The CI workflow is set up to run the tests on
  Linux and macOS on every push.
- The Docker setup and the hardened Linux deployment are tested only by the
  [Deployment workflow](.github/workflows/deployment.yml), which is set up to run them on GitHub's Ubuntu machines
  (on changes to their files and weekly), without a model, a model download, or an API key. Its latest run says what
  works.
- Live collection from arXiv, OpenAlex and Semantic Scholar on three public topics.
- The reader of arXiv's HTML versions, on nine real papers from 2002 to 2024 (machine learning, robotics, physics,
  mathematics), whose text was looked at by hand.
- Live trials end to end, with a small real model answering every role through a test harness (each role's exact
  request written to a file, the answer read back and checked by the host as a backend's answer would be). The last
  one, on one public topic, ran without a provider key and without the PDF extractor: one full day (`run --once`, 20
  minutes: 2,480 papers found, 128 abstracts rated, 30 papers read from their abstracts, 5 comparisons, a report of 3
  papers with a cited overview, no failure) and part of a second day (collection, ratings and 12 readings, then
  stopped). The trials exposed defects that were fixed: three in the first run, one in how a refused provider
  request was handled, and in the last trial three weaknesses: the day's comparisons went to papers the report did
  not show, the report did not mention the other readings, and on the second day the reading slots went to the
  previous day's leftovers before the new papers were rated.
- The changes made after the last trial (the comparison rule, the report's "Also read" list, `collect
  --await-ratings` and its follow-up pass, the short list that moves on, full texts from arXiv's HTML versions, the
  waits after failed requests, the rate-limit rule, `evaluate ranking --labels`, `evaluate reading`) have run in offline
  tests only, not live.
- The dashboard, looked at in one Chromium-based browser on a Mac, at phone, laptop and wall-screen sizes, on demo
  data.

What was not run by anyone:

- this version's hardened Linux deployment on a server that stays up: reboots, a local model, the scheduled
  collection, and a hosted model;
- a reading of a full text by a real model on this version: every reading of the last trial was from abstracts (a CI
  job is set up to build the extractor image and extract one PDF on Linux, but no reading has used it);
- Docker on macOS or Windows, and the container with a model or over days;
- a local llama.cpp server on this version;
- the hosted API: no key was available, so the hosted backend and its batch route were tested only against a fake
  server;
- `tailscale serve`, and the Linux socket-owner check against a real `tailscaled`;
- Windows (unsupported);
- operation over weeks.

The ranking measurements in [docs/RANKING.md](docs/RANKING.md) were graded by a second language model, not by
people, on three topics. To measure the ranking of your own database by your own judgement, grade a sample:
`paperwatch label-sample labels.csv`, fill in `would_read`, then `paperwatch evaluate ranking --labels labels.csv`.

## Project layout

```text
src/paperwatch/
  core/           vocabulary without dependencies: ids, records, dates, errors, clock
  security/       egress guard, log and terminal redaction, Markdown safety, dashboard credentials
  config/         typed, validated settings: one module per section, the loader, templates/
  storage/        the SQLite database: schema, one store per area, the source cache
  models/         model backends (llama.cpp, Anthropic, fake), embedders, inference slots, spend limits
  providers/      provider rules, the gateway, response parsers, provider pauses
  topics/         topic life cycle, seeds, the research profile
  roles/          one module per model role: prompt, output schema, host-side checks
  rendering/      Markdown notes for papers and comparisons
  pipeline/       discovery, screening, fulltext, reading, comparisons, reporting, evaluation
  app/            wiring: application context, collect and report runs, worker, scheduler, demo, backup
  interfaces/     cli (one module per command) and dashboard (server, JSON API, static page)
  deployment/     the setup script's settings file, systemd units
  demo/           the invented corpus of the demo and the ranking benchmark
setup.sh          install or update from settings/paperwatch.toml
deploy/           the steps setup.sh runs: installation, accounts, firewall, extractor image
settings/         your private settings file and keys (gitignored), and examples
tests/            offline test suite, one file per feature
docs/             architecture, ranking, performance, dashboard API, upgrading, the hardened-deployment checklist
```

## Development

```bash
uv sync                      # the package plus the development tools
uv run pre-commit install    # checks each commit: ruff, Biome, ShellCheck, mypy, secrets, the commit message
uv run pytest                # offline: a fake model, fake paper providers, a lightweight test embedder
```

[CONTRIBUTING.md](CONTRIBUTING.md) has the checks, the architecture and security rules, how to add a provider
operation, a model backend, a role, a pipeline stage, a store or a schema change, and how releases are made.

## Licence

[MIT](LICENSE)
