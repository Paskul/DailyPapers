# Upgrading

An update of paperwatch may need a newer version of the database. `paperwatch init` brings the database to it: see
"An ordinary update". An installation from before the current database layout needs more steps: see "From an earlier
layout". A fresh installation needs neither.

## An ordinary update

1. Stop paperwatch: Ctrl+C in `paperwatch run`, `docker compose down`, or stop the units
   `paperwatch-collect.timer`, `paperwatch-report.timer` and `paperwatch-worker.service`.
2. While the old version is still installed, write a backup: `paperwatch backup DIR`, with a directory outside the
   home. The new version cannot back up the database before step 4.
3. Update the code, then the package: `uv sync`, or `pip install -e .` in your virtual environment.
4. Run `paperwatch init`. It keeps your settings and topics, writes a copy of the database to `state/backups/`, says
   where that copy is, and migrates the database. A database that is up to date stays as it is.
5. Start paperwatch again.

With the one-file setup, do steps 1 and 2, update the code and run `./setup.sh`: it does the rest of steps 3 and 4 and
starts the systemd units it manages. In Docker, update the code and run `docker compose build`,
`docker compose run --rm paperwatch init` and `docker compose up -d`.

Until step 4, every command except the dashboard stops with "database schema version is 1, this code expects 2".
`paperwatch init` migrates nothing while a paperwatch process still runs in this home, and names that process.

- The copy and the migration need about twice the size of the database as free disk space. `init` checks this first and
  migrates nothing without a copy. It keeps the newest three copies; delete them when you no longer need them.
- A migration that fails changes nothing. The message says why, and where the copy is.
- `init` refuses a database that differs from the version it names, and lists what differs. A development state of
  paperwatch can leave such a database; there is no migration for it.
- An older version of paperwatch refuses a migrated database. To go back, stop paperwatch, delete
  `state/paperwatch.sqlite3-wal` and `state/paperwatch.sqlite3-shm` if they exist, replace `state/paperwatch.sqlite3`
  by the copy, and install the old version again. What was collected and read since then is lost.

### What the update of December 2026 changes

Your settings file keeps working. Five keys of `[screening]` have no effect any more, because they steered a way of
choosing papers that is gone: by the ranking alone, without the model's rating of each abstract, which chose worse
papers ([RANKING.md](RANKING.md)).

- `screening.near_cutoff_promotions`
- `screening.diversity`
- `screening.new_release_minimum_score`
- `screening.new_release_rank_window`
- `screening.triage.enabled`

`paperwatch init` and `paperwatch doctor` name the ones your file has; you can delete these lines. Only
`[screening.triage] enabled = false` is refused, because it asks for what is gone: delete that line. While no model
answers, papers are still chosen by the ranking alone, after `max_wait_hours`.

Some things work differently from the first run on:

- Papers are read in full, and that takes longer. The run that chooses most of a day's papers used to download nothing,
  so they were read from their abstracts, also with a working PDF extractor. Now it fetches their full text, first
  arXiv's HTML version (which needs no container), then the PDF. On the workstation of [PERFORMANCE.md](PERFORMANCE.md)
  a full text took a median of 28 minutes and an abstract 3. New releases are read first, then the best-ranked older
  papers; what is not read by the time of the report comes into the next one. With a hosted model the readings cost
  more, within the limits of `[spend]`. To read fewer papers, lower `[screening] daily_promotion_limit` (30); to read
  abstracts only, set `[collection] daily_source_text_budget = 0`.
- Papers that were read before the update stay as they are. To read one again in full: stop paperwatch, run
  `paperwatch reread PAPER` and then `paperwatch collect --skip-searches`, which fetches its text, and start paperwatch
  again.
- `collection.historical_candidates_per_topic = 300`, the old default that every earlier settings file holds, is read
  as the new default of 8,000. Historical searches that had ended at 300 go on, spread over many runs. Write another
  number to limit them.
- Once a week, publication dates up to 90 days back are searched again for works that OpenAlex listed late
  (`collection.openalex_late_window_days`; 0 turns it off).
- The daily limits (readings, downloads, comparisons and others) start over at midnight in the report's time zone, no
  longer at midnight UTC. The request budgets of the paper providers still follow UTC, as the providers do.
- The time limit of the hardened deployment's report unit is 80 minutes, not 50, once `./setup.sh` has run again.

## From an earlier layout

This part is for an installation made from an earlier development version of paperwatch, before the current database
layout.

Two things changed in a way that needs your hands: five settings are gone, and the database has a new layout.
Nothing is migrated automatically; the steps below take a few minutes and lose no readable result. You can tell an
earlier layout by two signs: the loader names one of the keys below, or `paperwatch doctor` says the database schema
is not the expected one.

First, install the package again after you update the code: `uv sync`, or `pip install -e .` in your virtual
environment (`./setup.sh` runs `uv sync` as one of its steps). The `paperwatch` command of an earlier installation
points at a module that no longer exists and stops with `ModuleNotFoundError: No module named 'paperwatch.cli'`.

### 1. The settings file

Your settings file keeps working once these five keys are removed. Every other earlier key is still accepted. The
loader refuses a file that still has one of them, and names every such key in one message:

| Remove this key | What replaced it |
| --- | --- |
| `collection.daily_new_candidate_budget` | `collection.candidate_safety_limit_per_run`: every record a provider returns now becomes a candidate, and this one per-run limit only bounds a runaway provider. |
| `collection.current_release_reserved_candidates` | the same setting; there is no daily budget left to reserve a share of. |
| `collection.category_feed_candidate_limit` | the same setting; category feeds are no longer limited separately. |
| `collection.historical_reserved_candidates` | nothing: it is not needed any more. The historical search is bounded by `collection.historical_candidates_per_topic` and `collection.historical_pages_per_topic_per_run`. |
| `model.required_context_tokens` | renamed `model.context_window_tokens` (the per-slot context of your local server, which `paperwatch doctor` checks). |

Delete the first four lines. For the last one, rename the key and keep its value.

This applies to `settings/paperwatch.toml` (the one file `./setup.sh` reads) and to a `config.toml` in a home
directory alike.

Two defaults changed, and neither touches a file that sets the key explicitly (the earlier template did):

- `[report] timezone` is no longer set by the template. When the key is absent, the time zone of the machine is used
  (found from `TZ`, `/etc/localtime` or `/etc/timezone`). If paperwatch cannot find it, it stops and asks for the key.
  Set it explicitly if your reports should follow another zone. A new `paperwatch init` writes the detected zone
  into the key.
- `[screening] embedding_threads` defaults to `0`, which means as many threads as the machine has cores (earlier: 16).

The loader is also stricter than before. It refuses a misspelt `[roles.<name>]` table (the role names are listed in the
message), unknown tables and keys, zero or negative values where they cannot work (for example
`worker.idle_poll_seconds = 0`), `nan` and `inf`, and an empty `schedule.collect_times`. It reports every problem
it finds in one run.

Two names changed and the old ones still work for now, each with a note naming the new one:

- the command `paperwatch monitor` is now `paperwatch dashboard`;
- `[setup] monitor_port` in `settings/paperwatch.toml` is now `dashboard_port`.

`[setup] mode` now defaults to `"local"`. If you used the hardened deployment without writing the mode, add
`mode = "hardened"` to `[setup]`.

### 2. The database

The database layout changed, and there is no migration. A database of the earlier layout is refused with a message, and
paperwatch never modifies it.

1. Move the old `state/` directory out of the paperwatch home (do not delete it yet).
2. Run `paperwatch init`. It creates a new database and imports `topics.toml` into it. With the one-file setup,
   `./setup.sh` runs `paperwatch init` as one of its steps.
3. Run `paperwatch embedder status`: the screening model lives under `models/` in the home, which is not part of
   `state/`, so an installed model is still there. If it says files are missing, run `paperwatch embedder install`.
4. Run `paperwatch doctor` and fix what it reports.

What carries over, and what does not:

- Your settings, `topics.toml`, the credentials file and the screening model are files outside `state/` and stay.
- The reviews and notes of the old version stay readable as ordinary files under `output/` (`output/papers/`,
  `output/daily/`). Nothing deletes them. They are not imported into the new database.
- Everything the old `state/` held is not read by the new version: the catalog and its reviews, topic suggestions,
  feedback, labels, ratings, the history of runs, and the cache of downloaded sources and embeddings. Keep the moved
  directory as long as you want that record.

### 3. A server with one-day pilot units of version 0.1

Version 0.1 could install the units of a one-day trial on a hardened server (`paperwatch-pilot-*`, in
`/etc/systemd/system`). This version no longer has them, and `./setup.sh` in hardened mode refuses to run while they
are installed (`./setup.sh --check` only warns). Finish the trial first with
`sudo systemctl start paperwatch-pilot-finish.service`, the trial's own finish step, which stops it and removes its
units, then run `./setup.sh` again.
