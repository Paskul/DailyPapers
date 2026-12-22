# Upgrading from an earlier layout

This page is for an installation made from an earlier development version of paperwatch, before the current
database layout. A fresh installation needs none of it.

Two things changed in a way that needs your hands: five settings are gone, and the database has a new layout.
Nothing is migrated automatically; the steps below take a few minutes and lose no readable result. You can tell an
earlier layout by two signs: the loader names one of the keys below, or `paperwatch doctor` says the database schema
is not the expected one.

First, install the package again after you update the code: `uv sync`, or `pip install -e .` in your virtual
environment (`./setup.sh` runs `uv sync` as one of its steps). The `paperwatch` command of an earlier installation
points at a module that no longer exists and stops with `ModuleNotFoundError: No module named 'paperwatch.cli'`.

## 1. The settings file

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

Five more keys have no effect any more, because they steered a way of choosing papers that is gone: by the ranking
alone, without the model's rating of each abstract. It chose worse papers ([RANKING.md](RANKING.md)).

- `screening.near_cutoff_promotions`
- `screening.diversity`
- `screening.new_release_minimum_score`
- `screening.new_release_rank_window`
- `screening.triage.enabled`

A file with these lines still loads. `paperwatch init` and `paperwatch doctor` (`./setup.sh` runs both) name the ones
it has, and you can delete them. Only `[screening.triage] enabled = false` is refused, because it asks for what is gone: delete
that line. While no model answers, papers are still chosen by the ranking alone, after `max_wait_hours`.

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

## 2. The database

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

## 3. A server with one-day pilot units of version 0.1

Version 0.1 could install the units of a one-day trial on a hardened server (`paperwatch-pilot-*`, in
`/etc/systemd/system`). This version no longer has them, and `./setup.sh` in hardened mode refuses to run while they
are installed (`./setup.sh --check` only warns). Finish the trial first with
`sudo systemctl start paperwatch-pilot-finish.service`, the trial's own finish step, which stops it and removes its
units, then run `./setup.sh` again.
