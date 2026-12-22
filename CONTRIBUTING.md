# Contributing to paperwatch

Bug reports, ideas and pull requests are welcome. paperwatch is maintained by one person in their spare time, so
answers may take a few days. This page covers how to set up, the checks, commit messages, the coding and security
rules, how to add the common kinds of code, and releases. For a security problem, please don't open an issue: see
[SECURITY.md](SECURITY.md).

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) first: it explains the layers and the rules the tests enforce.

## Set up

You need Linux or macOS, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/). The test suite needs no model
server, no network and no API keys, and passes on both systems.

```bash
git clone https://github.com/Paskul/DailyPapers.git && cd DailyPapers
uv sync                                               # the package plus the development tools
uv run pre-commit install                             # once per clone: checks each commit and its message
git config blame.ignoreRevsFile .git-blame-ignore-revs   # optional: `git blame` skips the reformatting commit
```

## Checks

| What | Command |
| --- | --- |
| Everything pre-commit checks: ruff (lint + format), Biome (the dashboard's JavaScript and CSS), ShellCheck, mypy, actionlint and zizmor (workflows), gitleaks (secrets), file hygiene | `uv run pre-commit run --all-files` |
| The offline test suite | `uv run pytest` |
| ... with line and branch coverage (must stay at or above the floor in `pyproject.toml`) | `uv run pytest --cov` |
| Types only | `uv run mypy` |

The hook runs these checks on the files of each commit. CI runs all of them on every push and pull request, plus the
tests on Python 3.12 to 3.14 on Linux and on macOS, the PDF sandbox with real Podman, and CodeQL.
A separate workflow, [deployment.yml](.github/workflows/deployment.yml), runs the Docker setup and `./setup.sh` in
hardened mode on a fresh machine: on changes to their files, weekly, and by hand. It needs Linux, so it has no
command to run on your own machine; `tests/test_hardened_deployment.py` covers the script logic with stand-ins.
On GitHub, each failed test is also an annotation on the run's page (`tests/conftest.py`): it names the test and its
message without the log, which GitHub shows only to signed-in accounts.

Optional tests against real components are opted in by environment variables: `PAPERWATCH_LIVE_MODEL=1` runs the
tests marked `live_model` against a llama.cpp server on `127.0.0.1:8080`.

## Commit messages

Commits follow [Conventional Commits](https://www.conventionalcommits.org): `type(scope): summary`. The
commit-msg hook checks the format; the release notes are generated from it.

| Type | For |
| --- | --- |
| `feat` | a new capability (a command, an option, a provider operation) |
| `fix` | a bug fix |
| `perf` | faster or lighter, same behavior |
| `refactor` | a code change that changes no behavior |
| `docs`, `test` | documentation only, tests only |
| `build`, `ci` | packaging and dependencies, GitHub Actions |
| `style`, `chore` | formatting only; maintenance that needs no changelog entry |

- The scope is optional; use the package or area: `collection`, `discovery`, `seeds`, `screening`, `triage`,
  `reading`, `references`, `comparisons`, `reporting`, `rendering`, `dashboard`, `roles`, `models`, `providers`,
  `topics`, `scheduler`, `config`, `cli`, `deploy`, `setup`, `deps`.
- The summary is imperative, at most 72 characters, without a final period: `fix(reading): accept a number
  written as a word`.
- The body says what changed and **why**, wrapped at about 72 columns. Measurements and the reason for a design
  choice belong here.
- A change that breaks an installation (a settings key renamed, a schema change that needs a step by hand) gets a
  `!` after the type and a `BREAKING CHANGE:` footer that says what the user must do. Add it to the [Unreleased]
  section of CHANGELOG.md and, if it needs steps, to docs/UPGRADING.md.

## Coding standards

### Style

- **Formatting is automatic.** ruff format (Black style, 120 columns) for Python, Biome for the dashboard page.
  Don't format by hand, and don't mix reformatting with other changes.
- **Names say what a thing is**, in full: `remaining_candidate_budget`, not `rem`; `paper_notes_dir`, not `d`.
- **Docstrings state the contract**: what a function promises, what it assumes ("call inside a write
  transaction"), and what it never does ("never makes a network request"). Comments explain *why*, not *what*, and
  describe the code as it is, not how it came to be.
- **Small modules with one purpose**, in the package of their layer (docs/ARCHITECTURE.md). Each CLI command lives
  in its own module in `interfaces/cli/commands/`.
- **Types everywhere.** Every function is annotated, and `src/` passes `mypy --strict`. Avoid `Any` unless the value
  really is unknown (parsed JSON before validation). Use frozen dataclasses for records, `StrEnum` for fixed sets of
  values, and `Protocol` for "anything with these fields".
- **Standard library first.** A new runtime dependency is a supply-chain decision: it joins the hash-pinned
  install of every hardened deployment. Explain why in the pull request, and run `uv lock`. Development tools go in
  the `dev` dependency group.

### Data, time, and settings

- **SQLite:** only `storage` runs SQL. Every write happens inside `database.write_transaction` (short, and never
  around a network or model call). Values are always bound parameters. Dynamic SQL may interpolate only constants,
  column names from code, or `?` lists, and says so: `# noqa: S608  # only ? placeholders are interpolated`.
- **Time:** every stored or compared time is timezone-aware UTC from `paperwatch.core.clock` (`utc_now`,
  `format_utc_timestamp`). Tests control the clock through it. Report days, collection times, spend periods and the
  day of every daily limit use `[report] timezone` (`day_start_timestamp_at`); only the paper providers' request
  budgets count UTC days, because the providers do.
- **Settings:** a new option is a field with its default in its section's module under
  `src/paperwatch/config/sections/`, and gets the same default and an explanation in
  `src/paperwatch/config/templates/config.toml` (`tests/test_docs_settings.py` fails until it does). A function
  takes the section it reads, never the whole `AppConfig` (docs/ARCHITECTURE.md). Then regenerate the example (a
  test fails until you do):
  `uv run python -m paperwatch.deployment.settings_file write-example settings/paperwatch.example.toml`.
  A removed key goes into `config/removed_settings.py` with what replaced it, so an old file gets a clear message.
- **Errors** are `PaperwatchError` subclasses (`core/errors.py`). Each names the failing component, which sets the
  exit code, and carries an `operator_hint` saying what to do about it.

### Security rules

These are the guarantees in [SECURITY.md](SECURITY.md), and the tests check them. A change that weakens one is a
security issue, so say so in the pull request if a change touches any of them.

1. **The model has no tools and chooses only among what it was offered.** Each role's output schema forbids
   unknown fields (`additionalProperties: false`). Every id in an answer is checked against the ids in its input,
   and checked again before it is stored (`only_offered_choices`). A change to a prompt or an output schema bumps
   the role's `prompt_version`.
2. **Requests are built by code.** Every request to a paper provider goes through `ProviderGateway`, using an
   operation defined in `providers/provider_rules.toml`: an allow-listed host, fixed parameters, a budget, spacing,
   and a row in the outbound ledger with credentials redacted. Only `providers` and `models` import a network
   library.
3. **Each command runs under one egress policy** (`select_egress_policy_for_command` in `interfaces/cli/main.py`).
   A new command joins the right set: no network unless it needs one. Only `collect` may reach paper providers;
   `access-check` runs unguarded so that it can prove the firewall blocks everyone else.
4. **Untrusted text stays inert.** Paper text, titles, provider data and model output never appear in a file name
   or a path (use internal ids, and `core.file_output.require_path_inside` before writing). They are escaped in
   Markdown (`security/markdown_safety.py`), shown with escapes in the terminal (`security/terminal_text.py`),
   inserted only as text in the dashboard page (`textContent`, never `innerHTML`; `tests/test_dashboard_page.py`
   enforces this), and never reach a shell. Open state and output files with `core/regular_files.py`, which refuses
   a link.
5. **PDFs and XML are parsed only inside the extractor sandbox** (`pipeline/fulltext/sandboxed_extractor.py`): no
   network, a read-only root, no capabilities, and limits on memory, processes, and time. arXiv's HTML pages are
   parsed in the collector's process, only with the standard library's `html.parser` and within the limits of
   `pipeline/fulltext/html_page.py`; nothing a page links to is ever loaded.
6. **A hosted model is an explicit opt-in.** Nothing reaches a hosted service unless `[privacy]
   allow_hosted_models = true` and a role is routed to it; every hosted call reserves its worst case against
   `[spend]` before it is sent (`models/spend_limits.py`).
7. **The dashboard never writes the main database.** It opens it read-only. An operator's change is a row in the
   request inbox (`storage/request_inbox.py`), checked by `interfaces/dashboard/write_requests.py` and applied by the
   pipeline (`app/operator_requests.py`) with the same checks as the command line. What a viewer may read is decided
   in `interfaces/dashboard/viewer_access.py`; private text is removed last by `private_text.py`.

### Tests

- **Offline and deterministic.** Use `FakeModelClient` (`models/fake_client.py`), the fake llama.cpp server, the
  fake Anthropic API, the fake paper providers (an HTTP transport), and `build_in_process_app` (`tests/conftest.py`).
  Nothing may reach the internet or a real model unless the test is opted in by an environment variable.
- **Topics in tests** are created only through `conftest.apply_test_topics(connection, toml)`, or
  `PaperwatchHome.set_topics(toml)` for a command-line home. Use `topic_id_by_key` wherever a test needs the internal
  id.
- **A test name states the guarantee:** `test_stale_worker_cannot_overwrite_the_reclaiming_workers_result`.
- **A bug fix comes with a test that failed before the fix.**
- Test files are named by feature: `tests/test_<feature>.py`. The documents are tested too
  (`tests/test_docs_*.py`): the README's command table, the settings reference, the layer table, and every file,
  test and relative link the documents name.

## How to add ...

### A provider operation

1. Add the operation to `src/paperwatch/providers/provider_rules.toml` under its provider: host, `path_pattern`,
   `query_parameters` (and patterns for their values), budget share, `cost_pool` for OpenAlex, and its own
   `minimum_seconds_between_requests` if the provider states one. Allow exactly the URL shape you build, nothing
   wider.
2. Write the request builder in `providers/provider_requests.py`. It builds the path and query only from validated
   identifiers or approved catalog entries, never from text a model or a paper produced.
3. Add a method on `ProviderGateway` that takes internal or catalogued ids, refuses what it must refuse (a user's
   own identifier while seed lookups are off: `withholds_users_own_identifier`), and calls the builder.
4. Parse the response in its own module in `providers/`, with bounds, into `core.paper_records`.
5. Use it from a discovery stage with its own setting switch in `[discovery]` or `[references]`, and say in
   SECURITY.md and the README's privacy table what it sends.
6. Tests: the fake providers (`tests/fake_paper_providers.py`) answer it; test that the gateway refuses a request
   outside the rule (`tests/test_provider_gateway.py`) and a dot segment (`tests/test_identifier_path_safety.py`).

### A model backend

1. Implement the `ModelBackend` protocol in a module of `models/` (`types.py` defines it): `describe`,
   `capabilities` (context window, output limit, concurrent requests, prices), `check_health`, `diagnose` (the
   checks `doctor` prints) and `complete` (one structured request). Send no tools; the role checks the answer.
2. Add its name to `SUPPORTED_MODEL_BACKENDS` and its settings to `config/sections/model.py`, and build it in
   `build_model_backend` (`app/context.py`).
3. If it reaches the network, it must do so only to the configured model host: extend the model egress policy in
   `security/egress_guard.py` and the base-URL checks, and count spend if it costs money.
4. Make sure `doctor` reports it (`interfaces/cli/commands/doctor_command.py` prints each backend's `diagnose`).

### A model role

1. Write `roles/<role>.py` with a `RoleDefinition`: `role_name`, `prompt_version`, `system_prompt`, a strict
   `output_schema`, `render_user_message`, and `find_semantic_problems` (the host-side checks: every id offered,
   every quotation in the paper, `evidence_checks` for numbers). Set `calls_can_wait = True` only if the job can be
   parked for a batch.
2. Add its default limits to `DEFAULT_ROLE_LIMITS` (`config/sections/roles.py`) and a `[roles.<name>]` table to the
   template.
3. Add a fake answer builder to `roles/fake_answers.py`, so the fake model and the demo can run it.
4. Call it only through `run_role_with_one_repair` in `roles/base.py`, from a stage or a job handler. A new job kind
   needs a handler in `JOB_HANDLERS_BY_KIND` (`app/worker/job_handlers.py`) and its roles in
   `ROLE_NAMES_BY_JOB_KIND` (`app/worker/job_admission.py`).

### A pipeline stage

1. Put it in the stage package it belongs to under `pipeline/`, or add a new stage package and add it to
   `PIPELINE_STAGES` and `ALLOWED_STAGE_IMPORTS` in `tests/test_architecture.py`, with a reason for every edge.
2. Give it the settings section it reads, not the whole configuration.
3. Call it from `app/collect_run.py` (inside `recorded_activity`, so `status` and the dashboard show it), from a
   worker job, or from `app/report_run.py`. Report progress through the `report_line` callback, in plain words.

### A store or a schema change

1. Add the table to the area's module under `storage/schema/`, with a comment for the table and every non-obvious
   column, and write its queries in one store module in `storage/` that takes a connection and returns frozen
   dataclasses. If the table refers to a paper, give it a retention rule (`storage/candidate_retention.py`; a test
   fails until you do).
2. A schema version that is on the main branch never changes: somebody may have a database of it. So a change is three
   edits: the area module, the same change as a new entry at the end of `SCHEMA_MIGRATIONS`
   (`storage/schema/migrations.py`), and `SCHEMA_VERSION` raised by one. A new column stands last in its table, because
   `ALTER TABLE ... ADD COLUMN` puts it there. `paperwatch init` applies the pending migrations.
   `tests/test_schema_migrations.py` migrates a version-1 database with rows in every table and names whatever then
   differs from a new database. `tests/test_database_schema.py` records a digest of the schema statements for each
   version and fails when they change, so a schema change is never made by accident.

### A change to the ranker

Run `paperwatch evaluate ranking` before and after: the second run prints the change ([docs/RANKING.md](docs/RANKING.md)).
`tests/test_ranking_regression_guard.py` fails when a headline metric of the configured ranker on the graded corpus
(hashing test embedder) falls below its recorded floor; the failure message says how to compare. The benchmark's
rows come from the ranker's own lists (`RANKING_SIGNALS`, `FUSION_MODES`, `WEIGHT_SETTING_BY_SIGNAL` in
`core/ranking_signals.py`), so a signal or fusion mode added there is measured with no other change. If the ranking
path's functions change, `pipeline/evaluation/ranking_scoring_adapter.py` is the one place to fix.

### Another embedding model

Add an entry to `PINNED_EMBEDDING_MODELS` (`models/embedding_model_registry.py`) with the source repository URL
(HTTPS), the exact pinned revision, the sha256 of every file, and `allowed_download_hosts` and
`allowed_download_host_suffixes` (the source's host, and the domain its redirect hosts sit under; find them in the
source's documentation or with one `HEAD` request per file, never by downloading). Review the host list with the
pin: the egress policy of `paperwatch embedder` is built from the union of all entries. Dimensions, pooling and the
query instruction are part of the entry; a changed file or revision changes the model's identity, and every paper is
embedded again.

## Pull requests

Keep one topic per pull request. The template's checklist covers the rest: green checks, updated docs and settings
example, no private data, and the security rules.

## Releases

For maintainers. Versions follow [Semantic Versioning](https://semver.org); before 1.0.0, a minor version may
change behavior.

1. Make sure `uv.lock` matches `pyproject.toml` (`uv lock --check`; CI's `uv sync --locked` fails otherwise).
2. Set `__version__` in `src/paperwatch/__init__.py` (the only place the version is written).
3. Move the [Unreleased] notes of CHANGELOG.md under a heading for the version, or regenerate it with
   `uvx git-cliff@2.14.2 --tag vX.Y.Z --output CHANGELOG.md` and keep the breaking changes. Review it, then commit
   both files as `chore(release): vX.Y.Z`.
4. Tag and push: `git tag -a vX.Y.Z -m "paperwatch X.Y.Z" && git push origin main vX.Y.Z`. The release workflow
   checks that the tag matches the version, builds the package, then publishes the GitHub release with the notes
   for that version.
