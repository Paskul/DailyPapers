# Architecture

How paperwatch is put together, and the rules that keep it that way. A rule marked **(enforced)** is checked by
the named test, so a change that breaks it fails the test suite. The [README](../README.md) describes the tool for a
user; [RANKING.md](RANKING.md) the ranker; [DASHBOARD_API.md](DASHBOARD_API.md) the dashboard's API;
[PERFORMANCE.md](PERFORMANCE.md) where the time goes.

## What the program does

paperwatch answers one question every day: *which papers are worth my time, and why?*

1. **Topics** say what you care about: a private question, public search phrases, arXiv categories, and seed papers
   from your library. Topics are data in the database: they can be added, edited, paused, replaced and archived at
   any time, and every change is a numbered revision.
2. **Discovery** finds candidates, new and old: arXiv category feeds, keyword searches (recent and historical),
   papers that cite or are related to papers a topic values, recommendations from example papers, and the works a
   topic's best candidates cite most (core references).
3. **Screening** ranks every candidate for every active topic on the CPU (seven signals fused into one score), cuts a
   short list per topic, and has the model rate those abstracts (abstract triage). The best-rated papers are promoted
   to a full reading.
4. **Reading** gets the full text from arXiv's HTML version of a paper or, through the extractor sandbox, from its PDF
   (or uses the abstract), reads it with a language model in bounded sections, and stores a review whose every claim
   points at a passage of the paper.
5. **Reporting** publishes one Markdown report per day and a permanent note per paper.
6. The **dashboard** shows all of it and lets the operator steer topics and papers through a request inbox.

## Processes and what each may reach

Each command runs as its own process under exactly one egress policy (`security/egress_guard.py`), installed before
any other work and chosen in one place, `select_egress_policy_for_command` in `interfaces/cli/main.py`. The test
`test_cli_arms_the_policy_of_each_command` (tests/test_sandbox_and_egress.py) checks that each command arms its
policy. The hardened deployment adds a service account and firewall rules per process.

| Process | Command | May reach | Never reaches |
| --- | --- | --- | --- |
| Collector | `collect` | the paper providers in `providers/provider_rules.toml`; may start the configured container runtime | a model |
| Worker | `work`, `reread` | the configured models | paper providers |
| Report | `report` | the configured models | paper providers |
| Comparison of readings | `evaluate reading` | the configured models | paper providers |
| Checks | `status`, `doctor` | the configured models; `doctor` may also start the container runtime (`image inspect`) | paper providers |
| Model download | `embedder` | the pinned embedding model's download hosts | paper providers, models |
| Dashboard | `dashboard` | nothing (it only listens); may run `systemctl show` | everything |
| Scheduler | `run` | nothing: it starts the other commands as child processes of the same Python | everything |
| Demo | `demo` | nothing (it serves its page on loopback) | everything |
| Local commands | `init`, `topic`, `feedback`, `explain`, `evaluate ranking`, `requests`, `capacity`, `backup`, `label-sample`, `screening-calibration`, `retry-failed` | nothing | everything |
| Access check | `access-check` | unguarded: it proves the operating system blocks what a component must not reach | |

A model is either local (a llama.cpp server on this machine) or hosted (the Anthropic API). Hosted models are refused
unless `[privacy] allow_hosted_models = true`; the work policy then admits the API's published address ranges, or the
one host named with `send_api_key_and_prompts_to_base_url_host`. A paper provider's host is never a model host
(`test_the_work_policy_refuses_a_paper_providers_host_even_when_config_loading_is_bypassed`,
tests/test_hosted_model_address.py).

The model has no tools. It receives plain data and returns JSON that must match the role's schema, and every id in an
answer is checked against the ids it was offered. Requests to providers are built by code from approved inputs only.

## Layers

Packages form layers. **A module may import from its own package and from packages in lower layers, never from a
higher layer (enforced: `test_modules_import_only_their_own_package_or_lower_layers`; every package must be on a
layer: `test_every_package_is_on_a_layer`, both in tests/test_architecture.py).** Packages listed together in one row
do not import each other.

| Layer | Package | What it holds |
| ---: | --- | --- |
| 11 | `interfaces.cli` | the `paperwatch` command: argument parsing, one module per command, output for people |
| 10 | `interfaces.dashboard`, `deployment` | the dashboard (server, JSON API, static page); the setup script's settings file and systemd units |
| 9 | `app` | wiring and long-running loops: application context, the collect and report runs, the worker, the scheduler, the demo, backups |
| 8 | `pipeline` | the stages: `discovery`, `screening`, `fulltext`, `reading`, `comparisons`, `reporting`, `evaluation` |
| 7 | `rendering` | Markdown notes for papers and comparisons |
| 6 | `roles` | model tasks: prompt, output schema, host-side checks, and the single code path that runs a role |
| 5 | `topics` | topic life cycle, seeds, and the research profile built from them |
| 4 | `models`, `providers` | model backends; paper providers (the only door to paper providers) |
| 3 | `storage` | the SQLite database: schema, stores, and the on-disk source cache |
| 2 | `config` | typed, validated settings |
| 1 | `security` | egress guard, log and terminal redaction, Markdown safety, dashboard credentials |
| 0 | `core` | vocabulary with no dependencies: ids, records, dates, errors, clock |

`src/paperwatch/demo/` is not a package: it holds `corpus.json`, the invented corpus that the demo and the ranking
benchmark load.

Inside `pipeline`, a stage may import another stage only along the edges in `ALLOWED_STAGE_IMPORTS` in
tests/test_architecture.py **(enforced: `test_pipeline_stages_import_each_other_only_along_allowed_edges`)**. The edges
are `discovery -> fulltext`, `reading -> fulltext`, `comparisons -> reading` and `evaluation -> screening`, each with
its reason in the test. Keep that list short; shared pieces belong in a lower layer.

Further rules:

- **Only `storage` runs SQL (enforced: `test_only_storage_runs_sql`).** Every other package calls a store function.
  A store function takes an open connection and bound values, and returns frozen dataclasses or plain values.
- **Only `providers` and `models` import a network library (enforced:
  `test_network_libraries_are_imported_only_by_providers_and_models`).** The exceptions are listed with their reasons
  in `NETWORK_LIBRARY_EXCEPTIONS`: the egress guard (it wraps the socket calls), the dashboard server (it only
  listens), and `access-check`. `test_network_library_exceptions_name_existing_modules` keeps that list current.
- **Stages get what they need, not everything (enforced:
  `test_only_the_composition_root_and_interfaces_handle_the_whole_configuration`).** Only `app`, `interfaces`,
  `deployment` and `config` mention the whole `AppConfig`. Every other function takes the settings section it reads
  (`ScreeningSettings`, `ReportSettings`, ...), single values, or a small frozen input type defined next to the code
  that needs values from several sections. `app/context.py` builds those inputs, so each command cuts the
  configuration in one visible place.

## Package guide

### `core`

`clock` (the one source of "now"; tests control it), `errors` (every error names the failed component, which sets the
exit code, and carries an operator hint), `identifiers` (internal ids, the only values used in file names),
`scholarly_identifiers` (DOI, arXiv, OpenAlex normalization; a DOI with a dot segment is refused), `work_identity`
(what a record's provider makes a claimed identifier worth), `publication_dates`, `text_normalization`,
`paper_records` (what every provider hands to the catalog), `seed_records`, `topic_records`, `discovery_routes`,
`ranking_signals` (the list of signals and fusion modes), `reading_priority` (the scoring rubric), `abstract_triage`,
`graded_corpus` (the benchmark's corpus format), `batch_wait`, `worker_stop`, `file_output` (atomic writes, and the
proof that a path is inside its directory), `regular_files` (opening without following links), `private_files`,
`plurals`, `work_kinds`, `review_inputs`.

### `security`

`egress_guard` (per-process policies over socket calls and program starts; also the one list of the hosted API's
address ranges), `log_redaction` (no keys, signed URLs or paper text in service logs), `terminal_text` (control and
bidi characters shown as escapes in everything printed), `markdown_safety` (escaping and defanging), `private_files`,
`dashboard_credentials` (token hashing, signed sessions).

### `config`

One module per settings section under `config/sections/`, a generic TOML-to-dataclass loader that refuses unknown
tables and keys and reports every problem at once, cross-field validation, and `removed_settings` (keys of an earlier
layout, refused with what replaced each). `config/templates/config.toml` documents every option with its default; the
example settings file is generated from it. `AppConfig` is built once per process. `unit_names` (systemd unit names)
and `dashboard_defaults` (the dashboard's default port and the addresses it may listen on) are shared by
`deployment` and the dashboard, which do not import each other.

### `storage`

- `database` opens connections and provides `write_transaction`. Every write runs inside one; no transaction is held
  around a network or model call.
- `schema/` holds the schema, one module per area, as ordered `CREATE` statements. `PRAGMA application_id` marks a
  paperwatch database and `PRAGMA user_version` its schema version. The schema changes only through an entry in
  `schema/migrations.py`; `schema/version_1.sql` keeps the first version, and `schema/structure.py` compares two
  databases by their structure. A file from a newer paperwatch, a database of an earlier layout and a file that is not
  a paperwatch database are refused without being modified. `paperwatch init` also refuses a database whose tables,
  columns, keys or indexes are not those of the version it names. Before a migration it writes a copy of the database
  to `backups/` beside it (`database_snapshot`), and it does not migrate when that fails.
- One store module per area: `catalog` (paper identity), `jobs` (the job life cycle), `reviews`, `topic_store`,
  `screening_scores`, `ranking_store`, `promotions`, `promotion_exclusions` (the one place that says which papers are
  kept out of ranking, and why), `candidate_retention` (the one place that says what may be deleted),
  `abstract_triage_store`, `core_references`, `outbound_ledger` (requests to providers, spacing and budgets),
  `model_calls`, `hosted_call_reservations`, `batch_requests`, `service_health` (pauses of models, providers and
  provider operations), `request_inbox` (the dashboard's separate inbox file), `process_liveness` (lock files that
  tell which processes are alive), the `dashboard_*_queries` read models, and so on.

### `models`

A backend implements `ModelBackend` (`types.py`): describe itself, report health, state its capabilities (context
window, output limit, concurrent requests, price), and run one structured request. `llama_cpp_backend`,
`anthropic_backend` and `fake_client` are the backends; `registry` builds the named models of a command. The fake takes
its per-role answer builders as an argument (`roles.fake_answers` supplies them), so `models` never imports `roles`.
`anthropic_models` is the price table; `spend_limits` and `hosted_call_worst_case` reserve a hosted call's worst case
before it is sent; `batch_interface` is the protocol of a batch-capable backend. `inference_lock`, `inference_gate`
and `inference_reservation` give each model its slots across processes (a local model one, a hosted model
`max_concurrent_requests`) and let the report writer reserve the local model. `text_embedders` and
`embedding_model_registry` are the local embedding models used by screening; `embedding_model_installer` downloads a
pinned model and checks its hashes.

### `providers`

`provider_gateway` offers a fixed set of operations defined in `provider_rules.toml`: allow-listed host, path and
parameters, a request budget, a cost share, spacing per provider and per operation, and a ledger row for every request
with credentials redacted. A refusal that may pass (429, 502, 503, 504) is sent once more after a short wait, unless the
provider reports the day's allowance spent or asks for a longer wait. If the retry is refused too, a 429 pauses only
that operation (the whole provider when another of its operations is paused already), and a 5xx pauses the provider; a
timeout, a connection error, a 401, 403 or 500 pauses the provider at once, and an allowance reported spent pauses it
until the next UTC day. Pauses start at five minutes and double up to six hours. `provider_pauses` names the pause rows
of providers and provider operations (`provider:<name>`, `provider:<name>/<operation>`), the one wording every command
uses for them, and which failures count against the record that was asked: `nothing_was_sent` (a pause in force or a
used-up budget) and a rate limit (429) never do. `secure_fetcher` sends the requests
(HTTPS only, no proxies from the environment, redirects checked). Parsers turn provider responses into
`core.paper_records`. Nothing else in paperwatch contacts a paper provider.

### `topics`

A topic has a stable internal id (`tpc_...`), a short key chosen by the user, a status (`active`, `paused`,
`archived`), a priority, an optional expiry date and numbered revisions. Public search phrases are rows with a status:
only `approved` phrases of active topics are ever sent to a provider. `topic_operations` holds every change (each in
one transaction, or joining the caller's); `topic_file` reads and writes the topics file; `research_profile` is what
the rest of the program reads: for each active topic, the text and seeds that define relevance, with a hash that
changes whenever relevance changes. `seeds/` syncs Zotero collections and CSL JSON files and looks up example papers.

### `roles`

A role is data: name, prompt version, system prompt, output schema, limits, and whether its calls can wait for a
batch. `base.py` is the single path that runs one: it checks the context budget against the model's capabilities,
takes an inference slot, reserves hosted spend, validates the answer against the schema and the host-side rules,
corrects citations where that needs no guessing (`answer_salvage`), repairs once, and records the call.
`evidence_checks` holds the one rule for quotations and numbers that every role uses; `quotation_matching` says what
may differ between a quotation and its passage, and `stated_numbers` reads the numbers a text states. `batch_route`
decides per call whether it waits for a batch. A changed prompt or schema bumps the role's `prompt_version`.

### `pipeline`

| Stage | Runs in | Does |
| --- | --- | --- |
| `discovery` | collector | feeds, keyword and historical searches, citing works, semantic search, related works, recommendations, core references, reference fetches, the research role's gap searches, phrase suggestions; `failed_request_waits` keeps a work, phrase or batch whose request was sent and failed waiting for a week |
| `screening` | collector, worker | embeds every candidate, computes and fuses the signals, promotes, cuts the short lists, runs abstract triage (worker), notes title-only papers |
| `fulltext` | collector | reads arXiv's HTML version of a paper, else downloads its PDF and extracts the text in the sandbox; cuts text into passages |
| `reading` | worker | plans a reading that fits the model's context, runs the section reader, reviewer and topic assessor, re-assesses readings when a topic changes |
| `comparisons` | worker | compares two reviews that address the same question; `comparison_queue` queues one only for a review whose best topic score reaches `report.minimum_reading_priority` |
| `reporting` | report | freezes the day's reviews, asks the writer role for the overview, renders the report; `report_also_read` lists the readings the report does not rank |
| `evaluation` | any | the ranking benchmark, label samples and a person's grades on them, the comparison of two ways of reading, screening calibration, model capacity |

Modules directly in `pipeline/` are shared by every stage and import none: `collection_context` (what one collect run
shares), `candidate_budget` (the per-run safety limit on new candidates), `page_ingestion` (catalog one page of
provider records with its checkpoint), `admission_filter` (work types and languages that are not admitted), and
`model_work_context` (what a stage that calls the model receives instead of the app context).

### `app`

`context` builds what a command needs, including the model registry (it gives the fake backend its answer builders
from `roles`). `collect_run` orders the collector's stages; `report_run` runs the stages of one report's publication,
and `unfinished_reports` first finishes an older one that was started and never published. `operator_alerts` finds what
needs the operator, once for `paperwatch status` and the dashboard, which only format it.
`worker/` holds the job handlers, one per job kind, with their registry (`job_handlers`), which job kinds may be
claimed now (`job_admission`: every model a kind uses has a free slot and is not paused), one cycle of claim, handle,
and commit or settle (`work_cycle`), the loop with its job threads and stop handling (`loop`), lease renewal
(`lease_keeper`), the batch steps (`batch_steps`) and abstract triage (`triage_job`). `scheduler/` runs the daily
cycle without systemd: `due_runs` (what is due and what is overdue, pure functions: the collect that searches, passed
`--await-ratings`, and the follow-up `collect --skip-searches` once the ratings arrive or after 60 minutes, unless
the day's reading slots are used),
`supervisor` (child processes, restart delays, ordered stop, one instance per home), `schedule_keeper` (whether
`paperwatch run`, the daily timers or nobody keeps the schedule), `time_limits` (when a hanging collect or report is
stopped), `child_logs`, and the once mode's terminal view and closing summary. `demo_home` and `demo_run` build and
run the demo; `operator_requests` applies the dashboard's requests; `backup` writes snapshots. `ranking_evaluation`
runs `evaluate ranking`. `reading_evaluation` runs `evaluate reading`: it reads papers from a temporary copy of the
database, which also takes the finished stages, while its model calls are logged, paid and queued through the home's
own database like all others.

### `interfaces`

`cli` maps each command to a module in `cli/commands/` and picks the command's egress policy; each command module is
imported only when that command runs. `dashboard` serves a JSON API (`dashboard_server` serves, `dashboard_api` routes, `api_*` modules build
each view, `viewer_access` decides what a visitor may read, `operator_identity` who is the operator,
`peer_socket_owner` reads the Linux socket table, `write_requests` checks writes, `private_text` is the last redaction
step) and a static page without external assets (`static/`). The dashboard opens the main database read-only for each
request; actions taken in the page are written to the separate request inbox and applied by the scheduler, the worker
or the next command.

### `deployment`

`settings_file` splits and validates the setup script's one settings file; `hardened_settings` refuses settings the
hardened deployment cannot honour; `systemd_units` and `daily_schedule` render and install the units of the daily
schedule.

## Security rules

These restate the guarantees in [SECURITY.md](../SECURITY.md). A change that weakens one is a security issue. Each
has tests; the main ones:

1. **The model has no tools and chooses only among what it was offered.** `test_model_requests_never_carry_tools`
   (tests/test_prompt_injection.py),
   `test_the_request_carries_one_system_prompt_one_user_message_the_schema_and_no_tools`
   (tests/test_anthropic_backend.py),
   `test_a_compromised_model_on_an_adversarial_day_cannot_steer_lookups_or_touch_anything` and
   `test_random_hostile_research_answers_never_reach_the_database_with_an_unoffered_id` (tests/test_hostile_model_day.py).
2. **Requests are built by code and go through the gateway.** `test_requests_outside_the_rules_are_refused_even_if_a_builder_produced_them`
   and `test_search_refuses_anything_but_an_approved_catalog_id` (tests/test_provider_gateway.py),
   `test_the_gateway_refuses_a_dot_segment_in_the_path_of_every_operation` (tests/test_identifier_path_safety.py).
3. **Each command runs under one egress policy.** `test_cli_arms_the_policy_of_each_command`,
   `test_worker_policy_allows_only_the_local_model_port`,
   `test_collector_policy_allows_public_https_to_listed_hosts_and_its_container_runtime_only` and
   `test_no_network_policy_refuses_everything` (tests/test_sandbox_and_egress.py).
4. **Untrusted text stays inert.** `test_untrusted_text_never_becomes_a_link_embed_or_tag`
   (tests/test_prompt_injection.py), `test_every_web_address_is_defanged_whatever_character_stands_before_it`
   (tests/test_markdown_inertness.py), `test_a_note_path_is_never_built_from_a_value_that_is_not_an_internal_id`
   (tests/test_output_paths.py), `test_no_script_turns_text_into_markup_or_code_or_names_another_address`
   (tests/test_dashboard_page.py).
5. **PDFs and XML are parsed only inside the extractor sandbox; arXiv's HTML pages only by a parser written in
   Python, within limits.** `test_extractor_command_has_no_network_a_read_only_root_and_one_read_only_input` and
   `test_both_runtimes_get_the_same_isolation_and_docker_never_runs_as_root` (tests/test_sandbox_and_egress.py),
   `test_limits_on_size_tags_nesting_and_output`, `test_a_hostile_page_costs_little` and
   `test_no_address_of_the_page_is_kept` (tests/test_arxiv_html_text.py).
6. **Nothing is sent to a hosted model unless the operator enabled it, and the dashboard cannot change the main
   database directly.** `test_the_dashboard_process_opens_the_main_database_read_only` and
   `test_a_signed_in_operator_request_waits_in_the_inbox_and_the_pipeline_applies_it` (tests/test_dashboard_writes.py).

### When two records are the same paper

A record joins a paper through its own identifiers (its provider's id, the id it was requested by, ids that are the
same work by construction) or through a claim that its provider's clustering (OpenAlex, Semantic Scholar) or the
user's library makes (`core/work_identity.claim_standing`). An identifier typed by a submitter never joins two papers;
the pair becomes a possible match that `status` lists and `resolve` decides. Tests: tests/test_catalog_identity_claims.py
and tests/test_possible_copy_rule.py.

## The data flow of one day

1. `collect` (a live run): seeds, topic example papers, arXiv feeds, recent and historical searches, gap searches,
   expansion routes (citing works, semantic search, recommendations, related works), reference fetches of reviewed
   papers, core references, screening (embed, score, rank, promote from the ratings, cut the short lists, queue the
   triage jobs), source text (downloads and extraction), retention.
2. `work`: triage jobs rate the short lists; under `paperwatch run`, the collect that searches runs with
   `--await-ratings` (it keeps the slots of a topic whose new papers wait for a rating open), and a
   `collect --skip-searches` then promotes from all the ratings and fetches the text of the promoted papers; reading
   jobs read them; reference choices, comparisons, re-assessments and phrase suggestions follow, in priority classes.
3. `report`: at the cutoff, the day's reviews are frozen into a snapshot, the writer role writes the overview, and the
   report and notes are rendered. A report never changes once published.
