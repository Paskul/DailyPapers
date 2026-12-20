# Operator settings

Everything you set lives in this folder, and `./setup.sh` (at the repository root) applies it:

```bash
./setup.sh                  # install / update everything settings/paperwatch.toml describes (safe to re-run)
./setup.sh --settings-only  # quick path after editing topics or config: settings, schedule, dashboard only
./setup.sh --check          # validate; change nothing
```

| File | Committed | What it holds | Installed as |
| --- | --- | --- | --- |
| `paperwatch.toml` | no (private questions) | `[setup]` (home, mode, schedule, dashboard), every config table, and your `[[topics]]` | `<home>/config.toml` + `<home>/topics.toml` |
| `collector_credentials.toml` | no (API keys) | Zotero and OpenAlex keys, mode 0600 | `<home>/credentials/collector.toml`, readable by the collector only |
| `model-credentials/<file>` | no (API key) | mode `"hardened"` only: the API key of a hosted model a role runs on, alone on one line, yours with mode 0600; `api_key_file = "model-credentials/<file>"` names it | `<home>/model-credentials/<file>`, readable by the worker account only |
| `seeds/*.json` | no | CSL JSON seed exports, listed in a topic as `csl_json_files = ["seeds/<file>.json"]` | `<home>/seeds/` |
| `.extractor-image-id` | no | the id of the PDF extractor image setup built (used when `[extractor] image` is empty) | — |
| `.extractor-choice` | no | the extractor image and container runtime the last full `./setup.sh` wrote into `config.toml`; `--settings-only` installs the same | — |
| `.hosted-model-api` | no | mode `"hardened"`: 1 if the last full `./setup.sh` opened the hosted model API to the worker, else 0; `--settings-only` refuses to run when the settings changed that (the firewall, the SDK and the service sandboxes change with it) | — |
| `*.example.toml` | yes | starting points | — |

The first `./setup.sh` creates `paperwatch.toml` for you: from the example, or, if you still have the former
`config.toml` + `topics.toml` here, by combining them unchanged (they are then no longer read; delete them when you
are happy with the new file). It stops so you can review the `[setup]` table before anything is installed.

`paperwatch.example.toml` is generated from the package's templates, so it always shows every option with its
current default (a test keeps it in step). Copy it; don't edit it.

Setup first validates the whole file with the application's own loader (unknown keys, bad values, cross-field
rules), checks that every CSL JSON seed file exists and that Zotero topics have a key, and proves that the file
splits exactly into `config.toml` and `topics.toml`. Nothing is installed if any check fails.

To bring an existing live credentials file into this folder (it stays private: mode 0600, gitignored):

```bash
(umask 077; sudo cat /srv/paperwatch/credentials/collector.toml > settings/collector_credentials.toml)
```

A hosted model in mode `"hardened"` is an opt-in that sends the prompts of the roles it runs (paper text, and a
topic's private question for the roles that read it) to its provider. Setup opens it only when `[privacy]
allow_hosted_models = true` and a role is routed to the hosted model, says so once, and then lets the worker account
(never the collector) reach the provider's published API addresses over HTTPS. It needs `uv.lock` to pin the
`anthropic` extra (`uv lock`, which needs the network) and the key in place:

```bash
mkdir -p settings/model-credentials && chmod 700 settings/model-credentials
(umask 077; "${EDITOR:-nano}" settings/model-credentials/anthropic_api_key)   # the key alone on one line
```
