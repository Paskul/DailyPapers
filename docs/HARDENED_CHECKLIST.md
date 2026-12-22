# Checklist for the hardened deployment

The developers have not run this version's hardened deployment on a server of their own; an earlier version (0.1) ran
one-day trials on one server in this mode. The [Deployment workflow](../.github/workflows/deployment.yml) is set up to
install it on a fresh Ubuntu machine of GitHub's and to check, without a model: the first refusals of items 1 and 2,
accounts and file modes, the extractor image, the access check from both accounts, what each account can reach, the
units and timers, a second `./setup.sh` that changes nothing, the dashboard after a new login, and the removal of the
schedule and dashboard service. See its latest run. It does not reboot, run a model, collect papers, or use a hosted
model. After installing the [hardened deployment](../README.md#setup-script-and-the-hardened-linux-deployment)
on a Linux server (Debian 13 or Ubuntu 24.04, systemd, nftables, rootless Podman), check:

1. `./setup.sh --check` without `settings/paperwatch.toml`: exit 1, the "does not exist" message, no file created,
   `.venv` untouched. With a settings file: "Settings are valid", nothing written.
2. Set `[access] worker_account = "x"` and run `./setup.sh --check`: refused, naming the key and `mode = "local"`.
   The same for `[paths] output_dir = "/srv/elsewhere"`. Undo.
3. Add `[models.second]` with `base_url = "http://localhost:8081/v1"` and route one role to it.
4. First `./setup.sh`, as an account that is not yet in `paperwatch-state`: runs to the end; step 3 says your
   account is a member from its next login on (never "(you are a member)"); step 11 warns that the dashboard service
   was not started.
5. `sudo ls -l /srv/paperwatch/state/paperwatch.sqlite3`: `-rw-rw---- paperwatch-worker paperwatch-state`.
6. `sudo nft list table inet paperwatch_egress`: worker accept rules for `127.0.0.1:8080`, `127.0.0.1:8081` and
   `::1:8081` only, then the worker drop rule. `sudo nft list table inet paperwatch_dashboard_ingress`: your account
   and root accepted on the dashboard port, other accounts dropped. `sudo systemctl restart paperwatch-egress.service`
   reloads both without error.
7. As another ordinary account, `curl -sS http://127.0.0.1:8765/` fails; as yourself (after step 9) it answers.
8. `sudo deploy/check_access_as_service_accounts.sh /srv/paperwatch`: both accounts PASS.
9. Log out of every session and in again; `id -nG` lists `paperwatch-state`; `./setup.sh --settings-only` starts the
   dashboard service; `paperwatch --home /srv/paperwatch status` works as you.
10. `ls /srv/paperwatch/models/bge-base-en-v1.5` shows both files; a second `./setup.sh` says "already installed and
    verified" for each.
11. `grep -E '^(image|container_runtime)' /srv/paperwatch/config.toml` after `./setup.sh` and again after
    `./setup.sh --settings-only`: the same values; `settings/.extractor-choice` shows them.
12. `systemctl cat paperwatch-collect.service` has no `Wants=`. While `paperwatch-report.service` runs, starting
    `paperwatch-collect.service` leaves the report running, and the report is written.
13. `sudo systemd-analyze verify /etc/systemd/system/paperwatch-*.service /etc/systemd/system/paperwatch-*.timer`:
    no errors.
14. On a system whose `/usr/bin/python3` is 3.11, `sudo env "PATH=$PATH" deploy/install_application.sh` stops with
    the "needs a system Python 3.12" message and leaves `/opt/paperwatch` unchanged; with
    `PAPERWATCH_PYTHON=/usr/bin/python3.12` it installs.
15. Local mode on Linux with `umask 022`: after `./setup.sh`, `stat -c %a ~/paperwatch ~/paperwatch/state
    ~/paperwatch/state/paperwatch.sqlite3` gives `700 700 600`.

With a hosted model (all of these refusals with `./setup.sh --check`, which changes nothing):

16. Add `[models.h]` with `backend = "anthropic"`, `model = "claude-sonnet-5-6"`, `api_key_file =
    "model-credentials/anthropic_api_key"`, route `[roles.reviewer] model = "h"`, set `[privacy]
    allow_hosted_models = true`. With a `uv.lock` that does not pin the `anthropic` extra: refused, "run `uv lock` ...".
    After `uv lock`: refused until the key exists in `settings/model-credentials/anthropic_api_key`; refused while it
    is readable by other accounts; with mode 0600 valid, and the "hosted model opt-in" statement appears once, naming
    `paperwatch-worker`, port 443, the three address ranges, 127.0.0.53 and `reviewer`.
17. `./setup.sh` with that opt-in installs the optional dependency (`/opt/paperwatch/venv/bin/python -c 'import
    anthropic'` works). `sudo ls -la /srv/paperwatch/model-credentials`: directory `drwx------` and key `-rw-------`,
    both owned by `paperwatch-worker`; neither you nor `paperwatch-collector` can read the key.
18. `sudo nft list table inet paperwatch_egress`: the sets `hosted_model_api_ipv4` and `_ipv6` with the three ranges;
    worker rules for the local model, the two 127.0.0.53 port-53 rules, the two `@hosted_model_api_* tcp dport 443`
    rules, then the worker drop; the collector's two `@hosted_model_api_*` drops before its `tcp dport 443 accept`.
19. `systemctl cat paperwatch-worker.service paperwatch-report.service`: `IPAddressAllow=localhost 160.79.104.0/23
    153.61.224.0/22 2607:6bc0::/48`; `paperwatch-collect.service` has no `IPAddressAllow`.
20. As `paperwatch-worker`, a connection to `api.anthropic.com:443` succeeds and one to `export.arxiv.org:443` or
    `1.1.1.1:443` fails; the access check still passes; a role routed to the hosted model completes a paper.
21. As `paperwatch-collector`, a connection to `api.anthropic.com:443` times out, one to `export.arxiv.org:443`
    connects.
22. Route the role back to `default` (keep `allow_hosted_models = true`): `./setup.sh --settings-only` refuses
    ("changed since the last full ./setup.sh"); `./setup.sh` prints no opt-in statement, the worker rules no longer
    use the sets, the units show `IPAddressAllow=localhost` only, and setup says the installed key was kept and how
    to remove it.
