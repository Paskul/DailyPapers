# Security policy

paperwatch assumes that papers are hostile: a PDF, an abstract or a provider's answer can contain text written to
manipulate a language model. Its design is that even a fully manipulated model cannot make paperwatch reach the
network, run programs or write outside its folders. A way around any part of that is a vulnerability, and reports are
very welcome.

## Reporting a vulnerability

**Please don't open a public issue.** Report privately through GitHub:
[**Report a vulnerability**](https://github.com/Paskul/DailyPapers/security/advisories/new) (the Security tab of the
repository, then "Report a vulnerability").

Please include:

- the version (`paperwatch --version`) or commit, and how you run it (`./setup.sh` local or hardened mode, or
  `paperwatch run` from a clone);
- what an attacker controls (a paper's text, a PDF, a provider response, the model's answers, a dashboard visitor)
  and what they gain;
- steps to reproduce, ideally a synthetic paper or a fixture.

Please leave out your API keys, your private research questions and copyrighted paper text. A synthetic example shows
the problem just as well.

What to expect: this is a project with a single maintainer, so responses are best effort. You can expect an
acknowledgement within 7 days and an assessment within 30. Fixed issues are published as a GitHub security advisory,
crediting you unless you prefer otherwise. Please allow up to 90 days before disclosing publicly.

## Supported versions

paperwatch is before 1.0. Fixes go into `main` and the next release; only the latest release is supported.

## Threat model

| Who | Controls | Trusted? |
| --- | --- | --- |
| Paper authors and submitters | titles, abstracts, full texts, PDFs, identifiers they type | no |
| Paper providers (arXiv, OpenAlex, Semantic Scholar, Zotero) | their answers | no: every answer is parsed with bounds and treated as data |
| The language model | its answers | no: every answer is checked by code against the input it was given |
| Dashboard visitors | HTTP requests to the dashboard port | no, unless signed in as the operator |
| Other local accounts | connections to loopback ports; files they can write | no |
| The operator's account, root, and any account that can write the state directory | everything | yes |

## Guarantees

These hold in every mode. The tests named in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[CONTRIBUTING.md](CONTRIBUTING.md) check them.

1. **The model has no tools and chooses only among what it was offered.** Every request carries plain data and a
   JSON schema that forbids unknown fields; no request carries tools. Every id in an answer is checked against the ids
   in its input, and again before it is stored. Every quoted passage is checked against the paper's own text, and the
   value of every number a claim writes in digits against the cited passages (step 4 in [README.md](README.md) names
   what is not checked, such as units and "Table 3"). Reasoning markup is removed from a local model's answer only
   where it stands before the answer; text inside the answer is never altered.
2. **Requests to paper providers are built by code.** Every request goes through one gateway, using an operation
   defined in the read-only `providers/provider_rules.toml`: an allow-listed host and path, fixed parameters, a
   request budget, spacing, and a row in the outbound request log with credentials redacted. HTTPS GET, or POST for
   the one operation whose rule says so, with a JSON body of identifiers serialized by the gateway. A path with a dot
   segment is refused.
3. **Each command runs under one egress policy**, installed before any other work: only `collect` may reach paper
   providers; `work`, `report`, `reread`, `evaluate reading`, `status` and `doctor` reach only the configured models;
   `embedder install` reaches only the pinned model's download hosts; `paperwatch run` opens no connection and may
   start only the Python that runs paperwatch; `demo`, `topic`, `evaluate ranking` and the other local commands reach
   nothing. `access-check` runs unguarded so that it can prove the operating system blocks what a component must not
   reach.
4. **Untrusted text stays inert.** Paper text, titles, provider data and model output never appear in a file name, a
   path or a shell command: paths are built from internal ids, and every output write first proves that its resolved
   path is inside its directory. In notes and reports, HTML is neutralised, Markdown syntax escaped, web and e-mail
   addresses defanged (`https[:]//`, `name[@]host`), and control and bidi characters removed. In the terminal and
   logs, control, format, bidi and line-separator characters are shown as `\uXXXX`. The dashboard inserts every text
   with `textContent`; the page has no inline script or style, loads nothing from another host, and links only to
   arXiv and DOI addresses the server built. An XML document with a document type or entity declaration is refused.
5. **PDFs and XML are parsed only inside the extractor sandbox**: a container with no network, a read-only root, all
   capabilities dropped, no new privileges, a non-root user, one read-only input, and limits on memory, processes, CPU,
   temporary space and wall-clock time. Without a container runtime and image, no PDF or XML file is parsed.
   The HTML version of an arXiv paper is parsed in the collector's own process, because its parser is of another kind:
   the standard library's `html.parser` is written in Python, so a hostile page cannot corrupt memory; it knows no
   entity declarations and runs no script. The size of a page, its tags, its nesting and the text it gives have fixed
   limits, no address in it is kept, and nothing it links to is loaded.
6. **Files.** `paperwatch init` creates the home, its state, cache and local-sources directories readable by your
   account only (0700), and the configuration, topics file and database readable and writable by your account only
   (0600). Reports and notes keep your usual permissions. `doctor` warns when another account can read the home's
   private files. Locks, pid files, logs, the request inbox and note mode changes refuse a symlink in place of the
   file. `paperwatch backup` follows no link and leaves out credentials and raw PDFs.
7. **Nothing is sent to a hosted model unless you turn it on** (below), and the dashboard cannot change the main
   database directly.

## What providers learn

paperwatch sends paper providers (arXiv, OpenAlex, Semantic Scholar, and Zotero for your own library) only requests
built by code. On its own it sends: your approved public search phrases and arXiv categories of active topics; the
identifiers of papers it found through those public routes and judged relevant itself (as anchors for citing and
related works, as recommendation examples, and to look up their references); and your network address and the time
of each request. From these a provider can learn the subject area your topics cover, but not your private questions,
your seed library or your feedback.

Core references (`[discovery] core_references_enabled`, on by default): OpenAlex work ids of each topic's best-ranked
candidates, to read their reference lists, then the ids of works several of them cite. Which candidates rank best
follows from your private question, so the set of ids says something about it, as the reference fetches of read
papers already do. No title, question or phrase is sent. Ids of your seeds, example papers and rated papers are sent
only with `[collector] allow_lookup_by_seed_identifier = true`.

With `[collector] allow_lookup_by_seed_identifier = true`, it also sends the identifiers of papers you named (seeds
from Zotero or CSL JSON, a topic's example papers) and papers you rated: looked up by DOI or arXiv id, used as anchors
for citing and related works, and as positive or negative recommendation examples (a paper you marked not relevant is
sent as a negative). A provider can then learn which papers you collect and what you rejected. With the setting false
(the default), none of this is sent, even for a paper a public route also found. The gateway enforces this for every
operation.

A topic's question is never sent to a paper provider. Proposed phrases (made by the model from your question and
readings) are sent nowhere until you approve them; `[discovery] auto_approve_suggested_phrases = true` approves them
at once, and text shaped by the question then leaves the machine as a search phrase.

Towards providers the collector spaces its requests, retries a request refused with HTTP 429, 502, 503 or 504 once
(waiting as long as the provider's Retry-After asks, at most 30 seconds, otherwise at least 2 seconds and twice the
operation's spacing; a Retry-After above 30 seconds, or a day's allowance the provider reports spent, is not retried), and never sends more than one extra request per
refused request. The retry counts against the day's budget and has its own line in the request log. Credential
refusals (401, 403), internal errors (500), timeouts and connection errors are never retried. Whether OpenAlex always
accepts its semantic searches 1.5 seconds apart, and how its Retry-After looks on a refusal, were not checked
systematically against the live service.

## A hosted model

Off by default. If you set `[privacy] allow_hosted_models = true` and route a role to a `[models.<name>]` table with
`backend = "anthropic"`:

- each call of that role sends its instructions and input to the Anthropic API: topic questions (for the roles that
  read them), paper titles, abstracts, full-text passages, and section notes and reviews made from them; the API key
  is sent with every request and with the health check's model lookup;
- the model commands may additionally resolve `api.anthropic.com` and reach the API's published address ranges over
  HTTPS. A hosted model is accepted only at `https://api.anthropic.com` or a loopback address, unless its
  `send_api_key_and_prompts_to_base_url_host = true` names another HTTPS host: then the key and the prompts go there,
  and that host is pinned to the addresses it resolves to when the command starts. A paper provider's host is always
  refused, and a base URL with a user name, password, query or fragment is refused;
- the refusal fallback sends nothing new to no new party: a declined request is answered by another model of the
  same provider;
- the batch route sends the same request bodies to the same provider, without the fallback option. Stored batch
  results are untrusted model output and are checked like a direct answer;
- the key is read only from a regular file owned by the reading account with no group or world access (or from
  `ANTHROPIC_API_KEY`); it is never written to `config.toml`, the database, logs, `status` or the dashboard;
- spending is bounded by `[spend]`: the counted spend of a day or month never passes its limit; the provider's bill
  passes it only where a request cost more than its worst case. The exact wording of that bound is in
  `src/paperwatch/models/spend_limits.py`.

A local model never falls back to a hosted one.

## The dashboard

The dashboard opens the main database read-only, always, and listens only on loopback or this machine's Tailscale
address. Its only write is the request inbox (`state/inbox/requests.sqlite3`), and only for a signed-in operator.
Every write needs JSON, the dashboard's own Origin, a custom header, a bounded Content-Length and the session's secret,
all checked before the body is read. The pipeline applies requests with the same checks as the command line.

**Viewers** (everybody who is not signed in) read what `[dashboard] viewer_access` allows: `results` (the default),
`status` or `none`. At `results` they never see topic questions, example papers, notes, request contents, the
model's reasons, local paths (cut to the file name), the operator's login, revision hashes and change notes, or which
papers are your examples or seeds. Report summaries, comparisons and suggested phrases are written with the question
in view and can reveal what it is about; replacing exact copies of the question is a safeguard against accidents, not
a privacy control. Use `status` or `none` if your questions must stay private. Tailscale Funnel publishes the
dashboard to the internet at the viewer level: `viewer_access = "none"` is the protection.

**The operator** signs in with the token `paperwatch dashboard token` prints (stored hashed, in a 0600 file), or by a
listed Tailscale login. The `Tailscale-User-Login` header is believed only when the dashboard listens on loopback
only, the connection comes from loopback, exactly one header names a listed login, and, on Linux, the kernel's socket
table shows that the connecting socket belongs to the account `tailscaled` runs as (`[dashboard]
tailscale_daemon_account`, default `root`). Where that table cannot be read (macOS, other systems, a sandbox that
hides it) the header is ignored unless `trust_tailscale_header_from_any_local_process = true`, which lets every
local account and process act as the operator. The socket-owner check was tested against crafted kernel tables only,
never against a real `tailscaled`; whether its proxied connection always shows as a socket of its account on every
distribution was not tried. The dashboard behind HTTPS (`Secure` cookies) and behind Tailscale Funnel was not tried
either, and the page itself was checked in one browser on a Mac.

Sessions need their secret on every operator read and write; a cookie alone reads as a viewer. Sign-out ends a
session on the server until the dashboard restarts or the session would have expired; `paperwatch dashboard
sign-out-everywhere` ends every session, also across restarts. One session cannot be ended from elsewhere on its own.

Limits a visitor cannot push: wrong tokens are answered after about a second and never lock out the right one (at most
four token checks run at once). A request must arrive whole within 10 seconds; one address may hold at most 32
connections at once, and the server 64. Bodies above 16 KiB are refused before they are read. Malformed requests get a
short refusal with the security headers and one log line. The dashboard answers only to `localhost`, `127.0.0.1`,
`::1`, its listen address and the names you add, which closes DNS rebinding.

In hardened mode, setup loads a firewall rule that lets only the operator account and root (for `tailscale serve`)
connect to the dashboard port (`[setup] dashboard_port`) on this machine. In local mode, or for another port, keep
other accounts off the machine or rely on the operator token.

## What one paper can do to others

A paper's text reaches the model when that paper is read. Its review is later shown as a comparison anchor when other
papers on the same question are assessed, and the day's report and comparisons put several papers in front of the
model at once. So text planted in one paper can influence how the model words and weighs other papers: their rating
against an anchor, a comparison, the report's prose. What it cannot do, enforced by the host: make the tool act or
reach the network; write anywhere but paperwatch's own directories; attribute a passage to a paper that does not
contain it; change another paper's stored review (reviews are only ever inserted, for the paper of the job being
finished). Text about another paper reaches the assessor bounded in length, on one line, cleaned of control
characters, and labelled as data.

Someone who writes paper text cannot make the evidence check use unbounded time or memory with a long number or
exponent, cannot have "100%" in a claim pass as backed by "one" or "1", nor a value as backed by the number of a table,
a section or a step, and cannot stall collection or report writing with a run of characters chosen to slow a regular
expression.

## When two records are the same paper

Title, authors and DOI of any published paper are public, so a submitter can copy all three; metadata agreement
therefore never joins two records. A record joins a paper through its own identifiers (its provider's id, the id it
was requested by) or through a claim that its provider's clustering (OpenAlex, Semantic Scholar) or your own library
makes. An identifier a submitter typed (the DOI field of an arXiv submission) never joins two papers: the two stay
separate, each read and reported under its own identifier, and the pair is listed by `paperwatch status` for you to
resolve. Even an exact copy catalogued first cannot keep the genuine paper out of ranking once a provider or your
library confirms the genuine paper's identifier: the copy is then the one held. Two papers that no provider lists are
decided as before, the earlier one first, until you resolve the pair. A provider that itself merges a hostile preprint
into a work counts as confirmation; how OpenAlex and Semantic Scholar merge preprints was not tested.

Someone who can write the database (another account with write access to the home) cannot make `report` or the
worker write a file outside the notes and reports directories: a row whose id is not an internal id is skipped,
named in the log and counted by `status`. They do control everything the database holds, and the database file itself
is outside these protections.

Someone who can create files in the state or output directory cannot make the tool write, append to or change the
mode of another file through a symbolic link placed where a lock, pid file, log, note or the request inbox would be,
and cannot make `paperwatch backup` copy a file through a link (links are left out and counted; the restore check
reports links in a restored home). The settings files at the top of the home are copied as they are: the home
directory itself belongs to you.

## The hardened deployment

`./setup.sh` with `mode = "hardened"` (Linux) adds operating-system enforcement: paperwatch installed read-only in
`/opt/paperwatch`; separate collector and worker accounts; nftables egress rules; sandboxed systemd services. The
worker account may connect to the configured local model servers only (one firewall rule per loopback address and
port); its systemd sandbox allows IP traffic to this machine only. The collector account may resolve names and open
HTTPS connections to public addresses, and can never reach the hosted model API: the firewall drops its connections
to the API's addresses. The developers have not run the hardened deployment on a server of their own; the README lists the
checks to make after installing.

**Hosted model opt-in.** When `[privacy] allow_hosted_models = true` and at least one role is routed to a hosted
model, `./setup.sh` in hardened mode weakens the rule that the worker reaches this machine only, for the
`paperwatch-worker` account alone: nftables lets it send DNS queries to the local stub resolver 127.0.0.53 (UDP and
TCP port 53) and open TCP connections to port 443 of the Anthropic API's published addresses 160.79.104.0/23,
153.61.224.0/22 and 2607:6bc0::/48; the systemd units that call the model add the same three ranges to
`IPAddressAllow=`; and the in-process egress guard admits `api.anthropic.com` on port 443 at those addresses. The
prompts of the routed roles and the API key then leave the machine for the provider. What stays closed: every other
address and port for the worker (the DNS lines let it resolve any name, which can carry data to a domain's name
server; to close that channel, pin the API's address in `/etc/hosts` and delete the two DNS lines, as
`deploy/nftables/paperwatch-egress.nft` explains); the collector cannot reach the API's addresses at all; the
dashboard, the extractor sandbox and the local model rules do not change. The API key is installed as
`<home>/model-credentials/<file>`, owned by `paperwatch-worker`, mode 0600, in a directory only that account can
open. Without a role on a hosted model nothing of this is opened, whatever `[privacy]` says.

The installation pins every dependency by hash from `uv.lock`, except the build backend (hatchling) that pip downloads
to build the paperwatch wheel itself, without a hash check.

## Settings that weaken a guarantee

Each is off by default, and `doctor` or `status` says when it is on.

| Setting | What it gives up |
| --- | --- |
| `[privacy] allow_hosted_models = true` with a role on a hosted model | prompts (paper text, topic questions) and the API key go to the provider |
| `[models.<name>] send_api_key_and_prompts_to_base_url_host = true` | the key and prompts go to the host you named instead |
| `[collector] allow_lookup_by_seed_identifier = true` | providers learn which papers you named or rated |
| `[discovery] auto_approve_suggested_phrases = true` | phrases shaped by your private question are sent without your review |
| `[dashboard] trust_tailscale_header_from_any_local_process = true` | every local account and process can act as the dashboard operator |
| `[dashboard] viewer_access = "results"` (the default) on a shared network or behind Funnel | visitors can infer what your questions are about from reports and comparisons |
| `[model] allow_non_loopback_host = true` | the local model server may be on another machine your network reaches |
| `[extractor] container_runtime = "docker"` | the extractor runs under Docker's root daemon; membership in the docker group is root-equivalent |
| `apply_egress_rules.sh --allow-hosted-model-api` (set by setup for the opt-in) | the worker may resolve any name through the local resolver |

## Scope

In scope is anything that lets untrusted input (paper text, a PDF, provider data, a dashboard visitor) or the model's
output:

- cause a network request that `providers/provider_rules.toml` does not define, or reach a host outside a command's
  egress policy;
- choose a request's target, a file path, or a program to run;
- escape the extractor sandbox, or give the extractor network access;
- write outside the paperwatch home, or change another paper's notes or reports;
- inject active Markdown or HTML into notes, reports or the dashboard page;
- leak API keys, private research questions or paper text into logs, the outbound request log, backups, requests to
  providers, or dashboard answers for viewers;
- make the dashboard reachable from other hosts, change state through it without being the operator, or become the
  operator without the token or a proved Tailscale login;
- send a hosted model call without its worst case counted against `[spend]`, or make the spend total end below what
  the provider bills for reasons other than those named in `src/paperwatch/models/spend_limits.py`;
- send an API key to a host other than the configured model host.

Also in scope: weaknesses in the deploy scripts that undermine the hardened deployment (file permissions, service
accounts, firewall rules), and weaknesses in how dependencies, the screening model and the extractor image are
pinned and verified.

Out of scope:

- vulnerabilities in llama.cpp, Podman, Docker, poppler, Python, the kernel or other upstream software (please report
  those upstream, and tell us if the way paperwatch uses them makes them worse);
- setups that remove a control and then observe that it is missing, such as running `llama-server` with tools,
  agent or MCP features, or turning on a setting from the table above;
- an attacker who already controls the operator's account, root, or an account that can write the state directory;
- the quality of the model's reviews (please open an ordinary issue).

## Keeping an installation patched

- `git pull` and then `./setup.sh` installs exactly the reviewed, hash-pinned dependency versions in `uv.lock`.
- **Rebuild the extractor image now and then**, monthly for example. poppler parses untrusted PDFs, and its Debian
  base image is resolved only when the image is built, so neither Dependabot nor `git pull` updates it. Delete
  `settings/.extractor-image-id` (and any `[extractor] image` in your settings file), then run `./setup.sh`: it builds
  a fresh image and installs its id.
- Keep llama.cpp up to date, and run `llama-server` without `--tools`, `--agent`, MCP options or remote model
  downloads (`paperwatch doctor` fails if the server exposes tools).
