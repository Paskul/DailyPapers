#!/usr/bin/env bash
# Install or update paperwatch from ONE settings file: settings/paperwatch.toml.
#
#   ./setup.sh                  install / update everything the settings file describes (safe to re-run)
#   ./setup.sh --check          validate the settings and show the plan; change nothing
#   ./setup.sh --settings-only  only re-apply settings/paperwatch.toml (topics, config, keys, seeds), the schedule,
#                               and the dashboard service: the quick path after editing topics
#   ./setup.sh --settings FILE  use another settings file
#
# Run it as YOURSELF (not with sudo). Mode "local" (the default) installs into a home you own and never asks for sudo;
# it works on Linux (x86-64 or arm64, glibc 2.28+) and on macOS 14+ with Apple silicon, the platforms uv.lock has
# wheels for. Mode "hardened" (Linux only, optional hardening) asks for sudo where a step needs root.
# The first run without settings/paperwatch.toml creates it (from the example, or from a former settings/config.toml +
# settings/topics.toml pair) and stops so you can edit it.
#
# Steps, hardened mode (each one skips work that is already done):
#    1. validate the settings with the application's own loader (nothing changes if they are invalid), and refuse
#       settings the hardened deployment cannot honour (other account names, state/output/credentials elsewhere, a
#       model server on another machine, a hosted model at another address than its provider's own API)
#    2. install the application read-only in /opt/paperwatch            (deploy/install_application.sh)
#    3. create the home, the service accounts, and permissions           (deploy/setup_service_accounts.sh)
#    4. build the sandboxed PDF extractor if its image is missing        (deploy/build_extractor_image.sh)
#    5. install config.toml, topics.toml, API keys, and seed files into the home
#    6. create or migrate the database (as the worker account), then apply topics.toml to it: topics whose key is
#       new are added and changed ones get a new revision; nothing is archived (`paperwatch topic apply --prune` does)
#    7. install the pinned screening model                               (deploy/install_embedding_model.sh)
#    8. load the firewall rules: the worker may reach the configured local model servers only, and only you (and
#       root, for `tailscale serve`) may connect to the dashboard port   (deploy/apply_egress_rules.sh)
# A hosted model is an explicit opt-in: with [privacy] allow_hosted_models = true AND a role routed to a hosted model,
# step 1 says what leaves the machine, step 2 installs the hosted backend's SDK from uv.lock (it stops first, changing
# nothing, if the lock does not pin it), step 5 installs the model's API key from settings/model-credentials/ for the
# worker account alone, and step 8 and the schedule's worker and report units let the worker account reach the hosted
# API's published addresses over HTTPS. Without a role on a hosted model none of this happens.
#    9. verify: access limits from both accounts, then `doctor`
#   10. daily schedule on or off, as [setup] daily_schedule says
#   11. dashboard service on or off, as [setup] monitor_service says
# Steps that need your new membership in the shared group run through sudo, so the first run goes to the end; your
# own `paperwatch status` and the dashboard service need it too, and get it at your next login.
# Local mode: the same without 2, 3, 8, and the access check; everything runs from this repository as you, the home
# is readable by you only, and step 7 is `paperwatch embedder install`. Keep it running with
# `paperwatch run --dashboard`; [setup] daily_schedule = true installs systemd user units instead (Linux).
# Installing needs uv (https://docs.astral.sh/uv/); --check only needs a Python 3.12+ (the active virtual
# environment's, this repository's .venv, python3, or one uv already has) and writes nothing.
set -euo pipefail

REPOSITORY_DIR="$(cd "$(dirname "$0")" && pwd)"
SETTINGS_FILE="$REPOSITORY_DIR/settings/paperwatch.toml"
CHECK_ONLY=0
SETTINGS_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --check) CHECK_ONLY=1; shift ;;
        --settings-only) SETTINGS_ONLY=1; shift ;;
        --settings) SETTINGS_FILE="$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")"; shift 2 ;;
        -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1 (see ./setup.sh --help)" >&2; exit 2 ;;
    esac
done

[[ $EUID -ne 0 ]] || { echo "run ./setup.sh as yourself, not with sudo (it asks for sudo where needed)" >&2; exit 1; }
HAVE_UV=0; command -v uv >/dev/null && HAVE_UV=1
if [[ $HAVE_UV == 0 && $CHECK_ONLY == 0 ]]; then
    echo "uv is not installed: https://docs.astral.sh/uv/ (./setup.sh --check works without it)" >&2; exit 1
fi
SETTINGS_DIR="$(dirname "$SETTINGS_FILE")"
OPERATOR_ACCOUNT="$(id -un)"
INSTALL_DIR=/opt/paperwatch
SYSTEM_UNIT_DIR=/etc/systemd/system
USER_UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
SAVED_EXTRACTOR_IMAGE_FILE="$SETTINGS_DIR/.extractor-image-id"   # the image a full run built (a build cache)
EXTRACTOR_CHOICE_FILE="$SETTINGS_DIR/.extractor-choice"         # what a full run put into [extractor]
HOSTED_MODEL_API_FILE="$SETTINGS_DIR/.hosted-model-api"         # hardened: 1 if a full run opened the hosted API
DAILY_TIMERS=(paperwatch-collect.timer paperwatch-report.timer)
DAILY_UNITS=(paperwatch-collect.service paperwatch-collect.timer paperwatch-worker.service paperwatch-report.service
             paperwatch-report.timer)
MONITOR_UNIT=paperwatch-monitor.service

step() { echo; echo "== $*"; }
note() { echo "   $*"; }
warn() { echo "   WARNING: $*" >&2; }
find_plain_python() {  # a Python 3.12+ that is not run through uv: the active venv, this repository's, python3, uv's
    local candidate
    for candidate in "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" "$REPOSITORY_DIR/.venv/bin/python" \
            "$(command -v python3 || true)" "$( ( [[ $HAVE_UV == 1 ]] && cd / && uv python find '>=3.12' ) 2>/dev/null || true)"; do
        if [[ -n "$candidate" && -x "$candidate" ]] \
                && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))' 2>/dev/null; then
            echo "$candidate"; return 0
        fi
    done
    return 1
}
PLAIN_PYTHON=""
if [[ $HAVE_UV == 0 || $CHECK_ONLY == 1 ]]; then   # --check never lets uv create or sync an environment
    PLAIN_PYTHON="$(find_plain_python)" || { echo "no Python 3.12 or newer found (install uv or python3)" >&2; exit 1; }
    export PYTHONDONTWRITEBYTECODE=1
fi
repo_python() {  # uv's environment when installing; otherwise the plain Python with this repository's sources
    if [[ -z "$PLAIN_PYTHON" ]]; then
        uv run --project "$REPOSITORY_DIR" --frozen --quiet python "$@"
    else
        PYTHONPATH="$REPOSITORY_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PLAIN_PYTHON" "$@"
    fi
}
install_private_file() {  # <source> <destination>: mode 0600, creating the parent directory (GNU and BSD install)
    mkdir -p "$(dirname "$2")"
    install -m 0600 "$1" "$2"
}

# ---- 0. the settings file -------------------------------------------------------------------------------------------
if [[ ! -f "$SETTINGS_FILE" ]]; then
    if [[ $CHECK_ONLY == 1 ]]; then
        echo "$SETTINGS_FILE does not exist, so there is nothing to check (nothing was changed)." >&2
        echo "Run ./setup.sh without --check to create it from the example, then edit it." >&2
        exit 1
    fi
    (cd "$REPOSITORY_DIR" && uv sync --frozen --quiet)
    if [[ -f "$SETTINGS_DIR/config.toml" && -f "$SETTINGS_DIR/topics.toml" ]]; then
        repo_python -m paperwatch.deployment.settings_file migrate "$SETTINGS_DIR/config.toml" \
            "$SETTINGS_DIR/topics.toml" "$SETTINGS_FILE"
        echo "Your former settings/config.toml and settings/topics.toml are now one file: $SETTINGS_FILE"
        echo "(the two old files are no longer read; delete them when you are happy with the new one)."
    else
        (umask 077; repo_python -m paperwatch.deployment.settings_file write-example "$SETTINGS_FILE")
        echo "Created $SETTINGS_FILE from the example."
    fi
    echo "Review its [setup] table (home, mode) and your [[topics]], then run ./setup.sh again."
    exit 0
fi
if [[ $CHECK_ONLY == 0 ]]; then (cd "$REPOSITORY_DIR" && uv sync --frozen --quiet); fi

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT
chmod 0755 "$STAGE_DIR"   # the service accounts read the staged config during `init` / unit rendering
stage_settings() {  # [--extractor-image ID] [--container-runtime NAME] [--recorded-extractor-choice FILE]
    repo_python -m paperwatch.deployment.settings_file stage "$SETTINGS_FILE" "$STAGE_DIR" \
        --lock-file "$REPOSITORY_DIR/uv.lock" "$@"
    # shellcheck source=/dev/null
    source "$STAGE_DIR/setup.env"
}

step "1. validate $SETTINGS_FILE"
if [[ $SETTINGS_ONLY == 1 && $CHECK_ONLY == 0 ]]; then
    [[ -f "$EXTRACTOR_CHOICE_FILE" ]] || {
        echo "no full ./setup.sh has recorded the PDF extractor it set up ($EXTRACTOR_CHOICE_FILE is missing)." >&2
        echo "Run ./setup.sh (without --settings-only) once; --settings-only then keeps what it chose." >&2
        exit 1
    }
    stage_settings --recorded-extractor-choice "$EXTRACTOR_CHOICE_FILE"
    if [[ "$SETUP_MODE" == hardened ]] \
            && [[ "$HOSTED_MODEL_API" != "$(cat "$HOSTED_MODEL_API_FILE" 2>/dev/null || echo 0)" ]]; then
        echo "the hosted model opt-in ([privacy] allow_hosted_models with a role on a hosted model) changed since the \
last full ./setup.sh; the firewall, the installed SDK and the service sandboxes change with it, so run ./setup.sh \
(without --settings-only)." >&2
        exit 1
    fi
else
    stage_settings
fi
if [[ "$SETUP_MODE" == hardened ]]; then
    PAPERWATCH_BIN="$INSTALL_DIR/venv/bin/paperwatch"
    PAPERWATCH_PYTHON="$INSTALL_DIR/venv/bin/python"
else
    PAPERWATCH_BIN="$REPOSITORY_DIR/.venv/bin/paperwatch"
    PAPERWATCH_PYTHON="$REPOSITORY_DIR/.venv/bin/python"
fi
note "daily schedule: $([[ $DAILY_SCHEDULE == 1 ]] && echo on || echo off); dashboard service: \
$([[ $MONITOR_SERVICE == 1 ]] && echo "on ($MONITOR_LISTEN_ADDRESS:$MONITOR_PORT)" || echo off)"

if [[ "$SETUP_MODE" == hardened ]] && compgen -G "$SYSTEM_UNIT_DIR/paperwatch-pilot-*" >/dev/null; then
    message="units of a one-day pilot from an earlier version are installed (in $SYSTEM_UNIT_DIR); finish it first \
with: sudo systemctl start paperwatch-pilot-finish.service (the pilot's own finish step: it stops the pilot and \
removes its units), then run setup again"
    if [[ $CHECK_ONLY == 1 ]]; then warn "$message"; else echo "refusing: $message" >&2; exit 1; fi
fi
if [[ $CHECK_ONLY == 0 && $SETTINGS_ONLY == 0 && "$SETUP_MODE" == hardened ]]; then
    # Before anything changes: the programs that only later steps would miss. /usr/sbin is often not in a user's PATH.
    for required_program in sudo systemctl nft; do
        PATH="$PATH:/usr/sbin:/sbin" command -v "$required_program" >/dev/null || {
            echo "mode \"hardened\" needs $required_program, which is not installed (packages: sudo, systemd, nftables); \
nothing was installed" >&2
            exit 1
        }
    done
fi
if [[ $CHECK_ONLY == 1 ]]; then
    echo
    echo "Settings are valid. ./setup.sh would set up $PAPERWATCH_HOME in $SETUP_MODE mode (nothing was changed)."
    exit 0
fi

# ---- helpers ------------------------------------------------------------------------------------------------------
SETTINGS_CHANGED=0
SCHEDULE_INSTALLED=0
DASHBOARD_SERVICE_RUNNING=0
operator_has_shared_group() {  # true when THIS shell already has the group (a new membership needs a new login)
    [[ " $(id -nG) " == *" $SHARED_GROUP "* ]]
}
home_has_config() {  # hardened: through sudo, which also works before your new group membership is active
    if [[ "$SETUP_MODE" == hardened ]]; then
        [[ -f "$PAPERWATCH_HOME/config.toml" ]] || sudo test -f "$PAPERWATCH_HOME/config.toml"
    else
        [[ -f "$PAPERWATCH_HOME/config.toml" ]]
    fi
}
path_is_inside_home() { [[ "$1" == "$PAPERWATCH_HOME" || "$1" == "$PAPERWATCH_HOME"/* ]]; }

install_settings_file() {  # <source> <destination>: hardened: you + group read; local: you only
    local source_file="$1" destination_file="$2"
    # hardened: compare through sudo too. Until your next login you cannot read the home, and an unchanged file must
    # not count as changed (that would restart the worker).
    if { [[ -f "$destination_file" ]] && cmp -s "$source_file" "$destination_file"; } \
            || { [[ "$SETUP_MODE" == hardened ]] && sudo cmp -s "$source_file" "$destination_file" 2>/dev/null; }; then
        note "unchanged  $destination_file"; return
    fi
    SETTINGS_CHANGED=1
    if [[ "$SETUP_MODE" == local ]]; then
        install_private_file "$source_file" "$destination_file"
    elif [[ -w "$destination_file" ]]; then
        cat "$source_file" > "$destination_file"   # keeps owner, group, and mode
    else
        sudo install -o "$OPERATOR_ACCOUNT" -g "$SHARED_GROUP" -m 0640 "$source_file" "$destination_file"
    fi
    note "installed  $destination_file"
}

make_private() {  # <path>...: local mode: take every access of other accounts away from these paths (if they exist)
    local path tightened=()
    for path in "$@"; do
        if ! [[ -e "$path" && ! -L "$path" ]] || ! path_is_inside_home "$path"; then continue; fi
        # shellcheck disable=SC2012  # only the mode string of this one path is read, never a file name
        if [[ "$(ls -ld "$path" | cut -c5-10)" != "------" ]]; then
            chmod go-rwx "$path"
            tightened+=("$path")
        fi
    done
    if (( ${#tightened[@]} )); then
        note "made readable by you only (other accounts could read them, and they hold your research questions):"
        for path in "${tightened[@]}"; do note "  $path"; done
    fi
}

prepare_local_home() {  # the home and its private parts are yours only, as `paperwatch init` creates them
    if [[ ! -d "$PAPERWATCH_HOME" ]]; then
        mkdir -p "$(dirname "$PAPERWATCH_HOME")"
        mkdir -m 0700 "$PAPERWATCH_HOME"
        note "created    $PAPERWATCH_HOME (readable by you only)"
    fi
    # shellcheck disable=SC2153  # STATE_DIR is set by the settings export sourced above (setup.env)
    make_private "$PAPERWATCH_HOME" "$PAPERWATCH_HOME/config.toml" "$PAPERWATCH_HOME/topics.toml" "$STATE_DIR" \
        "$SOURCE_CACHE_DIR" "$LOCAL_SOURCES_DIR" "$DATABASE_PATH" "$DATABASE_PATH-wal" "$DATABASE_PATH-shm"
}

run_paperwatch() {  # hardened: as the worker account with a shared umask; local: as you
    if [[ "$SETUP_MODE" == hardened ]]; then
        (cd / && sudo -u "$WORKER_ACCOUNT" sh -c 'umask 0007; exec "$@"' paperwatch "$PAPERWATCH_BIN" \
            --home "$PAPERWATCH_HOME" "$@")
    else
        "$PAPERWATCH_BIN" --home "$PAPERWATCH_HOME" "$@"
    fi
}

apply_topics() {  # the database holds the topics: add and edit them to match the installed file (never archives)
    run_paperwatch topic apply "$PAPERWATCH_HOME/topics.toml" | sed 's/^/   /'
}

extractor_image_present() {  # <image id> <runtime>
    [[ -n "$1" ]] || return 1
    if [[ "$SETUP_MODE" == hardened ]]; then
        local collector_uid; collector_uid="$(id -u "$COLLECTOR_ACCOUNT")"
        (cd / && sudo -u "$COLLECTOR_ACCOUNT" -H env -u XDG_CONFIG_HOME -u XDG_DATA_HOME \
            "XDG_RUNTIME_DIR=/run/user/$collector_uid" \
            podman image exists "$1")
    else
        "$2" image inspect "$1" >/dev/null 2>&1
    fi
}

choose_container_runtime() {  # hardened: rootless Podman only; local: Podman, else Docker
    if command -v podman >/dev/null; then echo podman
    elif [[ "$SETUP_MODE" == local ]] && command -v docker >/dev/null; then echo docker
    else return 1
    fi
}

record_extractor_choice() {  # <image written into config.toml, or ""> <runtime written, or "">: for --settings-only
    repo_python -m paperwatch.deployment.settings_file record-extractor-choice "$EXTRACTOR_CHOICE_FILE" \
        --configured-image "$CONFIGURED_EXTRACTOR_IMAGE" --image "$1" --container-runtime "$2"
}

install_settings() {
    install_settings_file "$STAGE_DIR/config.toml" "$PAPERWATCH_HOME/config.toml"
    install_settings_file "$STAGE_DIR/topics.toml" "$PAPERWATCH_HOME/topics.toml"
    if [[ -n "$SEEDS_DIR" ]]; then
        if [[ "$SETUP_MODE" == hardened ]] && ! sudo test -d "$PAPERWATCH_HOME/seeds"; then
            sudo install -d -o "$OPERATOR_ACCOUNT" -g "$SHARED_GROUP" -m 0750 "$PAPERWATCH_HOME/seeds"
        fi
        while IFS= read -r -d '' seed_file; do
            install_settings_file "$seed_file" "$PAPERWATCH_HOME/seeds/$(basename "$seed_file")"
        done < <(find "$SEEDS_DIR" -maxdepth 1 -type f -print0)
    fi
    # shellcheck disable=SC2153  # CREDENTIALS_DESTINATION is set by the settings export sourced above (setup.env)
    local credentials_destination="$CREDENTIALS_DESTINATION"   # [collector] credentials_file of the settings
    if [[ -z "$CREDENTIALS_FILE" ]]; then
        note "skipped    API keys (no credentials file; any installed one is kept)"
    elif [[ "$SETUP_MODE" == local ]]; then
        if cmp -s "$CREDENTIALS_FILE" "$credentials_destination" 2>/dev/null; then
            note "unchanged  $credentials_destination"
        else
            install_private_file "$CREDENTIALS_FILE" "$credentials_destination"
            if path_is_inside_home "$(dirname "$credentials_destination")"; then
                chmod 0700 "$(dirname "$credentials_destination")"
            fi
            note "installed  $credentials_destination (mode 0600)"
        fi
    elif sudo cmp -s "$CREDENTIALS_FILE" "$credentials_destination" 2>/dev/null; then
        note "unchanged  $credentials_destination"
    else
        sudo install -o "$COLLECTOR_ACCOUNT" -g "$COLLECTOR_ACCOUNT" -m 0600 "$CREDENTIALS_FILE" \
            "$credentials_destination"
        note "installed  $credentials_destination (only $COLLECTOR_ACCOUNT can read it)"
    fi
    install_hosted_model_keys
}

install_hosted_model_keys() {  # hardened + hosted opt-in: settings/model-credentials/<file> for the worker alone
    [[ "$SETUP_MODE" == hardened ]] || return 0
    if [[ "$HOSTED_MODEL_API" != 1 ]]; then
        if sudo test -d "$PAPERWATCH_HOME/model-credentials"; then
            note "kept       $PAPERWATCH_HOME/model-credentials (no role runs on a hosted model now; the firewall"
            note "           no longer lets the worker reach it; remove it with: sudo rm -r $PAPERWATCH_HOME/model-credentials)"
        fi
        return 0
    fi
    # The key goes by file name only (never through a process argument or this terminal): `install` copies it.
    sudo install -d -o "$WORKER_ACCOUNT" -g "$WORKER_ACCOUNT" -m 0700 "$HOSTED_KEY_DIR"
    local key_file_name
    for key_file_name in $HOSTED_KEY_FILES; do
        if sudo cmp -s "$HOSTED_KEY_SOURCE_DIR/$key_file_name" "$HOSTED_KEY_DIR/$key_file_name" 2>/dev/null; then
            note "unchanged  $HOSTED_KEY_DIR/$key_file_name"
        else
            sudo install -o "$WORKER_ACCOUNT" -g "$WORKER_ACCOUNT" -m 0600 "$HOSTED_KEY_SOURCE_DIR/$key_file_name" \
                "$HOSTED_KEY_DIR/$key_file_name"
            SETTINGS_CHANGED=1
            note "installed  $HOSTED_KEY_DIR/$key_file_name (only $WORKER_ACCOUNT can read it)"
        fi
    done
}

build_extractor_if_missing() {
    if [[ "$BUILD_EXTRACTOR_IMAGE" != 1 ]]; then
        [[ -n "$CONFIGURED_EXTRACTOR_IMAGE" ]] || warn "no extractor image: only arXiv papers with an HTML version are read in full"
        record_extractor_choice "" ""
        return
    fi
    local runtime
    if ! runtime="$(choose_container_runtime)"; then
        warn "no container runtime (Podman$([[ "$SETUP_MODE" == local ]] && echo ", or Docker")) is installed, so \
there is no PDF extractor: only arXiv papers with an HTML version are read in full. Re-run ./setup.sh once you have \
one."
        record_extractor_choice "" ""
        return
    fi
    local image_id="$CONFIGURED_EXTRACTOR_IMAGE"
    if [[ -z "$image_id" && -f "$SAVED_EXTRACTOR_IMAGE_FILE" ]]; then image_id="$(cat "$SAVED_EXTRACTOR_IMAGE_FILE")"; fi
    if extractor_image_present "$image_id" "$runtime"; then
        note "extractor image ${image_id:0:12}… is present"
    else
        note "building the extractor image (needs the network once, for the Debian base image)"
        local build_account=""; [[ "$SETUP_MODE" == hardened ]] && build_account="$COLLECTOR_ACCOUNT"
        local build_output
        build_output="$(PAPERWATCH_CONTAINER_RUNTIME="$runtime" "$REPOSITORY_DIR/deploy/build_extractor_image.sh" \
            "$build_account" | tee /dev/stderr)"
        image_id="$(grep -oE 'image = "[0-9a-f]{64}"' <<<"$build_output" | tail -n 1 | grep -oE '[0-9a-f]{64}')"
        [[ -n "$image_id" ]] || { echo "could not read the built image id" >&2; exit 1; }
        echo "$image_id" > "$SAVED_EXTRACTOR_IMAGE_FILE"
    fi
    local stage_arguments=() image_override="" runtime_override=""
    if [[ "$runtime" != "$CONFIGURED_CONTAINER_RUNTIME" ]]; then
        note "using $runtime for the extractor (written into the installed config.toml; to keep it in your settings \
file, set [extractor] container_runtime = \"$runtime\")"
        runtime_override="$runtime"
        stage_arguments+=(--container-runtime "$runtime")
    fi
    if [[ "$image_id" != "$CONFIGURED_EXTRACTOR_IMAGE" ]]; then
        note "using extractor image ${image_id:0:12}… (written into the installed config.toml; to pin it in your \
settings file, set [extractor] image = \"$image_id\")"
        image_override="$image_id"
        stage_arguments+=(--extractor-image "$image_id")
    fi
    record_extractor_choice "$image_override" "$runtime_override"   # before staging changes CONFIGURED_*
    if (( ${#stage_arguments[@]} )); then stage_settings "${stage_arguments[@]}" >/dev/null; fi
}

install_screening_model() {
    if [[ "$INSTALL_EMBEDDING_MODEL" != 1 ]]; then
        note "skipped ([setup] install_embedding_model = false, or a non-ONNX embedding backend)"
    elif [[ "$SETUP_MODE" == hardened ]]; then
        # The home belongs to root here: the script downloads as you and places the files with sudo.
        PAPERWATCH_PYTHON="$PAPERWATCH_PYTHON" "$REPOSITORY_DIR/deploy/install_embedding_model.sh" \
            "$PAPERWATCH_HOME" "$EMBEDDING_MODEL_NAME" | sed 's/^/   /'
    else
        run_paperwatch embedder install 2>&1 | sed -e '/^Next: /d' -e 's/^/   /'
    fi
}

systemctl_for_scope() {  # system units with sudo (hardened), user units without (local)
    if [[ "$SETUP_MODE" == hardened ]]; then sudo systemctl "$@"; else systemctl --user "$@"; fi
}

apply_daily_schedule() {
    local unit_dir="$SYSTEM_UNIT_DIR" scope=system
    [[ "$SETUP_MODE" == local ]] && unit_dir="$USER_UNIT_DIR" && scope=user
    if ! command -v systemctl >/dev/null; then
        if [[ "$DAILY_SCHEDULE" == 1 ]]; then
            warn "[setup] daily_schedule needs systemd (Linux), which this system does not have; no schedule was \
installed"
        else
            note "daily schedule off (and this system has no systemd)"
        fi
        return 0
    fi
    if [[ "$DAILY_SCHEDULE" == 1 ]]; then
        local render_dir; render_dir="$(mktemp -d)"
        local render_command=("$PAPERWATCH_PYTHON" -m paperwatch.deployment.daily_schedule daily \
            --home "$PAPERWATCH_HOME" --unit-dir "$render_dir" --scope "$scope" --paperwatch-executable "$PAPERWATCH_BIN")
        if [[ "$scope" == system ]]; then
            # Rendering reads <home>/config.toml, which your account may not read yet (a new group membership
            # needs a new login), so the system units are rendered through sudo like the rest of this mode.
            sudo "${render_command[@]}" --collector-uid "$(id -u "$COLLECTOR_ACCOUNT")" >/dev/null
            systemd-analyze verify "$render_dir"/*.service "$render_dir"/*.timer
            sudo install -m 0644 "$render_dir"/* "$unit_dir/"
        else
            "${render_command[@]}" >/dev/null
            mkdir -p "$unit_dir"; install -m 0644 "$render_dir"/* "$unit_dir/"
        fi
        rm -rf "$render_dir"
        systemctl_for_scope daemon-reload
        systemctl_for_scope enable --now "${DAILY_TIMERS[@]}" >/dev/null
        systemctl_for_scope enable paperwatch-worker.service >/dev/null
        if [[ "$SETTINGS_CHANGED" == 1 ]]; then
            systemctl_for_scope restart paperwatch-worker.service   # pick up the new settings (a job resumes)
        else
            systemctl_for_scope start paperwatch-worker.service
        fi
        SCHEDULE_INSTALLED=1
        note "daily schedule on: collect at the [schedule] collect_times, report at the [report] publish_time"
        systemctl_for_scope list-timers --no-pager "${DAILY_TIMERS[@]}" | sed 's/^/   /'
        if [[ "$scope" == user ]] && [[ "$(loginctl show-user "$OPERATOR_ACCOUNT" -p Linger --value 2>/dev/null)" != yes ]]; then
            warn "your user services stop when you log out; to keep them running: loginctl enable-linger"
        fi
    else
        local installed=()
        for unit_name in "${DAILY_UNITS[@]}"; do [[ -f "$unit_dir/$unit_name" ]] && installed+=("$unit_name"); done
        if (( ${#installed[@]} )); then
            systemctl_for_scope disable --now "${installed[@]}" >/dev/null 2>&1 || true
            if [[ "$scope" == system ]]; then sudo rm -f "${installed[@]/#/$unit_dir/}"; else rm -f "${installed[@]/#/$unit_dir/}"; fi
            systemctl_for_scope daemon-reload
            note "daily schedule removed (${#installed[@]} unit(s)); nothing runs on its own now"
        else
            note "daily schedule off ([setup] daily_schedule = false)"
        fi
    fi
}

apply_monitor_service() {
    local unit_path="$USER_UNIT_DIR/$MONITOR_UNIT"
    local by_hand="$PAPERWATCH_BIN --home $PAPERWATCH_HOME dashboard"
    if ! command -v systemctl >/dev/null; then
        if [[ "$MONITOR_SERVICE" == 1 ]]; then
            warn "[setup] monitor_service needs systemd (Linux); run the dashboard by hand instead: $by_hand"
        else
            note "dashboard service off (run it by hand: $by_hand)"
        fi
        return 0
    fi
    if [[ "$MONITOR_SERVICE" == 1 ]]; then
        if [[ "$SETUP_MODE" == hardened ]] && ! operator_has_shared_group; then
            # Your user services run with the groups of your login: the dashboard could not read the home yet.
            warn "the dashboard service was not started: your account gets the $SHARED_GROUP group only at its next \
login. Log out of every session and in again, then run ./setup.sh --settings-only"
            return 0
        fi
        local render_dir; render_dir="$(mktemp -d)"
        "$PAPERWATCH_PYTHON" -m paperwatch.deployment.daily_schedule monitor --home "$PAPERWATCH_HOME" \
            --unit-dir "$render_dir" --scope user --paperwatch-executable "$PAPERWATCH_BIN" \
            --port "$MONITOR_PORT" --listen-address "$MONITOR_LISTEN_ADDRESS" >/dev/null
        mkdir -p "$USER_UNIT_DIR"
        install -m 0644 "$render_dir/$MONITOR_UNIT" "$unit_path"
        rm -rf "$render_dir"
        systemctl --user daemon-reload
        systemctl --user enable "$MONITOR_UNIT" >/dev/null
        systemctl --user restart "$MONITOR_UNIT"
        DASHBOARD_SERVICE_RUNNING=1
        note "dashboard running: http://$MONITOR_LISTEN_ADDRESS:$MONITOR_PORT/"
    elif [[ -f "$unit_path" ]]; then
        systemctl --user disable --now "$MONITOR_UNIT" >/dev/null 2>&1 || true
        rm -f "$unit_path"; systemctl --user daemon-reload
        note "dashboard service removed (run it by hand: $by_hand)"
    else
        note "dashboard service off (run it by hand: $by_hand)"
    fi
}

print_summary() {
    local command="$PAPERWATCH_BIN --home $PAPERWATCH_HOME"
    echo
    echo "paperwatch is set up in $PAPERWATCH_HOME ($SETUP_MODE mode, topics: ${TOPIC_IDS:-none})."
    echo "  status        $command status"
    if [[ "$SETUP_MODE" == local ]]; then
        echo "  try it once   $command run --once   (collect, read the queue, write today's report)"
        if [[ $SCHEDULE_INSTALLED == 1 ]]; then
            echo "  schedule      systemd user timers run collect, work and report every day"
            echo "                (systemctl --user list-timers 'paperwatch-*')"
        elif [[ $DASHBOARD_SERVICE_RUNNING == 1 ]]; then
            echo "  keep running  $command run   (the daily schedule; the dashboard is your user service)"
        else
            echo "  keep running  $command run --dashboard   (the daily schedule, and the dashboard page)"
        fi
        echo "  run by hand   $command collect | work | report"
    elif [[ $SCHEDULE_INSTALLED == 1 ]]; then
        echo "  schedule      systemd timers run collect, work and report every day as the service accounts"
        echo "                (systemctl list-timers 'paperwatch-*'); collect now: sudo systemctl start paperwatch-collect.service"
    else
        echo "  schedule      none: nothing runs on its own. Set [setup] daily_schedule = true and run ./setup.sh"
        echo "                again; the service accounts then collect, read and report every day."
    fi
    if [[ $DASHBOARD_SERVICE_RUNNING == 1 ]]; then
        echo "  dashboard     http://$MONITOR_LISTEN_ADDRESS:$MONITOR_PORT/ (your user service)"
    elif [[ "$SETUP_MODE" == hardened || $SCHEDULE_INSTALLED == 1 ]]; then
        echo "  dashboard     $command dashboard   (http://127.0.0.1:$MONITOR_PORT)"
    fi
    echo "  reports       $DAILY_REPORTS_DIR/"
    if [[ "$SETUP_MODE" == hardened ]] && ! operator_has_shared_group; then
        echo "Your account joined $SHARED_GROUP during this run: log out of every session and in again before you run"
        echo "status or the dashboard (until then they cannot read $PAPERWATCH_HOME)."
    fi
    echo "After editing settings/paperwatch.toml:  ./setup.sh --settings-only   (or ./setup.sh for everything)"
}

# ---- the steps ----------------------------------------------------------------------------------------------------
if [[ $SETTINGS_ONLY == 1 ]]; then
    home_has_config || { echo "$PAPERWATCH_HOME is not set up yet; run ./setup.sh first" >&2; exit 1; }
    step "settings -> $PAPERWATCH_HOME"; install_settings
    step "topics"; apply_topics
    step "schedule"; apply_daily_schedule
    step "dashboard service"; apply_monitor_service
    echo; echo "Settings applied. Check them with: $PAPERWATCH_BIN --home $PAPERWATCH_HOME doctor"
    exit 0
fi

if [[ "$SETUP_MODE" == hardened ]]; then
    step "2. application -> $INSTALL_DIR (read-only)"
    sudo env "PATH=$PATH" "PAPERWATCH_EXTRAS=$INSTALL_EXTRAS" "$REPOSITORY_DIR/deploy/install_application.sh"

    step "3. home, service accounts, permissions"
    if ! home_has_config; then
        sudo install -d -m 0750 "$PAPERWATCH_HOME"
        sudo install -o "$OPERATOR_ACCOUNT" -m 0640 "$STAGE_DIR/config.toml" "$PAPERWATCH_HOME/config.toml"
        sudo install -o "$OPERATOR_ACCOUNT" -m 0640 "$STAGE_DIR/topics.toml" "$PAPERWATCH_HOME/topics.toml"
    fi
    sudo env PAPERWATCH_CALLED_BY_SETUP=1 "$REPOSITORY_DIR/deploy/setup_service_accounts.sh" "$PAPERWATCH_HOME" \
        "$OPERATOR_ACCOUNT" | sed 's/^/   /'
    if operator_has_shared_group; then
        note "accounts $COLLECTOR_ACCOUNT and $WORKER_ACCOUNT, group $SHARED_GROUP (you are a member)"
    else
        note "accounts $COLLECTOR_ACCOUNT and $WORKER_ACCOUNT, group $SHARED_GROUP: your account is a member from its"
        note "next login on; this run goes on through sudo where it needs the group"
    fi
else
    step "2. home $PAPERWATCH_HOME (local mode: everything runs as you)"
    prepare_local_home
fi

step "4. PDF extractor"
build_extractor_if_missing

step "5. settings -> $PAPERWATCH_HOME"
install_settings

step "6. database"
run_paperwatch init | sed -e '/^Just looking? /,$d' -e '/^Next: /,$d' -e '/^$/d' -e '/home ready at/d' -e 's/^/   /'
if [[ "$SETUP_MODE" == hardened ]]; then
    # init creates a new database readable by the worker only: give the collector and you the group's access.
    sudo "$REPOSITORY_DIR/deploy/setup_service_accounts.sh" --permissions-only "$PAPERWATCH_HOME" | sed 's/^/   /'
fi
step "6b. topics"; apply_topics

step "7. screening model"
install_screening_model

if [[ "$SETUP_MODE" == hardened ]]; then
    step "8. firewall (nftables egress rules, dashboard port)"
    egress_arguments=()
    for model_endpoint in $WORKER_MODEL_ENDPOINTS; do egress_arguments+=(--model-endpoint "$model_endpoint"); done
    if [[ -n "$MODEL_SERVER_ACCOUNT" ]]; then egress_arguments+=(--with-model-account "$MODEL_SERVER_ACCOUNT"); fi
    if [[ "$HOSTED_MODEL_API" == 1 ]]; then egress_arguments+=(--allow-hosted-model-api); fi
    egress_arguments+=(--dashboard-port "$MONITOR_PORT" --dashboard-account "$OPERATOR_ACCOUNT")
    sudo env PAPERWATCH_CALLED_BY_SETUP=1 "$REPOSITORY_DIR/deploy/apply_egress_rules.sh" "${egress_arguments[@]}" \
        | sed 's/^/   /'
    echo "$HOSTED_MODEL_API" > "$HOSTED_MODEL_API_FILE"
    step "9. verify"
    sudo "$REPOSITORY_DIR/deploy/check_access_as_service_accounts.sh" "$PAPERWATCH_HOME" \
        || { echo "access-check FAILED: see above. Nothing was scheduled." >&2; exit 1; }
else
    step "9. verify"
fi
run_paperwatch doctor || warn "doctor reported a FAIL above (e.g. the model server is not running); fix it and \
re-run, or check later with: $PAPERWATCH_BIN --home $PAPERWATCH_HOME doctor"

step "10. schedule"; apply_daily_schedule
step "11. dashboard service"; apply_monitor_service

print_summary
