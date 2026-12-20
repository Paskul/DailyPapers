#!/usr/bin/env bash
# Render, check, install, and load the paperwatch nftables egress rules. Run with sudo.
#
# Usage: sudo deploy/apply_egress_rules.sh [--model-endpoint 127.0.0.1:8080 ...] [--model-port 8080]
#                                          [--with-model-account ACCOUNT] [--allow-hosted-model-api]
#                                          [--dashboard-port 8765 --dashboard-account OPERATOR]
#
# --model-endpoint ADDRESS:PORT names a local model server the worker account may reach (a loopback address and a
# port; repeat it per address, see deploy/render_egress_rules.sh). --model-port N is short for
# --model-endpoint 127.0.0.1:N. Without either: 127.0.0.1:8080. ./setup.sh passes every local model of the settings.
#
# --dashboard-port with --dashboard-account lets only that account (and root, for `tailscale serve`) connect to the
# dashboard port on this machine (paperwatch-dashboard-ingress.nft). ./setup.sh (mode "hardened") passes the
# operator account and [setup] dashboard_port: a dashboard behind `tailscale serve` trusts the login header of every
# loopback connection, so no other local account may open one.
#
# --allow-hosted-model-api lets the worker account resolve names through the local stub resolver (127.0.0.53, port 53)
# and reach the Anthropic API's published addresses over HTTPS (port 443). ./setup.sh passes it only when the
# settings opt in: [privacy] allow_hosted_models = true and a role routed to a hosted model. It weakens the default
# rule (worker: local model only), so it is off unless given; run the script again without it to return to the
# default. The collector's rules do not change (it still cannot reach the API: it may reach public addresses over
# HTTPS, but its in-process egress guard admits only the paper providers).
#
# The service accounts must exist first (deploy/setup_service_accounts.sh): nft resolves account names at load time.
# Rules are installed to /etc/paperwatch/nftables/, loaded immediately, and kept across reboots by the dedicated
# paperwatch-egress.service. Do NOT use the stock nftables.service for this: its /etc/nftables.conf starts with
# `flush ruleset`, which would also wipe UFW's or Docker's rules.
set -euo pipefail

MODEL_ENDPOINT_ARGUMENTS=()
MODEL_ACCOUNT=""
ALLOW_HOSTED_MODEL_API=0
DASHBOARD_PORT=""
DASHBOARD_ACCOUNT=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-endpoint) MODEL_ENDPOINT_ARGUMENTS+=(--model-endpoint "$2"); shift 2 ;;
        --model-port) [[ "$2" =~ ^[0-9]{1,5}$ ]] || { echo "--model-port must be a number" >&2; exit 2; }
                      MODEL_ENDPOINT_ARGUMENTS+=(--model-endpoint "127.0.0.1:$2"); shift 2 ;;
        --with-model-account) MODEL_ACCOUNT="$2"; shift 2 ;;
        --allow-hosted-model-api) ALLOW_HOSTED_MODEL_API=1; shift ;;
        --dashboard-port) DASHBOARD_PORT="$2"; shift 2 ;;
        --dashboard-account) DASHBOARD_ACCOUNT="$2"; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
[[ -z "$DASHBOARD_PORT" || "$DASHBOARD_PORT" =~ ^[0-9]{1,5}$ ]] || { echo "--dashboard-port must be a number" >&2; exit 2; }
if { [[ -n "$DASHBOARD_PORT" ]] && [[ -z "$DASHBOARD_ACCOUNT" ]]; } || { [[ -z "$DASHBOARD_PORT" ]] && [[ -n "$DASHBOARD_ACCOUNT" ]]; }; then
    echo "give --dashboard-port and --dashboard-account together" >&2; exit 2
fi
ACCOUNT_NAME_PATTERN='^[A-Za-z_][A-Za-z0-9_.-]{0,31}$'  # also keeps the name safe inside sed and the nft rule
[[ -z "$DASHBOARD_ACCOUNT" || "$DASHBOARD_ACCOUNT" =~ $ACCOUNT_NAME_PATTERN ]] || {
    echo "--dashboard-account must be an account name" >&2; exit 2; }
[[ -z "$MODEL_ACCOUNT" || "$MODEL_ACCOUNT" =~ $ACCOUNT_NAME_PATTERN ]] || {
    echo "--with-model-account must be an account name" >&2; exit 2; }
for ACCOUNT in paperwatch-worker paperwatch-collector ${MODEL_ACCOUNT} ${DASHBOARD_ACCOUNT}; do
    id -u "$ACCOUNT" >/dev/null 2>&1 || { echo "account $ACCOUNT does not exist; run setup_service_accounts.sh" >&2; exit 1; }
done

SOURCE_DIR="$(cd "$(dirname "$0")/nftables" && pwd)"
INSTALL_DIR=/etc/paperwatch/nftables
install -d -m 0755 "$INSTALL_DIR"

RENDER_ARGUMENTS=(${MODEL_ENDPOINT_ARGUMENTS[@]+"${MODEL_ENDPOINT_ARGUMENTS[@]}"})
if [[ "$ALLOW_HOSTED_MODEL_API" -eq 1 ]]; then
    RENDER_ARGUMENTS+=(--allow-hosted-model-api)
    if [[ -z "${PAPERWATCH_CALLED_BY_SETUP:-}" ]]; then  # ./setup.sh has said it already
        echo "WARNING: the worker account may reach the Anthropic API over HTTPS (prompts and paper text can leave this machine)" >&2
    fi
fi
# Render completely before replacing the installed file, so a rejected argument leaves the installed rules as they are.
RENDERED_RULES="$("$(dirname "$0")/render_egress_rules.sh" ${RENDER_ARGUMENTS[@]+"${RENDER_ARGUMENTS[@]}"})"
printf '%s\n' "$RENDERED_RULES" > "$INSTALL_DIR/paperwatch-egress.nft"
RULE_FILES=("$INSTALL_DIR/paperwatch-egress.nft")
if [[ -n "$MODEL_ACCOUNT" ]]; then
    sed "s/@MODEL_ACCOUNT@/${MODEL_ACCOUNT}/g" "$SOURCE_DIR/paperwatch-model-egress.nft" \
        > "$INSTALL_DIR/paperwatch-model-egress.nft"
    RULE_FILES+=("$INSTALL_DIR/paperwatch-model-egress.nft")
else
    rm -f "$INSTALL_DIR/paperwatch-model-egress.nft"
    nft list table inet paperwatch_model_egress >/dev/null 2>&1 && nft delete table inet paperwatch_model_egress
fi
if [[ -n "$DASHBOARD_PORT" ]]; then
    sed -e "s/@DASHBOARD_PORT@/${DASHBOARD_PORT}/g" -e "s/@DASHBOARD_ACCOUNT@/${DASHBOARD_ACCOUNT}/g" \
        "$SOURCE_DIR/paperwatch-dashboard-ingress.nft" > "$INSTALL_DIR/paperwatch-dashboard-ingress.nft"
    RULE_FILES+=("$INSTALL_DIR/paperwatch-dashboard-ingress.nft")
else
    rm -f "$INSTALL_DIR/paperwatch-dashboard-ingress.nft"
    nft list table inet paperwatch_dashboard_ingress >/dev/null 2>&1 && nft delete table inet paperwatch_dashboard_ingress
fi
chmod 0644 "${RULE_FILES[@]}"

for RULE_FILE in "${RULE_FILES[@]}"; do
    nft --check --file "$RULE_FILE"
    nft --file "$RULE_FILE"
    echo "loaded $RULE_FILE"
done

# Persistence: a oneshot unit that loads only our files at boot (never flushes other rule sets).
install -m 0644 "$(cd "$(dirname "$0")/systemd" && pwd)/paperwatch-egress.service" \
    /etc/systemd/system/paperwatch-egress.service
systemctl daemon-reload
systemctl enable paperwatch-egress.service
systemctl restart paperwatch-egress.service
echo "paperwatch-egress.service enabled: the rules are reloaded at every boot"

cat <<EOF

Verify from the service accounts:
  sudo deploy/check_access_as_service_accounts.sh <paperwatch home>
EOF
