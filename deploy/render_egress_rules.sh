#!/usr/bin/env bash
# Render the paperwatch nftables egress rules (deploy/nftables/paperwatch-egress.nft) to standard output.
# Needs no root and changes nothing: deploy/apply_egress_rules.sh installs and loads what this prints.
#
# Usage: deploy/render_egress_rules.sh [--model-endpoint ADDRESS:PORT ...] [--allow-hosted-model-api]
#
#   --model-endpoint ADDRESS:PORT   a local model server the worker account may connect to: an IPv4 loopback
#                                   address or [::1], and a TCP port (127.0.0.1:8080, [::1]:8080). Give one per
#                                   address; ./setup.sh passes every local model of the settings. Without any:
#                                   127.0.0.1:8080. Nothing but loopback is accepted: the worker never leaves the
#                                   machine through these rules.
#   --allow-hosted-model-api        un-comment the #HOSTED# lines (see deploy/apply_egress_rules.sh).
set -euo pipefail

TEMPLATE_FILE="$(cd "$(dirname "$0")/nftables" && pwd)/paperwatch-egress.nft"
MODEL_ENDPOINTS=()
ALLOW_HOSTED_MODEL_API=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-endpoint) [[ $# -ge 2 ]] || { echo "--model-endpoint needs ADDRESS:PORT" >&2; exit 2; }
                          MODEL_ENDPOINTS+=("$2"); shift 2 ;;
        --allow-hosted-model-api) ALLOW_HOSTED_MODEL_API=1; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
if [[ ${#MODEL_ENDPOINTS[@]} -eq 0 ]]; then MODEL_ENDPOINTS=(127.0.0.1:8080); fi

IPV4_LOOPBACK_ENDPOINT='^127\.([0-9]{1,3})\.([0-9]{1,3})\.([0-9]{1,3}):([0-9]{1,5})$'
IPV6_LOOPBACK_ENDPOINT='^\[::1\]:([0-9]{1,5})$'
MODEL_RULES=""
for endpoint in "${MODEL_ENDPOINTS[@]}"; do
    if [[ "$endpoint" =~ $IPV4_LOOPBACK_ENDPOINT ]]; then
        for octet in "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}" "${BASH_REMATCH[3]}"; do
            (( 10#$octet <= 255 )) || { echo "--model-endpoint $endpoint: not an IPv4 address" >&2; exit 2; }
        done
        family=ip; port="${BASH_REMATCH[4]}"
        address="127.$((10#${BASH_REMATCH[1]})).$((10#${BASH_REMATCH[2]})).$((10#${BASH_REMATCH[3]}))"
    elif [[ "$endpoint" =~ $IPV6_LOOPBACK_ENDPOINT ]]; then
        family=ip6; address="::1"; port="${BASH_REMATCH[1]}"
    else
        echo "--model-endpoint $endpoint: give a loopback address and port (127.0.0.1:8080 or [::1]:8080)" >&2
        exit 2
    fi
    (( 10#$port >= 1 && 10#$port <= 65535 )) || { echo "--model-endpoint $endpoint: port must be 1..65535" >&2; exit 2; }
    MODEL_RULES+="        meta skuid \"paperwatch-worker\" $family daddr $address tcp dport $((10#$port)) accept"$'\n'
done

HOSTED_RULES_EDIT='s/^\([[:space:]]*\)#HOSTED# /\1#HOSTED# /'  # default: the hosted-API lines stay comments
if [[ "$ALLOW_HOSTED_MODEL_API" -eq 1 ]]; then HOSTED_RULES_EDIT='s/^\([[:space:]]*\)#HOSTED# /\1/'; fi

RENDERED="$(MODEL_RULES="${MODEL_RULES%$'\n'}" awk '
    /^[[:space:]]*#MODEL_ENDPOINT_RULES#[[:space:]]*$/ { print ENVIRON["MODEL_RULES"]; replaced = 1; next }
    { print }
    END { if (!replaced) exit 3 }
' "$TEMPLATE_FILE" | sed -e "$HOSTED_RULES_EDIT")" || {
    echo "$TEMPLATE_FILE has no #MODEL_ENDPOINT_RULES# line; nothing rendered" >&2; exit 1; }
printf '%s\n' "$RENDERED"
