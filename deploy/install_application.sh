#!/usr/bin/env bash
# Install paperwatch read-only under /opt/paperwatch. Run with sudo from anywhere in the repository.
#
# Usage: sudo env "PATH=$PATH" [PAPERWATCH_EXTRAS=anthropic] deploy/install_application.sh
#
# PAPERWATCH_EXTRAS names optional dependency groups of pyproject.toml to install as well (space-separated);
# ./setup.sh passes "anthropic" (the hosted model backend's SDK) when the settings opt in to a hosted model. They
# come from uv.lock like everything else: when the lock does not pin a group, the script stops before it changes
# anything and says to run `uv lock` (which needs the network) and then ./setup.sh again.
#
# The installed package directory is root-owned and not writable by any service account, so neither the code nor
# the read-only provider rules (paperwatch/providers/provider_rules.toml) can be changed by the services.
# Dependencies are installed once, here, with the exact versions and hashes from uv.lock. Nothing is downloaded at
# run time. Rerun this script after pulling new code.
#
# The paperwatch wheel itself is built from this checkout by its build backend (hatchling, [build-system] in
# pyproject.toml). uv.lock does not pin build requirements, so pip fetches hatchling and its dependencies from the
# package index for that build, at their latest versions and WITHOUT a hash check. That is the one unpinned download.
#
# Python: a system interpreter of version 3.12 or newer with its venv module (the services run it, so it must not live
# in anyone's home). The script takes python3 if it is new enough, else python3.14, python3.13 or python3.12 from
# /usr/bin or /usr/local/bin; PAPERWATCH_PYTHON=/path/to/python3.x names one explicitly.
# The dependencies in uv.lock exist as wheels for CPython 3.12 to 3.14 on Linux x86-64 and arm64 with glibc 2.28 or
# newer (onnxruntime has no other Linux wheel and no source package).
#
# Order: a download whose sha256 does not match (most likely a large wheel cut off in transit) must not leave
# /opt/paperwatch without a working paperwatch, so
#   1. download every pinned wheel into a temporary directory, hash-checked, retrying the whole download a few times;
#   2. build the paperwatch wheel there too;
#   3. only then rebuild the venv in /opt, offline (--no-index), from those verified local files.
# A failed download therefore leaves the installed application exactly as it was.
set -euo pipefail
# The service accounts must be able to read what this installs. sudo keeps a stricter umask of the caller (077 on some
# servers), which would leave /opt/paperwatch readable by root only.
umask 022

[[ $EUID -eq 0 ]] || { echo "run with sudo (keep your PATH so uv is found: sudo env \"PATH=\$PATH\" $0)" >&2; exit 1; }
INSTALL_DIR="${PAPERWATCH_INSTALL_DIR:-/opt/paperwatch}"
REPOSITORY_DIR="$(cd "$(dirname "$0")/.." && pwd)"
UV_BIN="${UV:-$(command -v uv || true)}"
[[ -n "$UV_BIN" ]] || { echo "uv not found; pass UV=/path/to/uv" >&2; exit 1; }
DOWNLOAD_ATTEMPTS=3

python_is_usable() {  # <interpreter>: 3.12 or newer, with venv and ensurepip (Debian/Ubuntu: package python3.X-venv)
    [[ -x "$1" ]] && "$1" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 12))' 2>/dev/null
}
if [[ -n "${PAPERWATCH_PYTHON:-}" ]]; then
    PYTHON_BIN="$PAPERWATCH_PYTHON"
    python_is_usable "$PYTHON_BIN" || {
        echo "PAPERWATCH_PYTHON=$PYTHON_BIN is not a Python 3.12+ with its venv module" >&2; exit 1; }
else
    PYTHON_BIN=""
    for candidate in /usr/bin/python3 /usr/local/bin/python3 /usr/bin/python3.14 /usr/bin/python3.13 \
            /usr/bin/python3.12 /usr/local/bin/python3.14 /usr/local/bin/python3.13 /usr/local/bin/python3.12; do
        if python_is_usable "$candidate"; then PYTHON_BIN="$candidate"; break; fi
    done
    if [[ -z "$PYTHON_BIN" ]]; then
        cat >&2 <<MESSAGE
paperwatch needs a system Python 3.12 or newer with its venv module, and none was found in /usr/bin or
/usr/local/bin ($(/usr/bin/python3 --version 2>&1 || echo "no /usr/bin/python3")). Install one, for example
  Debian 13 / Ubuntu 24.04 and newer:  sudo apt install python3 python3-venv
  older releases:                      a python3.12 (or newer) package and its -venv package from the distribution
                                       or a backport you trust
or name one: sudo env "PATH=\$PATH" PAPERWATCH_PYTHON=/usr/bin/python3.12 $0
$INSTALL_DIR was NOT changed.
MESSAGE
        exit 1
    fi
fi
echo "using $PYTHON_BIN ($("$PYTHON_BIN" --version 2>&1))"

# Optional dependency groups: each must be pinned by uv.lock (read, not resolved) before anything changes.
EXPORT_EXTRAS=()
for EXTRA in ${PAPERWATCH_EXTRAS:-}; do
    [[ "$EXTRA" =~ ^[a-z0-9][a-z0-9-]{0,31}$ ]] || { echo "PAPERWATCH_EXTRAS: '$EXTRA' is not a group name" >&2; exit 2; }
    if ! "$PYTHON_BIN" -I "$REPOSITORY_DIR/deploy/lock_file_has_extra.py" "$REPOSITORY_DIR/uv.lock" "$EXTRA"; then
        cat >&2 <<MESSAGE
$REPOSITORY_DIR/uv.lock does not pin the optional '$EXTRA' dependencies, and this script installs only what
uv.lock pins. Run \`uv lock\` in $REPOSITORY_DIR (it needs the network), then ./setup.sh again.
$INSTALL_DIR was NOT changed.
MESSAGE
        exit 1
    fi
    EXPORT_EXTRAS+=(--extra "$EXTRA")
    echo "with the optional '$EXTRA' dependencies (pinned by uv.lock)"
done

BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT
WHEEL_DIR="$BUILD_DIR/wheels"

# Pinned, hash-checked dependency list from the lock file (no dev dependencies, not the project itself; the
# optional groups named above).
"$UV_BIN" export --project "$REPOSITORY_DIR" --frozen --no-dev --no-emit-project --format requirements-txt \
    ${EXPORT_EXTRAS[@]+"${EXPORT_EXTRAS[@]}"} --output-file "$BUILD_DIR/requirements.txt" >/dev/null

# A throwaway venv with the same interpreter does the downloading and the build, so /opt is untouched until both
# succeed. PIP_CONFIG_FILE=/dev/null: no pip configuration of the root account can redirect the downloads.
"$PYTHON_BIN" -m venv "$BUILD_DIR/download-venv"
DOWNLOAD_PIP=(env PIP_CONFIG_FILE=/dev/null "$BUILD_DIR/download-venv/bin/pip")

echo "downloading the pinned dependencies (hash-checked)"
for attempt in $(seq 1 "$DOWNLOAD_ATTEMPTS"); do
    rm -rf "$WHEEL_DIR"
    if "${DOWNLOAD_PIP[@]}" download --quiet --no-cache-dir --require-hashes --only-binary=:all: \
            --retries 5 --timeout 60 --dest "$WHEEL_DIR" -r "$BUILD_DIR/requirements.txt"; then
        break
    fi
    if [[ $attempt -eq $DOWNLOAD_ATTEMPTS ]]; then
        echo "the dependency download failed $DOWNLOAD_ATTEMPTS times; $INSTALL_DIR was NOT changed." >&2
        echo "A repeated hash mismatch for the same file means it is not the file uv.lock pinned: check the" >&2
        echo "network (proxy, captive portal) before trusting it." >&2
        exit 1
    fi
    echo "download attempt $attempt failed (see above); retrying in 15 s" >&2
    sleep 15
done
echo "building the paperwatch wheel (pip fetches the build backend from the package index, not hash-checked)"
"${DOWNLOAD_PIP[@]}" wheel --quiet --no-cache-dir --no-deps --wheel-dir "$WHEEL_DIR" "$REPOSITORY_DIR"

echo "installing into $INSTALL_DIR from the verified local files (offline)"
"$PYTHON_BIN" -m venv --clear "$INSTALL_DIR/venv"
INSTALL_PIP=(env PIP_CONFIG_FILE=/dev/null "$INSTALL_DIR/venv/bin/pip")
"${INSTALL_PIP[@]}" install --quiet --no-cache-dir --no-index --find-links "$WHEEL_DIR" --require-hashes \
    -r "$BUILD_DIR/requirements.txt"
"${INSTALL_PIP[@]}" install --quiet --no-cache-dir --no-index --no-deps "$WHEEL_DIR"/paperwatch-*.whl

chown -R root:root "$INSTALL_DIR"
chmod -R a+rX,go-w "$INSTALL_DIR"  # a+rX: also files whose mode came from a private checkout
ln -sf "$INSTALL_DIR/venv/bin/paperwatch" /usr/local/bin/paperwatch

RULES_FILE="$("$INSTALL_DIR/venv/bin/python" -c \
    'from paperwatch.providers.provider_rules import packaged_provider_rules_path as p; print(p())')"
echo "installed paperwatch to $INSTALL_DIR (read-only); provider rules: $RULES_FILE"
echo "command: /usr/local/bin/paperwatch"
