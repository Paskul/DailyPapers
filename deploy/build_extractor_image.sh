#!/usr/bin/env bash
# Build the pinned text-extractor image and load it into the collector account's rootless image store.
#
# Usage: deploy/build_extractor_image.sh [collector account]      (run as your normal user, NOT with sudo)
#        An empty account ("") keeps the image in your own store only (the `local` setup mode). ./setup.sh runs this.
#        PAPERWATCH_CONTAINER_RUNTIME=docker builds with Docker instead of Podman (local mode only: the collector
#        account of the hardened mode uses rootless Podman).
#
# Needs the network once, for the Debian base image and packages. PAPERWATCH_EXTRACTOR_BASE_IMAGE (name:tag) may
# name another registry's copy of the same official image (CI uses public.ecr.aws/docker/library/debian:bookworm-slim).
# The collector itself never downloads images: it runs `podman run --pull=never` with the image id printed at the end,
# which you put in config.toml:
#     [extractor]
#     image = "<printed 64-hex image id>"
# The image id is the sha256 of the image configuration, so it pins the exact parser build, and it survives the
# `podman save | podman load` transfer into the collector's storage.
set -euo pipefail

COLLECTOR_ACCOUNT="${1-paperwatch-collector}"
CONTAINER_RUNTIME="${PAPERWATCH_CONTAINER_RUNTIME:-podman}"
BUILD_TAG=localhost/paperwatch-extractor:build
BASE_IMAGE_NAME="${PAPERWATCH_EXTRACTOR_BASE_IMAGE:-docker.io/library/debian:bookworm-slim}"
BASE_IMAGE_REPOSITORY="${BASE_IMAGE_NAME%:*}"  # without the tag: the build pins the pulled digest
[[ $EUID -ne 0 ]] || { echo "run as your normal user; the script calls sudo only for the load step" >&2; exit 1; }
case "$CONTAINER_RUNTIME" in
    podman) ;;
    docker) [[ -z "$COLLECTOR_ACCOUNT" ]] || { echo "Docker is for the local mode only (pass \"\" as the account)" >&2; exit 1; } ;;
    *) echo "PAPERWATCH_CONTAINER_RUNTIME must be podman or docker, not $CONTAINER_RUNTIME" >&2; exit 1 ;;
esac
command -v "$CONTAINER_RUNTIME" >/dev/null || { echo "$CONTAINER_RUNTIME is not installed" >&2; exit 1; }

cd "$(dirname "$0")/extractor"
"$CONTAINER_RUNTIME" pull "$BASE_IMAGE_NAME"
if [[ "$CONTAINER_RUNTIME" == docker ]]; then
    BASE_IMAGE_DIGEST="$(docker image inspect --format '{{index .RepoDigests 0}}' "$BASE_IMAGE_NAME")"
    BASE_IMAGE_DIGEST="${BASE_IMAGE_DIGEST#*@}"
    docker build --pull=false --build-arg "BASE_IMAGE=${BASE_IMAGE_REPOSITORY}@${BASE_IMAGE_DIGEST}" \
        --tag "$BUILD_TAG" --file Containerfile .
else
    BASE_IMAGE_DIGEST="$(podman image inspect --format '{{.Digest}}' "$BASE_IMAGE_NAME")"
    podman build --pull=never --build-arg "BASE_IMAGE=${BASE_IMAGE_REPOSITORY}@${BASE_IMAGE_DIGEST}" \
        --tag "$BUILD_TAG" .
fi
IMAGE_ID="$("$CONTAINER_RUNTIME" image inspect --format '{{.Id}}' "$BUILD_TAG")"
IMAGE_ID="${IMAGE_ID#sha256:}"   # Docker prints the id with its algorithm
echo "built $BUILD_TAG = $IMAGE_ID (base ${BASE_IMAGE_REPOSITORY}@${BASE_IMAGE_DIGEST})"
"$CONTAINER_RUNTIME" run --rm --pull=never --network=none --read-only --entrypoint cat "$IMAGE_ID" \
    /opt/paperwatch-extractor/PACKAGE_VERSIONS

if [[ -z "$COLLECTOR_ACCOUNT" ]]; then
    echo "image kept in your own store (local mode)"
elif id -u "$COLLECTOR_ACCOUNT" >/dev/null 2>&1; then
    ARCHIVE_DIR="$(mktemp -d)"
    trap 'rm -rf "$ARCHIVE_DIR"' EXIT
    chmod 0755 "$ARCHIVE_DIR"
    podman save --format oci-archive --output "$ARCHIVE_DIR/extractor.tar" "$BUILD_TAG"
    chmod 0644 "$ARCHIVE_DIR/extractor.tar"
    COLLECTOR_UID="$(id -u "$COLLECTOR_ACCOUNT")"
    # sudo can pass on XDG_CONFIG_HOME and XDG_DATA_HOME from /etc/environment; if they name your own directories,
    # the collector's Podman cannot read them and stops.
    (cd / && sudo -u "$COLLECTOR_ACCOUNT" -H env -u XDG_CONFIG_HOME -u XDG_DATA_HOME \
        "XDG_RUNTIME_DIR=/run/user/$COLLECTOR_UID" \
        podman load --input "$ARCHIVE_DIR/extractor.tar")
    (cd / && sudo -u "$COLLECTOR_ACCOUNT" -H env -u XDG_CONFIG_HOME -u XDG_DATA_HOME \
        "XDG_RUNTIME_DIR=/run/user/$COLLECTOR_UID" \
        podman image exists "$IMAGE_ID") || {
        echo "the image $IMAGE_ID is not in $COLLECTOR_ACCOUNT's image store after loading it" >&2
        exit 1
    }
    echo "loaded into $COLLECTOR_ACCOUNT's image store"
else
    echo "account $COLLECTOR_ACCOUNT does not exist yet; image left in your own store only"
fi

echo
echo "Set in config.toml:"
echo "  [extractor]"
echo "  image = \"$IMAGE_ID\""
