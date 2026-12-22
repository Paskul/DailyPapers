# paperwatch in a container: the local mode, `paperwatch run --dashboard`, as a non-root user with the home on a
# volume. The developers have not run it on a machine of their own: .github/workflows/deployment.yml is set up to build
# and start it on GitHub's machines; see its latest run. Read it before you use it.
#
# What it is not: the hardened deployment (separate accounts, firewall rules) and the PDF extractor, whose sandbox
# would need a container runtime inside this container. Papers without an HTML version on arXiv are read from their
# abstracts.
#
# Build and first run: see compose.yaml. The build needs the network (base images, the locked dependencies, and the
# build backend hatchling, which uv fetches without a hash check, as for any install from source).
#
# Before relying on it, pin both base images by digest (image@sha256:...); Dependabot then proposes updates.

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.9

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE}

# Time zone data, so that `[report] timezone` and the TZ variable work.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/paperwatch/venv \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /opt/paperwatch/source
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# The exact versions in uv.lock, without the development tools, installed as a package (not editable).
# For a hosted model, build with --build-arg UV_SYNC_EXTRAS="--extra anthropic"; uv.lock must pin that extra
# (run `uv lock` first if it does not).
ARG UV_SYNC_EXTRAS=""
RUN uv sync --frozen --no-dev --no-editable ${UV_SYNC_EXTRAS} \
    && rm -rf /root/.cache

RUN useradd --system --uid 10001 --user-group --create-home --home-dir /home/paperwatch paperwatch \
    && mkdir /data \
    && chown paperwatch:paperwatch /data \
    && chmod 0700 /data

USER paperwatch
ENV PATH=/opt/paperwatch/venv/bin:${PATH} \
    PAPERWATCH_HOME=/data
WORKDIR /data
VOLUME ["/data"]

ENTRYPOINT ["paperwatch", "--home", "/data"]
CMD ["run", "--dashboard"]
