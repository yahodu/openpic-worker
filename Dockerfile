# The worker image (docs/CONVENTIONS.md §9). Base images are pinned by digest;
# every secret arrives as an environment variable at runtime, never in a layer.
FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv

FROM python:3.15-slim@sha256:08a4c22c92b79ec821a7ad49768480039ee5b7accac3955228e75366e30abc8e AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# The pinned base digest predates Debian's security fixes for libzstd1
# (CVE-2026-124851) and openssl (CVE-2026-107494, CVE-2026-124709); take those
# fixes so the CD scan stays CRITICAL,HIGH with no allow-list. openssl is the
# only name needed: it pulls the matching libssl3t64 and openssl-provider-legacy
# from the same point release. Remove once a base digest ships them.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libzstd1 openssl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# uid 10001 owns the only two directories the runtime may write: the spool and
# the model cache, mounted by docker-compose.yml (conventions §9).
RUN groupadd --system --gid 10001 worker \
 && useradd --system --uid 10001 --gid worker worker \
 && mkdir -p /var/lib/openpic/spool /var/lib/openpic/model-cache \
 && chown -R 10001:10001 /var/lib/openpic

COPY --from=uv /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src

# Which inference runtime the image installs (ADR-0016). `cpu` is the default so a
# local or compose build stays small; `cd.yml` passes `gpu`. One extra per build,
# never `--all-extras`: the two distributions share the `onnxruntime` module and
# must never be installed together.
ARG INFERENCE_RUNTIME=cpu
RUN case "${INFERENCE_RUNTIME}" in \
      cpu) uv sync --frozen --no-dev --extra inference ;; \
      gpu) uv sync --frozen --no-dev --extra inference-gpu ;; \
      *) echo "INFERENCE_RUNTIME must be 'cpu' or 'gpu', got '${INFERENCE_RUNTIME}'" >&2; exit 2 ;; \
    esac

ENV PATH="/app/.venv/bin:$PATH"

USER 10001:10001
ENTRYPOINT ["python", "-m", "openpic_worker"]
