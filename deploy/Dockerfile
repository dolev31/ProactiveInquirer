# Q&D Seek API image. Build from the repository root:
#
#   docker build -f deploy/Dockerfile -t pinq-seek:$(git rev-parse --short HEAD) .
#
# Hybrid retrieval (`index --embed fastembed`) is opt-in; the default image does not hold it:
#   --build-arg EXTRAS=hybrid        fastembed (deploy/requirements.hybrid.lock); the model is
#                                    downloaded into /var/lib/pinq-seek/models by the first
#                                    `index --embed`, so keep that directory on a volume
#   --build-arg EMBED_MODEL=fastembed (or fastembed:<model>), with EXTRAS=hybrid: the model is
#                                    downloaded now and baked into that directory
#
# Reproducible inputs: the base image by digest (python:3.12-slim, resolved from Docker Hub
# on 2026-11-23; re-resolve and update deliberately), every Python dependency from
# deploy/requirements.service.lock with hashes (--require-hashes --no-deps), the project
# installed --no-deps with a hash-pinned build backend. The price table and prompts ship as
# package data. pi_eval, pi_run and pinq_train are removed from the image (deploy/install.sh).

FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS build
ARG EXTRAS=""
ARG EMBED_MODEL=""
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /src
COPY deploy/requirements.service.lock deploy/requirements.build.lock deploy/requirements.hybrid.lock deploy/install.sh ./deploy/
COPY pyproject.toml README.md ./
COPY src ./src
RUN EXTRAS="$EXTRAS" PYTHON=python sh deploy/install.sh /opt/venv /src
# empty unless a model was asked for (without EXTRAS=hybrid that fails, naming the extra)
RUN mkdir /opt/models && if [ -n "$EMBED_MODEL" ]; then \
      EMBED_MODEL="$EMBED_MODEL" /opt/venv/bin/python -c 'import os; from pinq_service.retrieval.embedder import embedder_from_spec; embedder_from_spec(os.environ["EMBED_MODEL"], cache_dir="/opt/models")'; \
    fi

FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
# uid/gid 10001: not root, and not a uid the base image or a host is likely to use.
RUN groupadd --system --gid 10001 seek \
 && useradd --system --uid 10001 --gid seek --home-dir /nonexistent --shell /usr/sbin/nologin seek \
 && mkdir -p /var/lib/pinq-seek/runs /var/lib/pinq-seek/collections /var/lib/pinq-seek/tenants /etc/pinq-seek/tenants \
 && chown -R seek:seek /var/lib/pinq-seek
COPY --from=build /opt/venv /opt/venv
# a named volume mounted here starts with what the image holds, owned by the service's user
COPY --from=build --chown=10001:10001 /opt/models /var/lib/pinq-seek/models
# HF_HOME: fastembed's downloader logs there; the service's user has no home and the root is
# read-only (the model itself goes to PINQ_SEEK_EMBED_CACHE_DIR).
# LITELLM_LOCAL_MODEL_COST_MAP: litellm otherwise fetches its model cost map from GitHub at
# import (egress, latency). Cost accounting uses the service's own price table.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    PINQ_SEEK_RUNSTORE_DIR=/var/lib/pinq-seek/runs \
    PINQ_SEEK_COLLECTIONS_DIR=/var/lib/pinq-seek/collections \
    PINQ_SEEK_EMBED_CACHE_DIR=/var/lib/pinq-seek/models \
    HF_HOME=/tmp/huggingface \
    PINQ_SEEK_TENANTS_FILE=/etc/pinq-seek/tenants/tenants.json
# The runtime stage proves it again, as the user it runs as.
RUN python -c "import importlib.util as u, pinq_service.api, pinq_service.cli; assert not any(u.find_spec(m) for m in ('pi_eval', 'pi_run', 'pinq_train'))"
WORKDIR /var/lib/pinq-seek
USER 10001:10001
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2).status == 200 else 1)"]
# `serve` needs RLIMIT_NOFILE >= 3488 with the defaults (docs/SEEK.md, "File descriptors"):
# run with `--ulimit nofile=4096:4096`. It raises its soft limit itself up to the hard one.
ENTRYPOINT ["pinq-seek"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8080"]
