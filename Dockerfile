# KardioSense research image: the `kardiosense` command line and nothing else.
#
# CPU build (default, about 1 GB):
#   docker build -t kardiosense-research:4.0.0 .
# CUDA build (for training on an NVIDIA GPU; the host needs the NVIDIA container toolkit):
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 \
#       -t kardiosense-research:4.0.0-cu121 .
#
# The CUDA runtime comes inside the PyTorch cu121 wheel, so both builds use the same Python base.
# torch is pinned to 2.3.0, the version the package is tested with (pyproject.toml).
# See DOCKER.md for volumes, shared memory and examples.

ARG PYTHON_IMAGE=python:3.11.10-slim-bookworm
FROM ${PYTHON_IMAGE}

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.3.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    KARDIOSENSE_CACHE_SPILL_DIR=/data/scratch

# wget mirrors the PhysioNet Challenge 2021 folders (kardiosense fetch).
RUN apt-get update \
    && apt-get install -y --no-install-recommends wget ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/kardiosense
COPY pyproject.toml README.md LICENSE NOTICE.md ./
COPY src ./src

# torch first from the chosen index (CPU or CUDA), then the package with its exact pins.
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" \
    && pip install --no-cache-dir . \
    && rm -rf /opt/kardiosense/build

# Run as an unprivileged user. /data holds downloads and caches, /outputs the results.
RUN useradd --create-home --uid 10001 kardiosense \
    && mkdir -p /data /outputs \
    && chown kardiosense:kardiosense /data /outputs
USER 10001
VOLUME ["/data", "/outputs"]
WORKDIR /outputs

ENTRYPOINT ["kardiosense"]
CMD ["--help"]
