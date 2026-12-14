# GraspPanda with PyTorch and sparse convolution, for the CPU or for CUDA 12.6.
#
# Build from the root of the repository:
#   docker build -f docker/Dockerfile -t grasppanda:cpu .
#   docker build -f docker/Dockerfile --build-arg VARIANT=cu126 -t grasppanda:cu126 .
#
# The image holds the repository at /opt/grasppanda as an editable install, so the commands
# of the documentation run as in a clone. It holds no weights: docker/quickstart.sh downloads
# released weights when it runs. docs/get_started/docker.md describes the image.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

# cpu or cu126: the PyTorch index https://download.pytorch.org/whl/<VARIANT> and the extra
# spconv-<VARIANT> of GraspPanda.
ARG VARIANT=cpu
# Version of the package in the image. The build context holds no git history, from which a
# clone derives the version; without this argument the image reports the fallback version
# of pyproject.toml.
ARG VERSION=""

LABEL org.opencontainers.image.title="GraspPanda" \
      org.opencontainers.image.description="An open-source toolbox and benchmark for robotic grasping" \
      org.opencontainers.image.source="https://github.com/Dr-SCV/GraspPanda" \
      org.opencontainers.image.documentation="https://dr-scv.github.io/GraspPanda/get_started/docker/" \
      org.opencontainers.image.licenses="Apache-2.0"

# HOME is a folder that every user can write, for `docker run --user`.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONUNBUFFERED=1 \
    HOME=/home/grasppanda

# curl downloads the released weights.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

# PyTorch first: this layer does not change with the sources. The CUDA build brings the
# CUDA libraries as wheels, so the image needs no CUDA base image, only the NVIDIA
# Container Toolkit on the host (`docker run --gpus all`).
RUN pip install torch --index-url "https://download.pytorch.org/whl/${VARIANT}"

WORKDIR /opt/grasppanda
COPY . .
# The second installation sets the version of GraspPanda alone: the variable would also
# apply to a dependency that is built from source in the same call.
RUN pip install -e ".[spconv-${VARIANT}]" \
    && if [ -n "${VERSION}" ]; then \
           SETUPTOOLS_SCM_PRETEND_VERSION="${VERSION}" pip install --no-deps -e .; \
       fi \
    && mkdir -p "${HOME}" \
    && chmod 1777 "${HOME}" /opt/grasppanda

# The version of the package, the versions of PyTorch and spconv, and the visible GPUs.
CMD ["grasppanda", "env"]
