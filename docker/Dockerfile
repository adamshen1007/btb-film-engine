# Pre-baked Blender 5.1.0 Cycles + Python Media Stack for Before The Build (RunPod RTX 4090)
# Target registry: ghcr.io/adamshen1007/btb-blender-cycles:5.1
# Preserves RunPod base image ENTRYPOINT/CMD (/start.sh) so SSH + PUBLIC_KEY work out of the box!
FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

ARG BLENDER_VER=5.1.0
ARG BLENDER_SERIES=5.1
ARG PYTHON_VER=3.12

ENV DEBIAN_FRONTEND=noninteractive \
    BTB_PREBAKED_IMAGE=1 \
    BTB_VENV=/opt/btb-venv \
    BLENDER=/usr/local/bin/blender \
    UV_NO_CACHE=1 \
    PATH="/opt/btb-venv/bin:/opt/blender:/root/.local/bin:${PATH}"

# 1. System packages: ffmpeg, rsync, tmux, Noto CJK fonts, headless Blender X11/OpenGL libs
RUN apt-get update -qq && \
    apt-get install -y -qq --no-install-recommends \
      curl \
      ca-certificates \
      xz-utils \
      ffmpeg \
      tmux \
      rsync \
      fontconfig \
      fonts-noto-cjk \
      libxrender1 \
      libxi6 \
      libxkbcommon0 \
      libxxf86vm1 \
      libxfixes3 \
      libsm6 \
      libgl1 \
      libegl1 \
      libgomp1 && \
    fc-cache -f && \
    rm -rf /var/lib/apt/lists/*

# 2. Install Blender 5.1.0 Linux x86_64 -> /opt/blender + /usr/local/bin/blender
RUN set -eux; \
    TMP_DIR="$(mktemp -d)"; \
    ARCHIVE="blender-${BLENDER_VER}-linux-x64.tar.xz"; \
    URL="https://download.blender.org/release/Blender${BLENDER_SERIES}/${ARCHIVE}"; \
    curl -fL --retry 3 --retry-delay 3 "${URL}" -o "${TMP_DIR}/${ARCHIVE}"; \
    mkdir -p "${TMP_DIR}/extract" /opt; \
    tar -xf "${TMP_DIR}/${ARCHIVE}" -C "${TMP_DIR}/extract"; \
    INNER_DIR="$(find "${TMP_DIR}/extract" -mindepth 1 -maxdepth 1 -type d | head -n 1)"; \
    rm -rf /opt/blender; \
    mv "${INNER_DIR}" /opt/blender; \
    ln -sf /opt/blender/blender /usr/local/bin/blender; \
    rm -rf "${TMP_DIR}"; \
    /usr/local/bin/blender --version | head -n 2

# 3. Install uv + create /opt/btb-venv with full scientific/media stack + btb-film-engine
RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /opt/btb-film-engine
COPY pyproject.toml README.md /opt/btb-film-engine/
COPY btb_engine /opt/btb-film-engine/btb_engine
COPY docker/verify_image.sh /usr/local/bin/btb-verify-image

RUN chmod +x /usr/local/bin/btb-verify-image && \
    /root/.local/bin/uv venv --python "${PYTHON_VER}" "${BTB_VENV}" && \
    /root/.local/bin/uv pip install --python "${BTB_VENV}/bin/python" \
      "numpy>=1.24" \
      "scipy>=1.11" \
      "numba>=0.60" \
      "pillow>=10.0" \
      "opencv-python-headless>=4.9" \
      "OpenEXR>=3.2" \
      "scikit-image>=0.22" \
      "PyYAML>=6.0" && \
    /root/.local/bin/uv pip install --python "${BTB_VENV}/bin/python" --no-deps /opt/btb-film-engine && \
    set -eux; \
    PTH_COUNT=0; \
    for sp in /opt/blender/*/python/lib/python*/site-packages; do \
      if [ -d "${sp}" ]; then \
        printf '%s\n' "/opt/btb-film-engine" > "${sp}/btb_engine.pth"; \
        PTH_COUNT=$((PTH_COUNT + 1)); \
      fi; \
    done; \
    test "${PTH_COUNT}" -gt 0; \
    /usr/local/bin/btb-verify-image

WORKDIR /workspace
