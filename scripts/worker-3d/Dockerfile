# Shared pinned Linux GPU Docker worker for Videepo 3DGS & 3D-geometry pilots
# Target GPU: NVIDIA RTX PRO 6000 Blackwell (sm_120, CUDA 12.8+)
# Pilot 1: Video Depth Anything (Small, Apache-2.0) via PyTorch cu128 + native SDPA
# Future Pilots 2 & 3 (TRELLIS, VGGT-1B, Apple SHARP / gsplat) extend this base image.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TORCH_CUDA_ARCH_LIST="12.0" \
    CUDA_HOME=/usr/local/cuda \
    PYTHONPATH=/opt/videepo_worker:/opt/video-depth-anything

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-dev \
    git \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# Pinned PyTorch cu128 for native Blackwell sm_120 support
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.7.1+cu128 \
      torchvision==0.22.1+cu128 && \
    pip install \
      "numpy>=1.26,<2.3" \
      "opencv-python-headless>=4.10,<5" \
      "einops>=0.8" \
      "easydict>=1.13" \
      "scipy>=1.14" \
      "tqdm>=4.66" \
      "huggingface-hub>=0.27"

# Clone and pin DepthAnything/Video-Depth-Anything (Apache-2.0 for Small)
ARG VDA_COMMIT=4f5ae23172ba60fd7bc11ef671cca678842c7072
RUN git clone https://github.com/DepthAnything/Video-Depth-Anything.git /opt/video-depth-anything && \
    cd /opt/video-depth-anything && \
    git checkout "${VDA_COMMIT}" && \
    rm -rf .git

WORKDIR /opt/videepo_worker
COPY xformers/ /opt/videepo_worker/xformers/
COPY worker.py /opt/videepo_worker/worker.py

ENTRYPOINT ["python", "/opt/videepo_worker/worker.py"]
CMD ["health"]
