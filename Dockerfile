# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
# Dockerfile for RunPod Serverless
FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    ffmpeg \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip and install build dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel packaging

# Install PyTorch with CUDA 12.1
RUN pip install --no-cache-dir torch==2.4.0 torchvision==0.19.0 torchaudio --index-url https://download.pytorch.org/whl/cu121

# Set working directory
WORKDIR /workspace

# Set PYTHONPATH early so package can be imported without installation
ENV PYTHONPATH=/workspace:${PYTHONPATH}

# Copy project files first (excluding files in .dockerignore)
COPY . /workspace/

# Install Python dependencies (flash_attn is skipped - model uses standard PyTorch attention)
# Note: flash_attn requires complex build setup and is optional
# The model will use torch.nn.functional.scaled_dot_product_attention which works fine
RUN pip install --no-cache-dir -r /workspace/requirements_base.txt

# Install optional dependencies (skip if installation fails)
RUN if [ -f "/workspace/requirements_s2v.txt" ]; then pip install --no-cache-dir -r /workspace/requirements_s2v.txt || true; fi
RUN if [ -f "/workspace/requirements_animate.txt" ]; then pip install --no-cache-dir -r /workspace/requirements_animate.txt || true; fi

# Install RunPod serverless dependencies
RUN pip install --no-cache-dir -r /workspace/requirements_serverless.txt

# Install the package in editable mode without dependencies
# Dependencies are already installed from requirements_base.txt
# Using --no-deps to avoid dependency conflicts and flash_attn build issues
# If installation fails, PYTHONPATH will allow importing the module directly
RUN cd /workspace && pip install --no-cache-dir --no-deps -e . || \
    echo "Package installation skipped (--no-deps), using PYTHONPATH for module import"

# Create directories for models and outputs
RUN mkdir -p /workspace/models /workspace/outputs /workspace/tmp

# Set environment variables for RunPod
ENV CHECKPOINT_DIR=/workspace/models
ENV TASK=t2v-A14B
ENV OFFLOAD_MODEL=True
ENV CONVERT_MODEL_DTYPE=True
ENV T5_CPU=True
ENV PORT=8000
ENV HOST=0.0.0.0

# Install runpod (if not already installed)
RUN pip install --no-cache-dir runpod || true

# Expose port for API server
EXPOSE 8000

# Default command - RunPod Serverless handler
CMD ["python", "handler.py"]

