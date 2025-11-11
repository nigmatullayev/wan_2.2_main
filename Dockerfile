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
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1
RUN update-alternatives --install /usr/bin/pip pip /usr/bin/pip3 1

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1
RUN pip install --no-cache-dir torch==2.4.0 torchvision==0.19.0 torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install flash-attn (optional, can be skipped if installation fails)
RUN pip install --no-cache-dir flash-attn --no-build-isolation || echo "Flash attention installation failed, continuing..."

# Set working directory
WORKDIR /workspace

# Copy requirements files
COPY requirements.txt /workspace/requirements.txt
COPY requirements_s2v.txt /workspace/requirements_s2v.txt
COPY requirements_animate.txt /workspace/requirements_animate.txt
COPY requirements_serverless.txt /workspace/requirements_serverless.txt

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r requirements_serverless.txt

# Copy project files (excluding files in .dockerignore)
COPY . /workspace/

# Install the package
RUN cd /workspace && pip install --no-cache-dir -e .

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

# Install runpod
RUN pip install --no-cache-dir runpod

# Expose port for API server
EXPOSE 8000

# Default command - RunPod Serverless handler
CMD ["python", "handler.py"]

