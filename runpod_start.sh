#!/bin/bash
# RunPod Serverless startup script

set -e

echo "Starting Wan2.2 RunPod Serverless Handler..."

# Check if checkpoint directory exists
if [ ! -d "$CHECKPOINT_DIR" ]; then
    echo "Warning: Checkpoint directory not found: $CHECKPOINT_DIR"
    echo "Please mount the checkpoint directory or set CHECKPOINT_DIR env var"
fi

# Set default environment variables if not set
export CHECKPOINT_DIR=${CHECKPOINT_DIR:-/workspace/models}
export TASK=${TASK:-t2v-A14B}
export OFFLOAD_MODEL=${OFFLOAD_MODEL:-True}
export CONVERT_MODEL_DTYPE=${CONVERT_MODEL_DTYPE:-True}
export T5_CPU=${T5_CPU:-True}
export PORT=${PORT:-8000}
export HOST=${HOST:-0.0.0.0}

echo "Configuration:"
echo "  CHECKPOINT_DIR: $CHECKPOINT_DIR"
echo "  TASK: $TASK"
echo "  OFFLOAD_MODEL: $OFFLOAD_MODEL"
echo "  CONVERT_MODEL_DTYPE: $CONVERT_MODEL_DTYPE"
echo "  T5_CPU: $T5_CPU"
echo "  PORT: $PORT"
echo "  HOST: $HOST"

# Start the handler
exec python handler.py

