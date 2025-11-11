#!/bin/bash
# Deployment script for RunPod Serverless

set -e

# Configuration
DOCKER_USERNAME="${DOCKER_USERNAME:-yourusername}"
IMAGE_NAME="${IMAGE_NAME:-wan2.2-serverless}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
FULL_IMAGE_NAME="${DOCKER_USERNAME}/${IMAGE_NAME}:${IMAGE_TAG}"

echo "=========================================="
echo "Wan2.2 RunPod Serverless Deployment"
echo "=========================================="
echo ""
echo "Configuration:"
echo "  Docker Username: $DOCKER_USERNAME"
echo "  Image Name: $IMAGE_NAME"
echo "  Image Tag: $IMAGE_TAG"
echo "  Full Image Name: $FULL_IMAGE_NAME"
echo ""

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "Error: Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if user is logged in to Docker
if ! docker info &> /dev/null; then
    echo "Error: Docker is not running or you are not logged in."
    echo "Please start Docker and login with: docker login"
    exit 1
fi

# Build Docker image
echo "Building Docker image..."
docker build -t "$FULL_IMAGE_NAME" .

if [ $? -ne 0 ]; then
    echo "Error: Docker build failed."
    exit 1
fi

echo ""
echo "Docker image built successfully!"
echo ""

# Ask user if they want to push the image
read -p "Do you want to push the image to Docker Hub? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Pushing Docker image..."
    docker push "$FULL_IMAGE_NAME"
    
    if [ $? -ne 0 ]; then
        echo "Error: Docker push failed."
        exit 1
    fi
    
    echo ""
    echo "Docker image pushed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Go to RunPod dashboard: https://www.runpod.io/"
    echo "2. Create a new Serverless Template"
    echo "3. Use the following Docker image: $FULL_IMAGE_NAME"
    echo "4. Configure environment variables as described in README_RUNPOD.md"
    echo "5. Create an endpoint and start using the API"
else
    echo ""
    echo "Image built locally. To push later, run:"
    echo "  docker push $FULL_IMAGE_NAME"
fi

echo ""
echo "Deployment script completed!"

