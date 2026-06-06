#!/bin/bash
echo "Building and deploying Organ-Sketch-3D via Docker Compose..."
docker-compose up --build -d
echo "Deployment successful! Frontend on port 3000, Backend on port 8000."
