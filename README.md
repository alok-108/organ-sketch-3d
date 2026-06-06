# Organ-Sketch-3D

A complete, production-ready web application that converts hand-drawn sketches of human organs (heart, liver, lungs, kidneys) into 3D models using a deep learning pipeline (Custom DrawGen architecture based on ResNet-18 + U-Net).

## Features
- **Deep Learning Inference:** Custom PyTorch model using ResNet-18 encoder and U-Net decoder to classify organ types and estimate depth maps.
- **Medical Dataset Automation:** Scripts to download and generate synthetic sketch-to-depth pairs from the Medical Segmentation Decathlon datasets.
- **Modern Web Application:** Next.js frontend with Tailwind CSS and Three.js (@react-three/fiber) for an interactive sketch-to-3D experience.
- **FastAPI Backend:** High-performance async API for running model inference and generating `.obj` meshes on the fly.
- **Docker Deployment:** Fully containerized setup for easy deployment anywhere.

## Project Structure
- `model.py` - Core PyTorch DrawGen architecture.
- `train_medical.py` - Training script to fine-tune the model on synthetic sketches.
- `create_synthetic_sketch_dataset.py` - Automates the dataset pipeline from raw NIfTI scans to paired sketch/depth images.
- `medical_api.py` - FastAPI application serving the inference model.
- `frontend/` - Next.js React application.
- `test_pipeline.py` - Script to verify model inference functionality.

## How to Install and Run Locally

### 1. Requirements
- Python 3.11+
- Node.js 18+ and NPM
- Docker and Docker Compose (Optional, for containerized run)

### 2. Manual Setup
Activate your virtual environment and install dependencies:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

Generate the dataset (Optional, if you want to train):
```bash
python create_synthetic_sketch_dataset.py
```

Train the model (Optional):
```bash
python train_medical.py --epochs 30
```

Start the Backend API:
```bash
uvicorn medical_api:app --reload
```

Start the Frontend:
```bash
cd frontend
npm install
npm run dev
```

The app will be available at `http://localhost:3000`.

### 3. Docker Deployment (Recommended)
You can deploy the entire stack using Docker Compose:
```bash
./deploy.sh
```

## Credits
This project was developed as a unified workflow combining the principles of `matrxx/DrawGen` and `SAT-DS`, built entirely with open-source and free technologies.
