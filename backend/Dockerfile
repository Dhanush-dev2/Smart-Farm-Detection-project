# Free-tier container image for the SFIDS Backend API.
# Works on Hugging Face Spaces (Docker, 16 GB RAM free CPU), Render (free tier),
# Koyeb, Oracle Cloud Always Free VM, or local Docker.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SFIDS_HOST=0.0.0.0 \
    PORT=7860 \
    SFIDS_TRIGGER_LOCAL_SOUND=false \
    SFIDS_AUTO_LOAD_MODEL=false

# System libraries needed by OpenCV headless
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to keep the image small and free-tier friendly.
COPY backend/requirements-backend.txt /app/backend/requirements-backend.txt
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install starlette uvicorn python-multipart websockets opencv-python-headless ultralytics numpy Pillow

# Copy project source (no local DB, captured images, or venv)
COPY alerts/ /app/alerts/
COPY backend/ /app/backend/
COPY core/ /app/core/
COPY database/ /app/database/
COPY detection/ /app/detection/
COPY hardware/ /app/hardware/
COPY utils/ /app/utils/
COPY setup_model.py run_backend.py /app/

# Download the free pretrained YOLOv8n weights (6.5 MB) once during build
RUN python setup_model.py

EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
