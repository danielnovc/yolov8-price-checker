# Use Python 3.11 slim image for smaller size
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgthread-2.0-0 \
    libfontconfig1 \
    libgtk-3-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the trained model
COPY runs/train/extended_finetuned_178_images/weights/best.pt /app/models/price_detection_model.pt

# Copy the production scripts
COPY production_price_detector.py .
COPY price_detection_api.py .

# Create directories for input/output
RUN mkdir -p /app/input /app/output

# Expose port for API
EXPOSE 8000

# Set environment variables
ENV MODEL_PATH=/app/models/price_detection_model.pt
ENV INPUT_DIR=/app/input
ENV OUTPUT_DIR=/app/output

# Default command
CMD ["python", "price_detection_api.py"]
