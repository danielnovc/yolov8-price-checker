#!/bin/bash

# Build and Deploy Price Detection Service with Docker
# This script sets up the production environment for price detection + OCR integration

set -e

echo "🚀 Building and Deploying Price Detection Service..."

# Check if model exists
MODEL_PATH="runs/train/extended_finetuned_178_images/weights/best.pt"
if [ ! -f "$MODEL_PATH" ]; then
    echo "❌ Error: Trained model not found at $MODEL_PATH"
    echo "Please ensure you have completed the training process first."
    exit 1
fi

echo "✅ Found trained model: $MODEL_PATH"

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p models input output ocr_input ocr_output

# Copy model to models directory
echo "📋 Copying model to Docker context..."
cp "$MODEL_PATH" models/price_detection_model.pt

# Build Docker image
echo "🔨 Building Docker image..."
docker build -t price-detection-service .

# Stop existing containers if running
echo "🛑 Stopping existing containers..."
docker-compose down || true

# Start services
echo "🚀 Starting services..."
docker-compose up -d

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 10

# Check service health
echo "🏥 Checking service health..."
if curl -f http://localhost:8000/health > /dev/null 2>&1; then
    echo "✅ Price Detection Service is healthy!"
else
    echo "❌ Price Detection Service health check failed"
    echo "📋 Checking logs..."
    docker-compose logs price-detection
    exit 1
fi

echo ""
echo "🎉 Deployment completed successfully!"
echo ""
echo "📊 Service Information:"
echo "   • Price Detection API: http://localhost:8000"
echo "   • API Documentation: http://localhost:8000/docs"
echo "   • Health Check: http://localhost:8000/health"
echo "   • Model Info: http://localhost:8000/model-info"
echo ""
echo "🔧 Usage Examples:"
echo "   • Single image detection: POST http://localhost:8000/detect"
echo "   • OCR integration: POST http://localhost:8000/ocr-integration"
echo "   • Batch processing: POST http://localhost:8000/detect-batch"
echo ""
echo "📁 Directories:"
echo "   • Input images: ./input/"
echo "   • Output results: ./output/"
echo "   • OCR input: ./ocr_input/"
echo "   • OCR output: ./ocr_output/"
echo ""
echo "🛠️  Management Commands:"
echo "   • View logs: docker-compose logs -f price-detection"
echo "   • Stop services: docker-compose down"
echo "   • Restart services: docker-compose restart"
echo ""
