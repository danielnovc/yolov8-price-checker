# Price Detection Docker Deployment

This guide explains how to deploy your trained YOLOv8 price detection model in Docker for production use alongside OCR services.

## 🚀 Quick Start

### 1. Prerequisites

- Docker and Docker Compose installed
- Trained model available at `runs/train/extended_finetuned_178_images/weights/best.pt`
- Test images in `test_images/` directory (optional)

### 2. Deploy the Service

```bash
# Make the deployment script executable
chmod +x build_and_deploy.sh

# Run the deployment
./build_and_deploy.sh
```

### 3. Verify Deployment

```bash
# Check service health
curl http://localhost:8000/health

# View API documentation
open http://localhost:8000/docs
```

## 📁 Project Structure

```
├── Dockerfile                    # Docker image definition
├── docker-compose.yml           # Multi-service orchestration
├── requirements.txt             # Python dependencies
├── production_price_detector.py # Core detection logic
├── price_detection_api.py       # FastAPI service
├── build_and_deploy.sh          # Deployment script
├── test_docker_integration.py   # Integration tests
├── models/                      # Trained model directory
├── input/                       # Input images directory
├── output/                      # Detection results directory
├── ocr_input/                   # OCR input directory
└── ocr_output/                  # OCR output directory
```

## 🔧 API Endpoints

### Health Check
```bash
GET http://localhost:8000/health
```

### Single Image Detection
```bash
POST http://localhost:8000/detect
Content-Type: multipart/form-data

Parameters:
- file: Image file
- confidence_threshold: 0.5 (optional)
- return_crops: true (optional)
- save_crops: false (optional)
```

### OCR Integration
```bash
POST http://localhost:8000/ocr-integration
Content-Type: multipart/form-data

Parameters:
- file: Image file
- confidence_threshold: 0.5 (optional)
```

### Batch Processing
```bash
POST http://localhost:8000/detect-batch
Content-Type: multipart/form-data

Parameters:
- files: Multiple image files
- confidence_threshold: 0.5 (optional)
- return_crops: true (optional)
```

## 🔗 OCR Integration Workflow

### Option 1: Direct API Integration

```python
import requests

# 1. Upload image to price detection service
with open('product_image.jpg', 'rb') as f:
    response = requests.post(
        'http://localhost:8000/ocr-integration',
        files={'file': f}
    )

# 2. Get detection results and crop paths
result = response.json()
crop_paths = result['ocr_crops']

# 3. Send crops to your OCR service
for crop_path in crop_paths:
    with open(crop_path, 'rb') as f:
        ocr_response = requests.post(
            'http://your-ocr-service:8080/ocr',
            files={'file': f}
        )
        text = ocr_response.json()['text']
        print(f"Detected price: {text}")
```

### Option 2: Shared Volume Integration

```yaml
# docker-compose.yml
services:
  price-detection:
    volumes:
      - ./output:/app/output  # Price detection crops
      - ./ocr_input:/app/ocr_input  # OCR input

  your-ocr-service:
    volumes:
      - ./ocr_input:/input  # OCR input
      - ./ocr_output:/output  # OCR results
```

## 🧪 Testing

### Run Integration Tests

```bash
# Test the Docker deployment
python test_docker_integration.py
```

### Manual Testing

```bash
# Test with a sample image
curl -X POST "http://localhost:8000/detect" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@test_images/sample.jpg" \
  -F "confidence_threshold=0.5" \
  -F "return_crops=true"
```

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_PATH` | `/app/models/price_detection_model.pt` | Path to trained model |
| `CONFIDENCE_THRESHOLD` | `0.5` | Detection confidence threshold |
| `DEVICE` | `cpu` | Device for inference (cpu/gpu) |
| `PORT` | `8000` | API service port |
| `HOST` | `0.0.0.0` | API service host |

### Custom Configuration

```bash
# Override environment variables
docker-compose up -d -e CONFIDENCE_THRESHOLD=0.7 -e DEVICE=gpu
```

## 📊 Performance Optimization

### GPU Support

To enable GPU support:

1. Install NVIDIA Docker runtime
2. Update `docker-compose.yml`:
```yaml
services:
  price-detection:
    runtime: nvidia
    environment:
      - DEVICE=gpu
```

### Scaling

```bash
# Scale the service
docker-compose up -d --scale price-detection=3
```

## 🛠️ Management Commands

### View Logs
```bash
# All services
docker-compose logs -f

# Price detection service only
docker-compose logs -f price-detection
```

### Restart Services
```bash
# Restart all services
docker-compose restart

# Restart specific service
docker-compose restart price-detection
```

### Stop Services
```bash
docker-compose down
```

### Update Model
```bash
# Copy new model
cp new_model.pt models/price_detection_model.pt

# Restart service
docker-compose restart price-detection
```

## 🔍 Troubleshooting

### Common Issues

1. **Model not found**
   ```bash
   # Check if model exists
   ls -la models/price_detection_model.pt
   
   # Copy model if missing
   cp runs/train/extended_finetuned_178_images/weights/best.pt models/price_detection_model.pt
   ```

2. **Service not starting**
   ```bash
   # Check logs
   docker-compose logs price-detection
   
   # Check container status
   docker-compose ps
   ```

3. **Port conflicts**
   ```bash
   # Change port in docker-compose.yml
   ports:
     - "8001:8000"  # Use port 8001 instead
   ```

### Performance Issues

1. **High memory usage**
   - Reduce batch size in production code
   - Use CPU instead of GPU for smaller workloads

2. **Slow inference**
   - Enable GPU support
   - Optimize image preprocessing
   - Use model quantization

## 📈 Monitoring

### Health Checks
```bash
# Automated health check
curl -f http://localhost:8000/health || echo "Service unhealthy"
```

### Metrics
```bash
# Get model information
curl http://localhost:8000/model-info
```

## 🔐 Security Considerations

1. **API Security**
   - Add authentication to API endpoints
   - Use HTTPS in production
   - Implement rate limiting

2. **Container Security**
   - Run containers as non-root user
   - Use minimal base images
   - Regular security updates

## 🚀 Production Deployment

### Production Docker Compose

```yaml
version: '3.8'
services:
  price-detection:
    build: .
    restart: unless-stopped
    environment:
      - NODE_ENV=production
    volumes:
      - price_data:/app/output
    networks:
      - price_network

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - price-detection
    networks:
      - price_network

volumes:
  price_data:

networks:
  price_network:
    driver: bridge
```

### Load Balancer Configuration

```nginx
# nginx.conf
upstream price_detection {
    server price-detection:8000;
}

server {
    listen 80;
    server_name your-domain.com;
    
    location / {
        proxy_pass http://price_detection;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review service logs
3. Run integration tests
4. Verify model and dependencies

---

**Next Steps:**
1. Deploy the service using `./build_and_deploy.sh`
2. Test with your images using the API endpoints
3. Integrate with your existing OCR solution
4. Monitor performance and adjust configuration as needed
