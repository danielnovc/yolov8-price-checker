#!/usr/bin/env python3
"""
FastAPI service for price detection using trained YOLOv8 model
Can be integrated with OCR solutions via HTTP API
"""

import os
import base64
from io import BytesIO
from typing import List, Optional
from pathlib import Path
import logging

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

from production_price_detector import PriceDetector, create_ocr_ready_crops

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Price Detection API",
    description="YOLOv8-based price detection service for integration with OCR",
    version="1.0.0"
)

# Initialize price detector
detector = None

class DetectionRequest(BaseModel):
    """Request model for price detection."""
    confidence_threshold: Optional[float] = 0.5
    return_crops: Optional[bool] = True
    save_crops: Optional[bool] = False

class DetectionResponse(BaseModel):
    """Response model for price detection."""
    success: bool
    message: str
    total_detections: int
    detections: List[dict]
    crops: Optional[List[dict]] = None
    crop_paths: Optional[List[str]] = None

@app.on_event("startup")
async def startup_event():
    """Initialize the price detector on startup."""
    global detector
    try:
        model_path = os.getenv('MODEL_PATH', '/app/models/price_detection_model.pt')
        confidence_threshold = float(os.getenv('CONFIDENCE_THRESHOLD', '0.5'))
        device = os.getenv('DEVICE', 'cpu')
        
        detector = PriceDetector(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            device=device
        )
        logger.info("Price detector initialized successfully!")
    except Exception as e:
        logger.error(f"Failed to initialize price detector: {e}")
        raise

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "message": "Price Detection API is running",
        "version": "1.0.0",
        "model_info": detector.get_model_info() if detector else None
    }

@app.get("/health")
async def health_check():
    """Detailed health check."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Price detector not initialized")
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "model_info": detector.get_model_info()
    }

@app.post("/detect", response_model=DetectionResponse)
async def detect_prices(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = 0.5,
    return_crops: Optional[bool] = True,
    save_crops: Optional[bool] = False
):
    """
    Detect prices in an uploaded image.
    
    Args:
        file: Image file to process
        confidence_threshold: Detection confidence threshold
        return_crops: Whether to return cropped price regions
        save_crops: Whether to save cropped images to disk
    
    Returns:
        Detection results with optional cropped regions
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Price detector not initialized")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Save uploaded file temporarily
        input_dir = Path("/app/input")
        input_dir.mkdir(exist_ok=True)
        
        temp_path = input_dir / f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Detect prices
        results = detector.detect_prices(
            str(temp_path),
            return_crops=return_crops
        )
        
        # Create OCR-ready crops if requested
        crop_paths = []
        if save_crops and results['total_detections'] > 0:
            crop_paths = create_ocr_ready_crops(results, str(temp_path))
        
        # Clean up temporary file
        temp_path.unlink()
        
        return DetectionResponse(
            success=True,
            message=f"Detected {results['total_detections']} prices",
            total_detections=results['total_detections'],
            detections=results['detections'],
            crops=results.get('crops'),
            crop_paths=crop_paths if crop_paths else None
        )
        
    except Exception as e:
        logger.error(f"Error processing image: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.post("/detect-batch")
async def detect_prices_batch(
    files: List[UploadFile] = File(...),
    confidence_threshold: Optional[float] = 0.5,
    return_crops: Optional[bool] = True
):
    """
    Detect prices in multiple uploaded images.
    
    Args:
        files: List of image files to process
        confidence_threshold: Detection confidence threshold
        return_crops: Whether to return cropped price regions
    
    Returns:
        Detection results for all images
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Price detector not initialized")
    
    results = []
    input_dir = Path("/app/input")
    input_dir.mkdir(exist_ok=True)
    
    try:
        for file in files:
            if not file.content_type.startswith('image/'):
                continue
            
            # Save uploaded file temporarily
            temp_path = input_dir / f"temp_{file.filename}"
            with open(temp_path, "wb") as buffer:
                content = await file.read()
                buffer.write(content)
            
            # Detect prices
            result = detector.detect_prices(
                str(temp_path),
                return_crops=return_crops
            )
            
            # Clean up temporary file
            temp_path.unlink()
            
            results.append(result)
        
        return {
            "success": True,
            "total_images": len(results),
            "results": results
        }
        
    except Exception as e:
        logger.error(f"Error processing batch: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

@app.get("/model-info")
async def get_model_info():
    """Get information about the loaded model."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Price detector not initialized")
    
    return detector.get_model_info()

@app.post("/detect-prices")
async def detect_prices_base64(
    request: dict
):
    """
    Detect prices in an image sent as base64 data.
    This endpoint is designed for integration with the enhanced OCR extractor.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Price detector not initialized")
    
    try:
        # Extract parameters from request
        image_data = request.get('image_data')
        confidence_threshold = request.get('confidence_threshold', 0.5)
        return_crops = request.get('return_crops', False)
        
        if not image_data:
            raise HTTPException(status_code=400, detail="image_data is required")
        
        # Decode base64 image
        try:
            image_bytes = base64.b64decode(image_data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {e}")
        
        # Save image temporarily
        input_dir = Path("/app/input")
        input_dir.mkdir(exist_ok=True)
        
        temp_path = input_dir / "temp_base64_image.png"
        with open(temp_path, "wb") as f:
            f.write(image_bytes)
        
        # Detect prices
        results = detector.detect_prices(
            str(temp_path),
            return_crops=return_crops
        )
        
        # Clean up temporary file
        temp_path.unlink()
        
        return {
            "success": True,
            "total_detections": results['total_detections'],
            "detections": results['detections'],
            "processing_time": results.get('processing_time', 0.0),
            "error": None
        }
        
    except Exception as e:
        logger.error(f"Error in base64 detection: {e}")
        return {
            "success": False,
            "total_detections": 0,
            "detections": [],
            "processing_time": 0.0,
            "error": str(e)
        }

@app.post("/ocr-integration")
async def ocr_integration_endpoint(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = 0.5
):
    """
    Special endpoint for OCR integration.
    Returns detection results and saves cropped images for OCR processing.
    """
    if detector is None:
        raise HTTPException(status_code=503, detail="Price detector not initialized")
    
    try:
        # Save uploaded file
        input_dir = Path("/app/input")
        input_dir.mkdir(exist_ok=True)
        
        image_path = input_dir / file.filename
        with open(image_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Detect prices
        results = detector.detect_prices(str(image_path), return_crops=False)
        
        # Create OCR-ready crops
        crop_paths = []
        if results['total_detections'] > 0:
            crop_paths = create_ocr_ready_crops(results, str(image_path))
        
        return {
            "success": True,
            "image_path": str(image_path),
            "total_detections": results['total_detections'],
            "detections": results['detections'],
            "ocr_crops": crop_paths,
            "message": f"Ready for OCR processing. {len(crop_paths)} crops created."
        }
        
    except Exception as e:
        logger.error(f"Error in OCR integration: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")

if __name__ == "__main__":
    # Run the API server
    port = int(os.getenv('PORT', 8000))
    host = os.getenv('HOST', '0.0.0.0')
    
    logger.info(f"Starting Price Detection API on {host}:{port}")
    uvicorn.run(app, host=host, port=port)
