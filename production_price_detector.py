#!/usr/bin/env python3
"""
Production-ready price detection using trained YOLOv8 model
Can be integrated with OCR solutions for complete price extraction
"""

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import logging
import json
from typing import List, Dict, Tuple, Optional
import base64
from io import BytesIO
from PIL import Image

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PriceDetector:
    """Production-ready price detection using trained YOLOv8 model."""
    
    def __init__(
        self,
        model_path: str = "/app/models/price_detection_model.pt",
        confidence_threshold: float = 0.5,
        device: str = "cpu"  # Use CPU for Docker compatibility
    ):
        """Initialize the price detector."""
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.device = device
        
        # Load the trained model
        logger.info(f"Loading price detection model from: {model_path}")
        try:
            self.model = YOLO(model_path)
            logger.info("Model loaded successfully!")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def detect_prices(
        self, 
        image_path: str, 
        return_crops: bool = False
    ) -> Dict:
        """
        Detect prices in an image.
        
        Args:
            image_path: Path to the image file
            return_crops: Whether to return cropped price regions
            
        Returns:
            Dictionary with detection results
        """
        try:
            # Run inference
            results = self.model.predict(
                image_path,
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False
            )
            
            # Process results
            result = results[0]  # First (and only) result
            detections = result.boxes
            
            # Prepare response
            response = {
                'image_path': image_path,
                'total_detections': len(detections),
                'detections': [],
                'crops': [] if return_crops else None
            }
            
            if len(detections) > 0:
                # Load image for cropping
                if return_crops:
                    img = cv2.imread(image_path)
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Process each detection
                for i, detection in enumerate(detections):
                    # Get detection info
                    box = detection.xyxy[0].cpu().numpy()  # x1, y1, x2, y2
                    conf = detection.conf[0].cpu().numpy()
                    cls = detection.cls[0].cpu().numpy()
                    
                    detection_info = {
                        'detection_id': i,
                        'class': int(cls),
                        'confidence': float(conf),
                        'bbox': [float(x) for x in box.tolist()],  # [x1, y1, x2, y2]
                        'center': [float((box[0] + box[2])/2), float((box[1] + box[3])/2)],
                        'area': float((box[2] - box[0]) * (box[3] - box[1]))
                    }
                    
                    response['detections'].append(detection_info)
                    
                    # Crop price region if requested
                    if return_crops:
                        x1, y1, x2, y2 = map(int, box)
                        crop = img_rgb[y1:y2, x1:x2]
                        
                        # Convert to base64 for easy transmission
                        pil_image = Image.fromarray(crop)
                        buffer = BytesIO()
                        pil_image.save(buffer, format='PNG')
                        crop_b64 = base64.b64encode(buffer.getvalue()).decode()
                        
                        response['crops'].append({
                            'detection_id': i,
                            'crop_b64': crop_b64,
                            'crop_shape': crop.shape
                        })
            
            return response
            
        except Exception as e:
            logger.error(f"Error detecting prices in {image_path}: {e}")
            return {
                'image_path': image_path,
                'error': str(e),
                'total_detections': 0,
                'detections': []
            }
    
    def detect_prices_batch(
        self, 
        image_paths: List[str], 
        return_crops: bool = False
    ) -> List[Dict]:
        """
        Detect prices in multiple images.
        
        Args:
            image_paths: List of image file paths
            return_crops: Whether to return cropped price regions
            
        Returns:
            List of detection results for each image
        """
        results = []
        for image_path in image_paths:
            result = self.detect_prices(image_path, return_crops)
            results.append(result)
        return results
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            'model_path': self.model_path,
            'confidence_threshold': self.confidence_threshold,
            'device': self.device,
            'model_type': 'YOLOv8',
            'task': 'price_detection'
        }

def create_ocr_ready_crops(
    detection_results: Dict,
    image_path: str,
    output_dir: str = "/app/output"
) -> List[str]:
    """
    Create cropped images ready for OCR processing.
    
    Args:
        detection_results: Results from price detection
        image_path: Path to original image
        output_dir: Directory to save cropped images
        
    Returns:
        List of paths to cropped images
    """
    if detection_results['total_detections'] == 0:
        return []
    
    # Load original image
    img = cv2.imread(image_path)
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    crop_paths = []
    base_name = Path(image_path).stem
    
    for i, detection in enumerate(detection_results['detections']):
        bbox = detection['bbox']
        x1, y1, x2, y2 = map(int, bbox)
        
        # Crop the price region
        crop = img[y1:y2, x1:x2]
        
        # Save cropped image
        crop_filename = f"{base_name}_price_{i+1}.png"
        crop_path = output_path / crop_filename
        cv2.imwrite(str(crop_path), crop)
        
        crop_paths.append(str(crop_path))
        logger.info(f"Saved crop {i+1} to: {crop_path}")
    
    return crop_paths

def main():
    """Example usage of the price detector."""
    # Initialize detector
    detector = PriceDetector(
        model_path=os.getenv('MODEL_PATH', '/app/models/price_detection_model.pt'),
        confidence_threshold=float(os.getenv('CONFIDENCE_THRESHOLD', '0.5')),
        device=os.getenv('DEVICE', 'cpu')
    )
    
    # Example: Detect prices in a single image
    image_path = os.getenv('INPUT_IMAGE', '/app/input/test_image.jpg')
    
    if os.path.exists(image_path):
        logger.info(f"Detecting prices in: {image_path}")
        
        # Detect prices
        results = detector.detect_prices(image_path, return_crops=True)
        
        # Print results
        logger.info(f"Found {results['total_detections']} price detections")
        
        # Create OCR-ready crops
        crop_paths = create_ocr_ready_crops(results, image_path)
        
        # Save results to JSON
        output_file = Path('/app/output') / 'detection_results.json'
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to: {output_file}")
        logger.info(f"OCR-ready crops saved: {crop_paths}")
        
    else:
        logger.warning(f"Input image not found: {image_path}")

if __name__ == "__main__":
    main()
