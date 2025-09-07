#!/usr/bin/env python3
"""
Test script for Docker integration with price detection service
"""

import requests
import json
import time
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DockerIntegrationTester:
    """Test the Docker integration with price detection service."""
    
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def test_health_check(self):
        """Test the health check endpoint."""
        logger.info("Testing health check...")
        try:
            response = self.session.get(f"{self.base_url}/health")
            if response.status_code == 200:
                data = response.json()
                logger.info("✅ Health check passed")
                logger.info(f"Model info: {data.get('model_info', {})}")
                return True
            else:
                logger.error(f"❌ Health check failed: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"❌ Health check error: {e}")
            return False
    
    def test_model_info(self):
        """Test the model info endpoint."""
        logger.info("Testing model info...")
        try:
            response = self.session.get(f"{self.base_url}/model-info")
            if response.status_code == 200:
                data = response.json()
                logger.info("✅ Model info retrieved")
                logger.info(f"Model path: {data.get('model_path')}")
                logger.info(f"Confidence threshold: {data.get('confidence_threshold')}")
                return True
            else:
                logger.error(f"❌ Model info failed: {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"❌ Model info error: {e}")
            return False
    
    def test_single_detection(self, image_path):
        """Test single image detection."""
        logger.info(f"Testing single detection with: {image_path}")
        
        if not Path(image_path).exists():
            logger.error(f"❌ Image not found: {image_path}")
            return False
        
        try:
            with open(image_path, 'rb') as f:
                files = {'file': f}
                response = self.session.post(
                    f"{self.base_url}/detect",
                    files=files,
                    params={'confidence_threshold': 0.5, 'return_crops': True}
                )
            
            if response.status_code == 200:
                data = response.json()
                logger.info("✅ Single detection successful")
                logger.info(f"Detections: {data.get('total_detections')}")
                logger.info(f"Message: {data.get('message')}")
                return True
            else:
                logger.error(f"❌ Single detection failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return False
        except Exception as e:
            logger.error(f"❌ Single detection error: {e}")
            return False
    
    def test_ocr_integration(self, image_path):
        """Test OCR integration endpoint."""
        logger.info(f"Testing OCR integration with: {image_path}")
        
        if not Path(image_path).exists():
            logger.error(f"❌ Image not found: {image_path}")
            return False
        
        try:
            with open(image_path, 'rb') as f:
                files = {'file': f}
                response = self.session.post(
                    f"{self.base_url}/ocr-integration",
                    files=files,
                    params={'confidence_threshold': 0.5}
                )
            
            if response.status_code == 200:
                data = response.json()
                logger.info("✅ OCR integration successful")
                logger.info(f"Detections: {data.get('total_detections')}")
                logger.info(f"OCR crops: {len(data.get('ocr_crops', []))}")
                logger.info(f"Message: {data.get('message')}")
                return True
            else:
                logger.error(f"❌ OCR integration failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return False
        except Exception as e:
            logger.error(f"❌ OCR integration error: {e}")
            return False
    
    def test_batch_detection(self, image_paths):
        """Test batch detection."""
        logger.info(f"Testing batch detection with {len(image_paths)} images")
        
        # Check if images exist
        valid_paths = [p for p in image_paths if Path(p).exists()]
        if not valid_paths:
            logger.error("❌ No valid images found for batch testing")
            return False
        
        try:
            files = []
            for i, image_path in enumerate(valid_paths[:3]):  # Test with max 3 images
                files.append(('files', (f'test_image_{i}.jpg', open(image_path, 'rb'), 'image/jpeg')))
            
            response = self.session.post(
                f"{self.base_url}/detect-batch",
                files=files,
                params={'confidence_threshold': 0.5, 'return_crops': False}
            )
            
            # Close file handles
            for _, (_, file_handle, _) in files:
                file_handle.close()
            
            if response.status_code == 200:
                data = response.json()
                logger.info("✅ Batch detection successful")
                logger.info(f"Total images processed: {data.get('total_images')}")
                return True
            else:
                logger.error(f"❌ Batch detection failed: {response.status_code}")
                logger.error(f"Response: {response.text}")
                return False
        except Exception as e:
            logger.error(f"❌ Batch detection error: {e}")
            return False
    
    def run_all_tests(self):
        """Run all integration tests."""
        logger.info("🧪 Starting Docker integration tests...")
        
        tests = [
            ("Health Check", self.test_health_check),
            ("Model Info", self.test_model_info),
        ]
        
        # Add detection tests if test images are available
        test_images = list(Path("test_images").glob("*.jpg")) + list(Path("test_images").glob("*.png"))
        if test_images:
            test_image = str(test_images[0])
            tests.extend([
                ("Single Detection", lambda: self.test_single_detection(test_image)),
                ("OCR Integration", lambda: self.test_ocr_integration(test_image)),
                ("Batch Detection", lambda: self.test_batch_detection([str(p) for p in test_images[:3]]))
            ])
        else:
            logger.warning("⚠️  No test images found in test_images/ directory")
        
        # Run tests
        passed = 0
        total = len(tests)
        
        for test_name, test_func in tests:
            logger.info(f"\n{'='*50}")
            logger.info(f"Running: {test_name}")
            logger.info(f"{'='*50}")
            
            try:
                if test_func():
                    passed += 1
                    logger.info(f"✅ {test_name} PASSED")
                else:
                    logger.error(f"❌ {test_name} FAILED")
            except Exception as e:
                logger.error(f"❌ {test_name} ERROR: {e}")
        
        # Summary
        logger.info(f"\n{'='*50}")
        logger.info("TEST SUMMARY")
        logger.info(f"{'='*50}")
        logger.info(f"Passed: {passed}/{total}")
        logger.info(f"Success rate: {passed/total*100:.1f}%")
        
        if passed == total:
            logger.info("🎉 All tests passed! Docker integration is working correctly.")
        else:
            logger.error("❌ Some tests failed. Check the logs above for details.")
        
        return passed == total

def main():
    """Main function to run integration tests."""
    # Wait for service to be ready
    logger.info("⏳ Waiting for service to be ready...")
    time.sleep(5)
    
    # Run tests
    tester = DockerIntegrationTester()
    success = tester.run_all_tests()
    
    if success:
        logger.info("\n🚀 Docker integration is ready for production use!")
        logger.info("You can now integrate this service with your OCR solution.")
    else:
        logger.error("\n❌ Docker integration needs attention before production use.")
        exit(1)

if __name__ == "__main__":
    main()
