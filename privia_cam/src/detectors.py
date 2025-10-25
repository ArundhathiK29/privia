"""
Face detection system for PriviaCam.
Supports MediaPipe and OpenCV DNN detectors with fallback mechanisms.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import List, Tuple, Optional, Dict, Any
import logging
import time
from pathlib import Path
import onnxruntime as ort

from .config import get_config
from .utils import get_logger, get_models_dir, performance_timer

logger = get_logger(__name__)


class FaceDetectionResult:
    """Represents a face detection result."""
    
    def __init__(self, bbox: Tuple[int, int, int, int], confidence: float, 
                 landmarks: Optional[List[Tuple[int, int]]] = None):
        """
        Initialize face detection result.
        
        Args:
            bbox: Bounding box (x, y, width, height)
            confidence: Detection confidence (0.0 to 1.0)
            landmarks: Optional facial landmarks
        """
        self.bbox = bbox
        self.confidence = confidence
        self.landmarks = landmarks or []
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'bbox': self.bbox,
            'confidence': self.confidence,
            'landmarks': self.landmarks
        }
    
    @property
    def x(self) -> int:
        """Get x coordinate."""
        return self.bbox[0]
    
    @property
    def y(self) -> int:
        """Get y coordinate."""
        return self.bbox[1]
    
    @property
    def width(self) -> int:
        """Get width."""
        return self.bbox[2]
    
    @property
    def height(self) -> int:
        """Get height."""
        return self.bbox[3]
    
    @property
    def center(self) -> Tuple[int, int]:
        """Get center coordinates."""
        return (self.x + self.width // 2, self.y + self.height // 2)
    
    @property
    def area(self) -> int:
        """Get bounding box area."""
        return self.width * self.height


class BaseDetector:
    """Base class for face detectors."""
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize base detector.
        
        Args:
            confidence_threshold: Minimum confidence for detections
        """
        self.confidence_threshold = confidence_threshold
        self.is_initialized = False
    
    def initialize(self) -> bool:
        """
        Initialize the detector.
        
        Returns:
            True if initialization successful, False otherwise
        """
        raise NotImplementedError
    
    def detect_faces(self, image: np.ndarray) -> List[FaceDetectionResult]:
        """
        Detect faces in image.
        
        Args:
            image: Input image
            
        Returns:
            List of face detection results
        """
        raise NotImplementedError
    
    def cleanup(self) -> None:
        """Clean up detector resources."""
        pass


class MediaPipeDetector(BaseDetector):
    """MediaPipe face detection implementation."""
    
    def __init__(self, confidence_threshold: float = 0.5, 
                 model_selection: int = 0, min_detection_confidence: float = 0.5):
        """
        Initialize MediaPipe detector.
        
        Args:
            confidence_threshold: Minimum confidence for detections
            model_selection: Model selection (0 for short-range, 1 for full-range)
            min_detection_confidence: MediaPipe detection confidence threshold
        """
        super().__init__(confidence_threshold)
        self.model_selection = model_selection
        self.min_detection_confidence = min_detection_confidence
        self.mp_face_detection = None
        self.face_detection = None
    
    def initialize(self) -> bool:
        """Initialize MediaPipe face detection."""
        try:
            self.mp_face_detection = mp.solutions.face_detection
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=self.model_selection,
                min_detection_confidence=self.min_detection_confidence
            )
            self.is_initialized = True
            logger.info("MediaPipe face detector initialized successfully")
            return True
        except Exception as e:
            logger.error(f"Error initializing MediaPipe detector: {e}")
            return False
    
    @performance_timer("mediapipe_detection")
    def detect_faces(self, image: np.ndarray) -> List[FaceDetectionResult]:
        """Detect faces using MediaPipe."""
        if not self.is_initialized:
            logger.warning("MediaPipe detector not initialized")
            return []
        
        try:
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            results = self.face_detection.process(rgb_image)
            
            detections = []
            if results.detections:
                h, w = image.shape[:2]
                
                for detection in results.detections:
                    # Get bounding box
                    bbox = detection.location_data.relative_bounding_box
                    
                    # Convert to absolute coordinates
                    x = int(bbox.xmin * w)
                    y = int(bbox.ymin * h)
                    width = int(bbox.width * w)
                    height = int(bbox.height * h)
                    
                    # Ensure coordinates are within image bounds
                    x = max(0, x)
                    y = max(0, y)
                    width = min(width, w - x)
                    height = min(height, h - y)
                    
                    # Skip if face is too small
                    if width < 20 or height < 20:
                        continue
                    
                    # Get confidence
                    confidence = detection.score[0]
                    
                    # Filter by confidence threshold
                    if confidence >= self.confidence_threshold:
                        detections.append(FaceDetectionResult(
                            bbox=(x, y, width, height),
                            confidence=confidence
                        ))
            
            return detections
            
        except Exception as e:
            logger.error(f"Error in MediaPipe face detection: {e}")
            return []
    
    def cleanup(self) -> None:
        """Clean up MediaPipe resources."""
        if self.face_detection:
            self.face_detection.close()
            self.face_detection = None
        self.is_initialized = False


class OpenCVDNNDetector(BaseDetector):
    """OpenCV DNN face detection implementation."""
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize OpenCV DNN detector.
        
        Args:
            confidence_threshold: Minimum confidence for detections
        """
        super().__init__(confidence_threshold)
        self.net = None
        self.input_size = (300, 300)
        self.mean_values = (104, 117, 123)
    
    def initialize(self) -> bool:
        """Initialize OpenCV DNN detector."""
        try:
            config = get_config()
            models_dir = get_models_dir()
            
            # Model file paths
            prototxt_path = models_dir / config.models.opencv_prototxt
            weights_path = models_dir / config.models.opencv_weights
            
            # Check if model files exist
            if not prototxt_path.exists() or not weights_path.exists():
                logger.warning(f"OpenCV DNN model files not found. Expected:")
                logger.warning(f"  Prototxt: {prototxt_path}")
                logger.warning(f"  Weights: {weights_path}")
                logger.warning("Please download the OpenCV face detection model files.")
                return False
            
            # Load the model
            self.net = cv2.dnn.readNetFromTensorflow(str(weights_path), str(prototxt_path))
            
            # Set backend and target (try GPU if available)
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                logger.info("OpenCV DNN detector using CUDA backend")
            except:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                logger.info("OpenCV DNN detector using CPU backend")
            
            self.is_initialized = True
            logger.info("OpenCV DNN face detector initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing OpenCV DNN detector: {e}")
            return False
    
    @performance_timer("opencv_dnn_detection")
    def detect_faces(self, image: np.ndarray) -> List[FaceDetectionResult]:
        """Detect faces using OpenCV DNN."""
        if not self.is_initialized:
            logger.warning("OpenCV DNN detector not initialized")
            return []
        
        try:
            h, w = image.shape[:2]
            
            # Create blob from image
            blob = cv2.dnn.blobFromImage(
                image, 1.0, self.input_size, self.mean_values, swapRB=True, crop=False
            )
            
            # Set input and run inference
            self.net.setInput(blob)
            detections = self.net.forward()
            
            results = []
            
            # Process detections
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                
                if confidence >= self.confidence_threshold:
                    # Get bounding box coordinates
                    x1 = int(detections[0, 0, i, 3] * w)
                    y1 = int(detections[0, 0, i, 4] * h)
                    x2 = int(detections[0, 0, i, 5] * w)
                    y2 = int(detections[0, 0, i, 6] * h)
                    
                    # Ensure coordinates are within image bounds
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(x2, w)
                    y2 = min(y2, h)
                    
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Skip if face is too small
                    if width < 20 or height < 20:
                        continue
                    
                    results.append(FaceDetectionResult(
                        bbox=(x1, y1, width, height),
                        confidence=confidence
                    ))
            
            return results
            
        except Exception as e:
            logger.error(f"Error in OpenCV DNN face detection: {e}")
            return []


class InsightFaceDetector(BaseDetector):
    """InsightFace ONNX model detector."""
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize InsightFace detector.
        
        Args:
            confidence_threshold: Minimum confidence for detections
        """
        super().__init__(confidence_threshold)
        self.session = None
        self.input_name = None
        self.output_names = None
    
    def initialize(self) -> bool:
        """Initialize InsightFace ONNX detector."""
        try:
            config = get_config()
            models_dir = get_models_dir()
            
            # Model file path
            model_path = models_dir / config.models.insightface_model
            
            if not model_path.exists():
                logger.warning(f"InsightFace model file not found: {model_path}")
                logger.warning("Please download the InsightFace ONNX model.")
                return False
            
            # Create ONNX Runtime session
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            self.session = ort.InferenceSession(str(model_path), providers=providers)
            
            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [output.name for output in self.session.get_outputs()]
            
            self.is_initialized = True
            logger.info("InsightFace ONNX detector initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing InsightFace detector: {e}")
            return False
    
    @performance_timer("insightface_detection")
    def detect_faces(self, image: np.ndarray) -> List[FaceDetectionResult]:
        """Detect faces using InsightFace ONNX model."""
        if not self.is_initialized:
            logger.warning("InsightFace detector not initialized")
            return []
        
        try:
            # Preprocess image
            input_image = self._preprocess_image(image)
            
            # Run inference
            outputs = self.session.run(self.output_names, {self.input_name: input_image})
            
            # Process outputs (this is a simplified version)
            # The actual implementation would depend on the specific InsightFace model
            results = []
            
            # Note: This is a placeholder implementation
            # Real InsightFace models have different output formats
            logger.warning("InsightFace detector not fully implemented")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in InsightFace detection: {e}")
            return []
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for InsightFace model."""
        # Resize to model input size
        resized = cv2.resize(image, (112, 112))
        
        # Normalize
        normalized = resized.astype(np.float32) / 255.0
        
        # Add batch dimension
        return np.expand_dims(normalized, axis=0)


class FaceDetectorManager:
    """Manages multiple face detectors with fallback mechanisms."""
    
    def __init__(self):
        """Initialize detector manager."""
        self.config = get_config()
        self.detectors: Dict[str, BaseDetector] = {}
        self.primary_detector: Optional[str] = None
        self.fallback_detector: Optional[str] = None
        self.initialization_attempted = False
    
    def initialize(self) -> bool:
        """Initialize all available detectors."""
        if self.initialization_attempted:
            return len(self.detectors) > 0
        
        self.initialization_attempted = True
        
        # Initialize primary detector
        primary_name = self.config.detection.primary_detector
        if self._initialize_detector(primary_name):
            self.primary_detector = primary_name
            logger.info(f"Primary detector '{primary_name}' initialized successfully")
        
        # Initialize fallback detector
        fallback_name = self.config.detection.fallback_detector
        if fallback_name != primary_name and self._initialize_detector(fallback_name):
            self.fallback_detector = fallback_name
            logger.info(f"Fallback detector '{fallback_name}' initialized successfully")
        
        # If no detectors initialized, try to initialize any available detector
        if not self.detectors:
            logger.warning("No primary or fallback detectors initialized, trying all available detectors")
            for detector_name in ["mediapipe", "opencv_dnn", "insightface"]:
                if self._initialize_detector(detector_name):
                    if not self.primary_detector:
                        self.primary_detector = detector_name
                    elif not self.fallback_detector:
                        self.fallback_detector = detector_name
                    break
        
        success = len(self.detectors) > 0
        if success:
            logger.info(f"Face detector manager initialized with {len(self.detectors)} detector(s)")
        else:
            logger.error("Failed to initialize any face detectors")
        
        return success
    
    def _initialize_detector(self, detector_name: str) -> bool:
        """Initialize a specific detector."""
        try:
            if detector_name == "mediapipe":
                detector = MediaPipeDetector(
                    confidence_threshold=self.config.detection.confidence_threshold
                )
            elif detector_name == "opencv_dnn":
                detector = OpenCVDNNDetector(
                    confidence_threshold=self.config.detection.confidence_threshold
                )
            elif detector_name == "insightface":
                detector = InsightFaceDetector(
                    confidence_threshold=self.config.detection.confidence_threshold
                )
            else:
                logger.warning(f"Unknown detector type: {detector_name}")
                return False
            
            if detector.initialize():
                self.detectors[detector_name] = detector
                return True
            else:
                logger.warning(f"Failed to initialize {detector_name} detector")
                return False
                
        except Exception as e:
            logger.error(f"Error initializing {detector_name} detector: {e}")
            return False
    
    @performance_timer("face_detection")
    def detect_faces(self, image: np.ndarray) -> List[FaceDetectionResult]:
        """
        Detect faces using available detectors.
        
        Args:
            image: Input image
            
        Returns:
            List of face detection results
        """
        if not self.detectors:
            logger.warning("No detectors available")
            return []
        
        # Try primary detector first
        if self.primary_detector and self.primary_detector in self.detectors:
            try:
                results = self.detectors[self.primary_detector].detect_faces(image)
                if results:
                    return results
            except Exception as e:
                logger.warning(f"Primary detector failed: {e}")
        
        # Try fallback detector
        if self.fallback_detector and self.fallback_detector in self.detectors:
            try:
                results = self.detectors[self.fallback_detector].detect_faces(image)
                if results:
                    return results
            except Exception as e:
                logger.warning(f"Fallback detector failed: {e}")
        
        # Try any available detector
        for detector_name, detector in self.detectors.items():
            if detector_name != self.primary_detector and detector_name != self.fallback_detector:
                try:
                    results = detector.detect_faces(image)
                    if results:
                        return results
                except Exception as e:
                    logger.warning(f"Detector {detector_name} failed: {e}")
        
        return []
    
    def get_detector_info(self) -> Dict[str, Any]:
        """Get information about available detectors."""
        return {
            'available_detectors': list(self.detectors.keys()),
            'primary_detector': self.primary_detector,
            'fallback_detector': self.fallback_detector,
            'detector_count': len(self.detectors)
        }
    
    def cleanup(self) -> None:
        """Clean up all detectors."""
        for detector in self.detectors.values():
            detector.cleanup()
        self.detectors.clear()
        self.primary_detector = None
        self.fallback_detector = None
        self.initialization_attempted = False


# Global detector manager instance
_detector_manager: Optional[FaceDetectorManager] = None


def get_detector_manager() -> FaceDetectorManager:
    """Get global detector manager instance."""
    global _detector_manager
    if _detector_manager is None:
        _detector_manager = FaceDetectorManager()
        _detector_manager.initialize()
    return _detector_manager


def detect_faces(image: np.ndarray) -> List[FaceDetectionResult]:
    """
    Convenience function to detect faces in image.
    
    Args:
        image: Input image
        
    Returns:
        List of face detection results
    """
    manager = get_detector_manager()
    return manager.detect_faces(image)


def cleanup_detectors() -> None:
    """Clean up all detectors."""
    global _detector_manager
    if _detector_manager is not None:
        _detector_manager.cleanup()
        _detector_manager = None
