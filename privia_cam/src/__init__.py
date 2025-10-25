"""
PriviaCam - Intelligent Face Privacy System

A high-performance Python application that provides real-time video anonymization
with intelligent face recognition. Register trusted faces and automatically blur
everyone else for privacy protection.

Key Features:
- Real-time face detection and recognition
- Multiple blur effects (Gaussian, Pixelate, Mosaic)
- Encrypted local face database
- High-performance processing (30+ FPS)
- Interactive web interface
- Command-line tools

Author: PriviaCam Team
License: MIT
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "PriviaCam Team"
__email__ = "contact@priviacam.com"
__license__ = "MIT"

# Import main components for easy access
from .app import PriviaCamApp, main
from .config import get_config, get_config_manager
from .registry import get_registry, register_face_from_images, list_users, delete_user
from .detectors import get_detector_manager, detect_faces
from .matcher import get_recognition_engine, recognize_faces
from .blur_engine import get_blur_engine, BlurType
from .tracker import get_tracking_manager, update_tracking
from .utils import get_logger, get_performance_monitor

__all__ = [
    # Main application
    "PriviaCamApp",
    "main",
    
    # Configuration
    "get_config",
    "get_config_manager",
    
    # Face registry
    "get_registry",
    "register_face_from_images",
    "list_users",
    "delete_user",
    
    # Face detection
    "get_detector_manager",
    "detect_faces",
    
    # Face recognition
    "get_recognition_engine",
    "recognize_faces",
    
    # Blur engine
    "get_blur_engine",
    "BlurType",
    
    # Face tracking
    "get_tracking_manager",
    "update_tracking",
    
    # Utilities
    "get_logger",
    "get_performance_monitor",
]
