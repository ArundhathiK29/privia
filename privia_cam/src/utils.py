"""
Utility functions for PriviaCam.
Common helper functions, logging setup, and performance monitoring.
"""

import os
import sys
import time
import logging
import logging.handlers
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from functools import wraps
import numpy as np
import cv2
from contextlib import contextmanager
import threading
from queue import Queue, Empty
import json
import hashlib
import base64
from datetime import datetime, timedelta

from .config import get_config


def setup_logging() -> None:
    """Setup logging configuration based on config settings."""
    config = get_config()
    
    # Create logs directory if it doesn't exist
    log_dir = Path(config.logging.log_file).parent
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.logging.level.upper()))
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # File handler with rotation
    file_handler = logging.handlers.RotatingFileHandler(
        config.logging.log_file,
        maxBytes=config.logging.max_log_size,
        backupCount=config.logging.backup_count
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Set specific logger levels
    if not config.logging.log_detection:
        logging.getLogger('detection').setLevel(logging.WARNING)
    
    if not config.logging.log_recognition:
        logging.getLogger('recognition').setLevel(logging.WARNING)
    
    if not config.logging.log_performance:
        logging.getLogger('performance').setLevel(logging.WARNING)
    
    if not config.logging.log_security:
        logging.getLogger('security').setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get logger instance with proper configuration."""
    return logging.getLogger(name)


def ensure_directory(path: Union[str, Path]) -> None:
    """Ensure directory exists, create if it doesn't."""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent


def get_data_dir() -> Path:
    """Get the data directory path."""
    return get_project_root() / "data"


def get_models_dir() -> Path:
    """Get the models directory path."""
    return get_project_root() / "models"


def get_logs_dir() -> Path:
    """Get the logs directory path."""
    return get_project_root() / "logs"


class PerformanceMonitor:
    """Monitor and track performance metrics."""
    
    def __init__(self, window_size: int = 100):
        """
        Initialize performance monitor.
        
        Args:
            window_size: Number of samples to keep for moving average
        """
        self.window_size = window_size
        self.metrics: Dict[str, List[float]] = {}
        self.counters: Dict[str, int] = {}
        self.lock = threading.Lock()
    
    def start_timer(self, name: str) -> None:
        """Start timing an operation."""
        with self.lock:
            if name not in self.metrics:
                self.metrics[name] = []
            self.counters[f"{name}_start"] = time.time()
    
    def end_timer(self, name: str) -> float:
        """
        End timing an operation and return duration.
        
        Args:
            name: Timer name
            
        Returns:
            Duration in seconds
        """
        with self.lock:
            if f"{name}_start" not in self.counters:
                return 0.0
            
            duration = time.time() - self.counters[f"{name}_start"]
            
            if name not in self.metrics:
                self.metrics[name] = []
            
            self.metrics[name].append(duration)
            
            # Keep only recent samples
            if len(self.metrics[name]) > self.window_size:
                self.metrics[name] = self.metrics[name][-self.window_size:]
            
            return duration
    
    def increment_counter(self, name: str, value: int = 1) -> None:
        """Increment a counter."""
        with self.lock:
            if name not in self.counters:
                self.counters[name] = 0
            self.counters[name] += value
    
    def get_average_time(self, name: str) -> float:
        """Get average time for an operation."""
        with self.lock:
            if name not in self.metrics or not self.metrics[name]:
                return 0.0
            return sum(self.metrics[name]) / len(self.metrics[name])
    
    def get_counter(self, name: str) -> int:
        """Get counter value."""
        with self.lock:
            return self.counters.get(name, 0)
    
    def get_fps(self, name: str = "frame_processing") -> float:
        """Get FPS for frame processing."""
        avg_time = self.get_average_time(name)
        return 1.0 / avg_time if avg_time > 0 else 0.0
    
    def reset(self) -> None:
        """Reset all metrics."""
        with self.lock:
            self.metrics.clear()
            self.counters.clear()
    
    def get_summary(self) -> Dict[str, Any]:
        """Get performance summary."""
        with self.lock:
            summary = {}
            
            # Timing metrics
            for name, times in self.metrics.items():
                if times:
                    summary[f"{name}_avg"] = sum(times) / len(times)
                    summary[f"{name}_min"] = min(times)
                    summary[f"{name}_max"] = max(times)
                    summary[f"{name}_count"] = len(times)
            
            # Counter metrics
            for name, value in self.counters.items():
                if not name.endswith("_start"):
                    summary[f"{name}_total"] = value
            
            return summary


# Global performance monitor
_performance_monitor = PerformanceMonitor()


def get_performance_monitor() -> PerformanceMonitor:
    """Get global performance monitor instance."""
    return _performance_monitor


@contextmanager
def timer(name: str):
    """Context manager for timing operations."""
    _performance_monitor.start_timer(name)
    try:
        yield
    finally:
        _performance_monitor.end_timer(name)


def performance_timer(name: str):
    """Decorator for timing function execution."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with timer(name):
                return func(*args, **kwargs)
        return wrapper
    return decorator


class FrameBuffer:
    """Thread-safe frame buffer for video processing."""
    
    def __init__(self, max_size: int = 10):
        """
        Initialize frame buffer.
        
        Args:
            max_size: Maximum number of frames to store
        """
        self.buffer = Queue(maxsize=max_size)
        self.lock = threading.Lock()
    
    def put(self, frame: np.ndarray, metadata: Optional[Dict] = None) -> bool:
        """
        Put frame in buffer.
        
        Args:
            frame: Video frame
            metadata: Optional frame metadata
            
        Returns:
            True if frame was added, False if buffer is full
        """
        try:
            self.buffer.put_nowait((frame, metadata or {}))
            return True
        except:
            return False
    
    def get(self, timeout: Optional[float] = None) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
        """
        Get frame from buffer.
        
        Args:
            timeout: Timeout in seconds
            
        Returns:
            Tuple of (frame, metadata) or (None, None) if timeout
        """
        try:
            return self.buffer.get(timeout=timeout)
        except Empty:
            return None, None
    
    def clear(self) -> None:
        """Clear all frames from buffer."""
        while not self.buffer.empty():
            try:
                self.buffer.get_nowait()
            except Empty:
                break
    
    def size(self) -> int:
        """Get current buffer size."""
        return self.buffer.qsize()
    
    def is_empty(self) -> bool:
        """Check if buffer is empty."""
        return self.buffer.empty()
    
    def is_full(self) -> bool:
        """Check if buffer is full."""
        return self.buffer.full()


def resize_frame(frame: np.ndarray, target_size: Tuple[int, int], 
                interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """
    Resize frame to target size.
    
    Args:
        frame: Input frame
        target_size: Target (width, height)
        interpolation: OpenCV interpolation method
        
    Returns:
        Resized frame
    """
    return cv2.resize(frame, target_size, interpolation=interpolation)


def crop_face(frame: np.ndarray, bbox: Tuple[int, int, int, int], 
              padding: float = 0.2) -> np.ndarray:
    """
    Crop face region from frame with padding.
    
    Args:
        frame: Input frame
        bbox: Bounding box (x, y, width, height)
        padding: Padding factor (0.0 to 1.0)
        
    Returns:
        Cropped face region
    """
    x, y, w, h = bbox
    
    # Add padding
    pad_w = int(w * padding)
    pad_h = int(h * padding)
    
    # Calculate crop coordinates
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(frame.shape[1], x + w + pad_w)
    y2 = min(frame.shape[0], y + h + pad_h)
    
    return frame[y1:y2, x1:x2]


def calculate_iou(box1: Tuple[int, int, int, int], 
                 box2: Tuple[int, int, int, int]) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    
    Args:
        box1: First bounding box (x, y, width, height)
        box2: Second bounding box (x, y, width, height)
        
    Returns:
        IoU value between 0 and 1
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate intersection
    xi1 = max(x1, x2)
    yi1 = max(y1, y2)
    xi2 = min(x1 + w1, x2 + w2)
    yi2 = min(y1 + h1, y2 + h2)
    
    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0
    
    intersection = (xi2 - xi1) * (yi2 - yi1)
    union = w1 * h1 + w2 * h2 - intersection
    
    return intersection / union if union > 0 else 0.0


def calculate_centroid(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
    """
    Calculate centroid of bounding box.
    
    Args:
        bbox: Bounding box (x, y, width, height)
        
    Returns:
        Centroid coordinates (x, y)
    """
    x, y, w, h = bbox
    return (x + w // 2, y + h // 2)


def calculate_distance(p1: Tuple[int, int], p2: Tuple[int, int]) -> float:
    """
    Calculate Euclidean distance between two points.
    
    Args:
        p1: First point (x, y)
        p2: Second point (x, y)
        
    Returns:
        Distance
    """
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """
    Normalize embedding vector to unit length.
    
    Args:
        embedding: Input embedding vector
        
    Returns:
        Normalized embedding vector
    """
    norm = np.linalg.norm(embedding)
    return embedding / norm if norm > 0 else embedding


def calculate_cosine_similarity(embedding1: np.ndarray, 
                               embedding2: np.ndarray) -> float:
    """
    Calculate cosine similarity between two embeddings.
    
    Args:
        embedding1: First embedding vector
        embedding2: Second embedding vector
        
    Returns:
        Cosine similarity (-1 to 1)
    """
    # Normalize embeddings
    norm1 = np.linalg.norm(embedding1)
    norm2 = np.linalg.norm(embedding2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return np.dot(embedding1, embedding2) / (norm1 * norm2)


def hash_string(text: str) -> str:
    """
    Generate SHA-256 hash of string.
    
    Args:
        text: Input text
        
    Returns:
        Hexadecimal hash string
    """
    return hashlib.sha256(text.encode()).hexdigest()


def encode_base64(data: bytes) -> str:
    """
    Encode bytes to base64 string.
    
    Args:
        data: Input bytes
        
    Returns:
        Base64 encoded string
    """
    return base64.b64encode(data).decode('utf-8')


def decode_base64(data: str) -> bytes:
    """
    Decode base64 string to bytes.
    
    Args:
        data: Base64 encoded string
        
    Returns:
        Decoded bytes
    """
    return base64.b64decode(data.encode('utf-8'))


def save_json(data: Any, filepath: Union[str, Path]) -> None:
    """
    Save data to JSON file.
    
    Args:
        data: Data to save
        filepath: Output file path
    """
    ensure_directory(Path(filepath).parent)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, default=str)


def load_json(filepath: Union[str, Path]) -> Any:
    """
    Load data from JSON file.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def format_timestamp(timestamp: Optional[datetime] = None) -> str:
    """
    Format timestamp for display.
    
    Args:
        timestamp: Timestamp to format. If None, uses current time.
        
    Returns:
        Formatted timestamp string
    """
    if timestamp is None:
        timestamp = datetime.now()
    return timestamp.strftime('%Y-%m-%d %H:%M:%S')


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted duration string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def validate_image_file(filepath: Union[str, Path]) -> bool:
    """
    Validate if file is a valid image.
    
    Args:
        filepath: Path to image file
        
    Returns:
        True if valid image, False otherwise
    """
    try:
        img = cv2.imread(str(filepath))
        return img is not None
    except:
        return False


def get_file_size(filepath: Union[str, Path]) -> int:
    """
    Get file size in bytes.
    
    Args:
        filepath: Path to file
        
    Returns:
        File size in bytes
    """
    return Path(filepath).stat().st_size


def cleanup_old_files(directory: Union[str, Path], 
                     max_age_days: int = 30) -> int:
    """
    Clean up old files in directory.
    
    Args:
        directory: Directory to clean
        max_age_days: Maximum age in days
        
    Returns:
        Number of files deleted
    """
    directory = Path(directory)
    if not directory.exists():
        return 0
    
    cutoff_time = datetime.now() - timedelta(days=max_age_days)
    deleted_count = 0
    
    for file_path in directory.iterdir():
        if file_path.is_file():
            file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
            if file_time < cutoff_time:
                try:
                    file_path.unlink()
                    deleted_count += 1
                except:
                    pass
    
    return deleted_count


class RateLimiter:
    """Rate limiter for controlling operation frequency."""
    
    def __init__(self, max_operations: int, time_window: float):
        """
        Initialize rate limiter.
        
        Args:
            max_operations: Maximum operations allowed
            time_window: Time window in seconds
        """
        self.max_operations = max_operations
        self.time_window = time_window
        self.operations = []
        self.lock = threading.Lock()
    
    def is_allowed(self) -> bool:
        """
        Check if operation is allowed.
        
        Returns:
            True if operation is allowed, False otherwise
        """
        with self.lock:
            now = time.time()
            
            # Remove old operations
            self.operations = [op_time for op_time in self.operations 
                             if now - op_time < self.time_window]
            
            # Check if we can add new operation
            if len(self.operations) < self.max_operations:
                self.operations.append(now)
                return True
            
            return False
    
    def wait_time(self) -> float:
        """
        Get time to wait before next operation is allowed.
        
        Returns:
            Wait time in seconds
        """
        with self.lock:
            if len(self.operations) < self.max_operations:
                return 0.0
            
            oldest_operation = min(self.operations)
            return max(0.0, self.time_window - (time.time() - oldest_operation))


def create_thumbnail(image: np.ndarray, size: Tuple[int, int] = (150, 150)) -> np.ndarray:
    """
    Create thumbnail of image.
    
    Args:
        image: Input image
        size: Thumbnail size (width, height)
        
    Returns:
        Thumbnail image
    """
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def draw_text_with_background(image: np.ndarray, text: str, position: Tuple[int, int],
                             font_scale: float = 0.7, color: Tuple[int, int, int] = (255, 255, 255),
                             bg_color: Tuple[int, int, int] = (0, 0, 0), thickness: int = 2) -> np.ndarray:
    """
    Draw text with background rectangle.
    
    Args:
        image: Input image
        text: Text to draw
        position: Text position (x, y)
        font_scale: Font scale
        color: Text color (B, G, R)
        bg_color: Background color (B, G, R)
        thickness: Text thickness
        
    Returns:
        Image with text drawn
    """
    font = cv2.FONT_HERSHEY_SIMPLEX
    x, y = position
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    # Draw background rectangle
    cv2.rectangle(image, (x, y - text_height - baseline), 
                 (x + text_width, y + baseline), bg_color, -1)
    
    # Draw text
    cv2.putText(image, text, (x, y), font, font_scale, color, thickness)
    
    return image
