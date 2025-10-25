"""
Main application entry point for PriviaCam.
Provides CLI interface and coordinates all components.
"""

import sys
import argparse
import logging
import time
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Any
import asyncio
import threading
from queue import Queue, Empty

# Import PriviaCam components
from .config import get_config, get_config_manager, setup_logging
from .utils import get_logger, get_performance_monitor, PerformanceMonitor
from .registry import get_registry, register_face_from_images, list_users, delete_user
from .detectors import get_detector_manager, detect_faces
from .matcher import get_recognition_engine, recognize_faces
from .blur_engine import get_blur_engine, BlurType
from .tracker import get_tracking_manager, update_tracking, should_detect_faces
from .ui_streamlit import run_streamlit_app

logger = get_logger(__name__)


class PriviaCamApp:
    """Main PriviaCam application class."""
    
    def __init__(self):
        """Initialize PriviaCam application."""
        self.config = get_config()
        self.performance_monitor = get_performance_monitor()
        
        # Initialize components
        self.registry = get_registry()
        self.detector_manager = get_detector_manager()
        self.recognition_engine = get_recognition_engine()
        self.blur_engine = get_blur_engine()
        self.tracking_manager = get_tracking_manager()
        
        # Application state
        self.is_running = False
        self.camera = None
        self.frame_queue = Queue(maxsize=10)
        self.result_queue = Queue(maxsize=10)
        
        # Performance tracking
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0.0
        
        logger.info("PriviaCam application initialized")
    
    def register_user(self, name: str, image_paths: List[str]) -> bool:
        """
        Register a new user with face images.
        
        Args:
            name: User name
            image_paths: List of image file paths
            
        Returns:
            True if registration successful, False otherwise
        """
        logger.info(f"Registering user '{name}' with {len(image_paths)} images")
        
        # Validate image paths
        valid_paths = []
        for path in image_paths:
            if Path(path).exists():
                valid_paths.append(path)
            else:
                logger.warning(f"Image not found: {path}")
        
        if not valid_paths:
            logger.error("No valid image paths provided")
            return False
        
        # Register user
        success = register_face_from_images(name, valid_paths)
        
        if success:
            logger.info(f"Successfully registered user '{name}'")
        else:
            logger.error(f"Failed to register user '{name}'")
        
        return success
    
    def list_registered_users(self) -> List[Dict[str, Any]]:
        """
        List all registered users.
        
        Returns:
            List of user information dictionaries
        """
        users = list_users()
        logger.info(f"Found {len(users)} registered users")
        return users
    
    def delete_user(self, name: str) -> bool:
        """
        Delete a registered user.
        
        Args:
            name: User name to delete
            
        Returns:
            True if deletion successful, False otherwise
        """
        logger.info(f"Deleting user '{name}'")
        success = delete_user(name)
        
        if success:
            logger.info(f"Successfully deleted user '{name}'")
        else:
            logger.error(f"Failed to delete user '{name}'")
        
        return success
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dictionary with database statistics
        """
        return self.registry.get_database_stats()
    
    def run_camera_demo(self, camera_id: int = 0, display: bool = True) -> None:
        """
        Run camera demo with face detection and blurring.
        
        Args:
            camera_id: Camera device ID
            display: Whether to display video window
        """
        logger.info(f"Starting camera demo with camera {camera_id}")
        
        # Initialize camera
        self.camera = cv2.VideoCapture(camera_id)
        if not self.camera.isOpened():
            logger.error(f"Failed to open camera {camera_id}")
            return
        
        # Set camera properties
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.width)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.height)
        self.camera.set(cv2.CAP_PROP_FPS, self.config.camera.fps)
        
        self.is_running = True
        
        try:
            while self.is_running:
                # Capture frame
                ret, frame = self.camera.read()
                if not ret:
                    logger.warning("Failed to capture frame")
                    continue
                
                # Process frame
                processed_frame = self._process_frame(frame)
                
                # Display frame
                if display:
                    self._display_frame(processed_frame)
                
                # Check for exit key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                # Update FPS
                self._update_fps()
        
        except KeyboardInterrupt:
            logger.info("Camera demo interrupted by user")
        
        finally:
            self._cleanup_camera()
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame for face detection and blurring.
        
        Args:
            frame: Input frame
            
        Returns:
            Processed frame
        """
        with self.performance_monitor.timer("frame_processing"):
            # Resize frame for detection if needed
            detection_frame = frame.copy()
            if self.config.performance.input_resolution != [frame.shape[1], frame.shape[0]]:
                target_size = tuple(self.config.performance.input_resolution)
                detection_frame = cv2.resize(frame, target_size)
            
            # Detect faces (only on certain frames for performance)
            detections = []
            match_results = []
            
            if should_detect_faces():
                detections = detect_faces(detection_frame)
                
                if detections:
                    # Recognize faces
                    match_results = recognize_faces(detection_frame, detections)
            
            # Update tracking
            tracked_faces = update_tracking(detections, match_results)
            
            # Apply blurring
            processed_frame = self._apply_blurring(frame, tracked_faces)
            
            # Add overlay information
            processed_frame = self._add_overlay(processed_frame, tracked_faces)
            
            return processed_frame
    
    def _apply_blurring(self, frame: np.ndarray, tracked_faces) -> np.ndarray:
        """
        Apply blurring to faces that should be anonymized.
        
        Args:
            frame: Input frame
            tracked_faces: List of tracked faces
            
        Returns:
            Frame with blurring applied
        """
        processed_frame = frame.copy()
        
        # Get faces to blur
        blur_bboxes = self.tracking_manager.get_tracked_faces_for_blur()
        
        if blur_bboxes:
            # Apply blur to all faces that should be anonymized
            blur_type = BlurType(self.config.blur.default_type)
            intensity = self.config.blur.default_intensity
            
            processed_frame = self.blur_engine.apply_multiple_blurs(
                processed_frame, blur_bboxes, blur_type, intensity
            )
        
        return processed_frame
    
    def _add_overlay(self, frame: np.ndarray, tracked_faces) -> np.ndarray:
        """
        Add information overlay to frame.
        
        Args:
            frame: Input frame
            tracked_faces: List of tracked faces
            
        Returns:
            Frame with overlay information
        """
        overlay_frame = frame.copy()
        
        # Add FPS information
        if self.config.ui.show_fps:
            fps_text = f"FPS: {self.current_fps:.1f}"
            cv2.putText(overlay_frame, fps_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add face count
        if self.config.ui.show_face_count:
            face_count = len(tracked_faces)
            count_text = f"Faces: {face_count}"
            cv2.putText(overlay_frame, count_text, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add face information
        for i, face in enumerate(tracked_faces):
            x, y, w, h = face.bbox
            
            # Draw bounding box
            color = (0, 255, 0) if face.is_match else (0, 0, 255)
            cv2.rectangle(overlay_frame, (x, y), (x + w, y + h), color, 2)
            
            # Add label
            if face.user_name:
                label = f"{face.user_name} ({face.similarity:.2f})"
            else:
                label = f"Unknown ({face.confidence:.2f})"
            
            cv2.putText(overlay_frame, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return overlay_frame
    
    def _display_frame(self, frame: np.ndarray) -> None:
        """Display frame in window."""
        cv2.imshow('PriviaCam - Face Privacy System', frame)
    
    def _update_fps(self) -> None:
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time
    
    def _cleanup_camera(self) -> None:
        """Clean up camera resources."""
        self.is_running = False
        if self.camera:
            self.camera.release()
        cv2.destroyAllWindows()
        logger.info("Camera demo cleanup completed")
    
    def run_streamlit(self, port: int = 8501, host: str = "localhost") -> None:
        """
        Run Streamlit web interface.
        
        Args:
            port: Port to run on
            host: Host to bind to
        """
        logger.info(f"Starting Streamlit interface on {host}:{port}")
        run_streamlit_app(port=port, host=host)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        return {
            'fps': self.current_fps,
            'performance_monitor': self.performance_monitor.get_summary(),
            'detector_info': self.detector_manager.get_detector_info(),
            'tracking_stats': self.tracking_manager.get_performance_stats(),
            'recognition_stats': self.recognition_engine.get_recognition_stats()
        }


def main():
    """Main entry point for CLI."""
    # Setup logging
    setup_logging()
    logger = get_logger(__name__)
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="PriviaCam - Intelligent Face Privacy System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Register a new user
  python app.py register john /path/to/images/
  
  # List registered users
  python app.py list
  
  # Delete a user
  python app.py delete john
  
  # Run camera demo
  python app.py run
  
  # Run Streamlit interface
  python app.py streamlit
  
  # Get database statistics
  python app.py stats
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Register command
    register_parser = subparsers.add_parser('register', help='Register a new user')
    register_parser.add_argument('name', help='User name')
    register_parser.add_argument('images', nargs='+', help='Image file paths')
    
    # List command
    list_parser = subparsers.add_parser('list', help='List registered users')
    
    # Delete command
    delete_parser = subparsers.add_parser('delete', help='Delete a user')
    delete_parser.add_argument('name', help='User name to delete')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run camera demo')
    run_parser.add_argument('--camera', type=int, default=0, help='Camera device ID')
    run_parser.add_argument('--no-display', action='store_true', help='Disable video display')
    
    # Streamlit command
    streamlit_parser = subparsers.add_parser('streamlit', help='Run Streamlit interface')
    streamlit_parser.add_argument('--port', type=int, default=8501, help='Port to run on')
    streamlit_parser.add_argument('--host', default='localhost', help='Host to bind to')
    
    # Stats command
    stats_parser = subparsers.add_parser('stats', help='Show database statistics')
    
    # Parse arguments
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize application
    try:
        app = PriviaCamApp()
    except Exception as e:
        logger.error(f"Failed to initialize application: {e}")
        return 1
    
    # Execute command
    try:
        if args.command == 'register':
            success = app.register_user(args.name, args.images)
            return 0 if success else 1
        
        elif args.command == 'list':
            users = app.list_registered_users()
            if users:
                print(f"\nRegistered Users ({len(users)}):")
                print("-" * 50)
                for user in users:
                    print(f"Name: {user['name']}")
                    print(f"Confidence: {user['confidence']:.3f}")
                    print(f"Created: {user['created_at']}")
                    print("-" * 50)
            else:
                print("No registered users found.")
            return 0
        
        elif args.command == 'delete':
            success = app.delete_user(args.name)
            return 0 if success else 1
        
        elif args.command == 'run':
            app.run_camera_demo(
                camera_id=args.camera,
                display=not args.no_display
            )
            return 0
        
        elif args.command == 'streamlit':
            app.run_streamlit(port=args.port, host=args.host)
            return 0
        
        elif args.command == 'stats':
            stats = app.get_database_stats()
            print(f"\nDatabase Statistics:")
            print("-" * 30)
            print(f"Users: {stats.get('user_count', 0)}")
            print(f"Images: {stats.get('image_count', 0)}")
            print(f"Database Size: {stats.get('database_size_mb', 0):.2f} MB")
            return 0
        
        else:
            logger.error(f"Unknown command: {args.command}")
            return 1
    
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        return 0
    
    except Exception as e:
        logger.error(f"Error executing command: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
