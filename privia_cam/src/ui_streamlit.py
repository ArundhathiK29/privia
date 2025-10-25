"""
Streamlit web interface for PriviaCam.
Provides interactive dashboard for face registration and real-time privacy protection.
"""

import streamlit as st
import cv2
import numpy as np
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import asyncio
import threading
from queue import Queue, Empty
import json

# Import PriviaCam components
from .config import get_config, get_config_manager
from .utils import get_logger, get_performance_monitor
from .registry import get_registry, register_face_from_images, list_users, delete_user
from .detectors import get_detector_manager, detect_faces
from .matcher import get_recognition_engine, recognize_faces
from .blur_engine import get_blur_engine, BlurType
from .tracker import get_tracking_manager, update_tracking, should_detect_faces

logger = get_logger(__name__)


class StreamlitApp:
    """Streamlit application for PriviaCam."""
    
    def __init__(self):
        """Initialize Streamlit app."""
        self.config = get_config()
        self.performance_monitor = get_performance_monitor()
        
        # Initialize components
        self.registry = get_registry()
        self.detector_manager = get_detector_manager()
        self.recognition_engine = get_recognition_engine()
        self.blur_engine = get_blur_engine()
        self.tracking_manager = get_tracking_manager()
        
        # Camera state
        self.camera = None
        self.is_camera_running = False
        
        # Performance tracking
        self.fps_counter = 0
        self.last_fps_time = time.time()
        self.current_fps = 0.0
        
        # Initialize session state
        self._init_session_state()
    
    def _init_session_state(self):
        """Initialize Streamlit session state."""
        if 'blur_type' not in st.session_state:
            st.session_state.blur_type = self.config.blur.default_type
        
        if 'blur_intensity' not in st.session_state:
            st.session_state.blur_intensity = self.config.blur.default_intensity
        
        if 'show_fps' not in st.session_state:
            st.session_state.show_fps = self.config.ui.show_fps
        
        if 'show_face_count' not in st.session_state:
            st.session_state.show_face_count = self.config.ui.show_face_count
        
        if 'show_confidence' not in st.session_state:
            st.session_state.show_confidence = self.config.ui.show_confidence
        
        if 'camera_device' not in st.session_state:
            st.session_state.camera_device = self.config.camera.device_id
    
    def run(self):
        """Run the Streamlit application."""
        st.set_page_config(
            page_title="PriviaCam - Face Privacy System",
            page_icon="🔒",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Main title
        st.title("🔒 PriviaCam - Intelligent Face Privacy System")
        st.markdown("Real-time face anonymization with trusted face recognition")
        
        # Sidebar
        self._render_sidebar()
        
        # Main content
        tab1, tab2, tab3, tab4 = st.tabs(["🎥 Live Camera", "👤 User Management", "⚙️ Settings", "📊 Statistics"])
        
        with tab1:
            self._render_camera_tab()
        
        with tab2:
            self._render_user_management_tab()
        
        with tab3:
            self._render_settings_tab()
        
        with tab4:
            self._render_statistics_tab()
    
    def _render_sidebar(self):
        """Render sidebar controls."""
        st.sidebar.header("🎛️ Controls")
        
        # Blur settings
        st.sidebar.subheader("Blur Settings")
        blur_type = st.sidebar.selectbox(
            "Blur Type",
            options=self.blur_engine.get_available_blur_types(),
            index=self.blur_engine.get_available_blur_types().index(st.session_state.blur_type)
        )
        st.session_state.blur_type = blur_type
        
        blur_intensity = st.sidebar.slider(
            "Blur Intensity",
            min_value=self.config.blur.min_intensity,
            max_value=self.config.blur.max_intensity,
            value=st.session_state.blur_intensity,
            step=1
        )
        st.session_state.blur_intensity = blur_intensity
        
        # Display settings
        st.sidebar.subheader("Display Settings")
        st.session_state.show_fps = st.sidebar.checkbox("Show FPS", value=st.session_state.show_fps)
        st.session_state.show_face_count = st.sidebar.checkbox("Show Face Count", value=st.session_state.show_face_count)
        st.session_state.show_confidence = st.sidebar.checkbox("Show Confidence", value=st.session_state.show_confidence)
        
        # Camera settings
        st.sidebar.subheader("Camera Settings")
        camera_device = st.sidebar.number_input(
            "Camera Device ID",
            min_value=0,
            max_value=10,
            value=st.session_state.camera_device,
            step=1
        )
        st.session_state.camera_device = camera_device
        
        # Quick actions
        st.sidebar.subheader("Quick Actions")
        if st.sidebar.button("🔄 Reset Tracking"):
            self.tracking_manager.reset()
            st.success("Tracking reset successfully!")
        
        if st.sidebar.button("📊 Clear Statistics"):
            self.recognition_engine.reset_stats()
            st.success("Statistics cleared!")
    
    def _render_camera_tab(self):
        """Render live camera tab."""
        st.header("🎥 Live Camera Feed")
        
        # Camera controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("▶️ Start Camera", disabled=self.is_camera_running):
                self._start_camera()
        
        with col2:
            if st.button("⏹️ Stop Camera", disabled=not self.is_camera_running):
                self._stop_camera()
        
        with col3:
            if st.button("📸 Capture Frame"):
                self._capture_frame()
        
        # Camera feed
        if self.is_camera_running:
            self._render_camera_feed()
        else:
            st.info("Click 'Start Camera' to begin live face detection and anonymization")
    
    def _render_user_management_tab(self):
        """Render user management tab."""
        st.header("👤 User Management")
        
        # Register new user
        st.subheader("Register New User")
        
        with st.form("register_user_form"):
            user_name = st.text_input("User Name", placeholder="Enter user name")
            
            uploaded_files = st.file_uploader(
                "Upload Face Images",
                type=['jpg', 'jpeg', 'png'],
                accept_multiple_files=True,
                help="Upload multiple images of the same person for better recognition"
            )
            
            submitted = st.form_submit_button("Register User")
            
            if submitted and user_name and uploaded_files:
                self._register_user(user_name, uploaded_files)
        
        # List registered users
        st.subheader("Registered Users")
        users = list_users()
        
        if users:
            for user in users:
                col1, col2, col3, col4 = st.columns([3, 1, 1, 1])
                
                with col1:
                    st.write(f"**{user['name']}**")
                    st.caption(f"Confidence: {user['confidence']:.3f}")
                    st.caption(f"Created: {user['created_at']}")
                
                with col2:
                    if st.button(f"Delete", key=f"delete_{user['name']}"):
                        self._delete_user(user['name'])
                
                with col3:
                    if st.button(f"Test", key=f"test_{user['name']}"):
                        self._test_user(user['name'])
                
                with col4:
                    if st.button(f"Info", key=f"info_{user['name']}"):
                        self._show_user_info(user)
                
                st.divider()
        else:
            st.info("No registered users found. Register a user above to get started.")
    
    def _render_settings_tab(self):
        """Render settings tab."""
        st.header("⚙️ Settings")
        
        # Detection settings
        st.subheader("Detection Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            confidence_threshold = st.slider(
                "Detection Confidence Threshold",
                min_value=0.1,
                max_value=1.0,
                value=self.config.detection.confidence_threshold,
                step=0.05
            )
        
        with col2:
            similarity_threshold = st.slider(
                "Recognition Similarity Threshold",
                min_value=0.1,
                max_value=1.0,
                value=self.config.recognition.similarity_threshold,
                step=0.05
            )
        
        # Performance settings
        st.subheader("Performance Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            detection_interval = st.slider(
                "Detection Interval (frames)",
                min_value=1,
                max_value=10,
                value=self.config.detection.detection_interval,
                step=1
            )
        
        with col2:
            max_faces = st.slider(
                "Maximum Faces",
                min_value=1,
                max_value=20,
                value=self.config.detection.max_faces,
                step=1
            )
        
        # Save settings
        if st.button("💾 Save Settings"):
            self._save_settings({
                'detection_confidence_threshold': confidence_threshold,
                'recognition_similarity_threshold': similarity_threshold,
                'detection_interval': detection_interval,
                'max_faces': max_faces
            })
            st.success("Settings saved successfully!")
        
        # Reset settings
        if st.button("🔄 Reset to Defaults"):
            self._reset_settings()
            st.success("Settings reset to defaults!")
    
    def _render_statistics_tab(self):
        """Render statistics tab."""
        st.header("📊 Statistics")
        
        # Performance statistics
        st.subheader("Performance Statistics")
        
        perf_stats = self.get_performance_stats()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Current FPS", f"{perf_stats['fps']:.1f}")
        
        with col2:
            st.metric("Faces Detected", perf_stats['recognition_stats']['total_faces_detected'])
        
        with col3:
            st.metric("Faces Matched", perf_stats['recognition_stats']['total_faces_matched'])
        
        with col4:
            st.metric("Match Rate", f"{perf_stats['recognition_stats']['match_rate']:.1%}")
        
        # Database statistics
        st.subheader("Database Statistics")
        
        db_stats = self.registry.get_database_stats()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Registered Users", db_stats.get('user_count', 0))
        
        with col2:
            st.metric("Total Images", db_stats.get('image_count', 0))
        
        with col3:
            st.metric("Database Size", f"{db_stats.get('database_size_mb', 0):.2f} MB")
        
        # Detector information
        st.subheader("Detector Information")
        
        detector_info = self.detector_manager.get_detector_info()
        
        st.write(f"**Available Detectors:** {', '.join(detector_info['available_detectors'])}")
        st.write(f"**Primary Detector:** {detector_info['primary_detector']}")
        st.write(f"**Fallback Detector:** {detector_info['fallback_detector']}")
        
        # Tracking statistics
        st.subheader("Tracking Statistics")
        
        tracking_stats = self.tracking_manager.get_performance_stats()
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Active Tracks", tracking_stats['tracking_stats']['active_tracks'])
        
        with col2:
            st.metric("Total Tracks", tracking_stats['tracking_stats']['total_tracks'])
        
        with col3:
            st.metric("Detection FPS", f"{tracking_stats['detection_fps']:.1f}")
    
    def _start_camera(self):
        """Start camera capture."""
        try:
            self.camera = cv2.VideoCapture(st.session_state.camera_device)
            if not self.camera.isOpened():
                st.error(f"Failed to open camera {st.session_state.camera_device}")
                return
            
            # Set camera properties
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera.width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera.height)
            self.camera.set(cv2.CAP_PROP_FPS, self.config.camera.fps)
            
            self.is_camera_running = True
            st.success("Camera started successfully!")
            
        except Exception as e:
            st.error(f"Error starting camera: {e}")
    
    def _stop_camera(self):
        """Stop camera capture."""
        if self.camera:
            self.camera.release()
            self.camera = None
        
        self.is_camera_running = False
        st.success("Camera stopped successfully!")
    
    def _capture_frame(self):
        """Capture a single frame."""
        if not self.camera or not self.camera.isOpened():
            st.error("Camera not available")
            return
        
        ret, frame = self.camera.read()
        if ret:
            # Process frame
            processed_frame = self._process_frame(frame)
            
            # Display frame
            st.image(processed_frame, channels="BGR", use_column_width=True)
        else:
            st.error("Failed to capture frame")
    
    def _render_camera_feed(self):
        """Render live camera feed."""
        if not self.camera or not self.camera.isOpened():
            st.error("Camera not available")
            return
        
        # Create placeholder for video feed
        video_placeholder = st.empty()
        
        # Process frames
        while self.is_camera_running:
            ret, frame = self.camera.read()
            if not ret:
                st.error("Failed to capture frame")
                break
            
            # Process frame
            processed_frame = self._process_frame(frame)
            
            # Display frame
            video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
            
            # Small delay to prevent overwhelming the UI
            time.sleep(0.033)  # ~30 FPS
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame."""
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
        
        # Update FPS
        self._update_fps()
        
        return processed_frame
    
    def _apply_blurring(self, frame: np.ndarray, tracked_faces) -> np.ndarray:
        """Apply blurring to faces."""
        processed_frame = frame.copy()
        
        # Get faces to blur
        blur_bboxes = self.tracking_manager.get_tracked_faces_for_blur()
        
        if blur_bboxes:
            # Apply blur
            blur_type = BlurType(st.session_state.blur_type)
            intensity = st.session_state.blur_intensity
            
            processed_frame = self.blur_engine.apply_multiple_blurs(
                processed_frame, blur_bboxes, blur_type, intensity
            )
        
        return processed_frame
    
    def _add_overlay(self, frame: np.ndarray, tracked_faces) -> np.ndarray:
        """Add information overlay to frame."""
        overlay_frame = frame.copy()
        
        # Add FPS information
        if st.session_state.show_fps:
            fps_text = f"FPS: {self.current_fps:.1f}"
            cv2.putText(overlay_frame, fps_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add face count
        if st.session_state.show_face_count:
            face_count = len(tracked_faces)
            count_text = f"Faces: {face_count}"
            cv2.putText(overlay_frame, count_text, (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Add face information
        for face in tracked_faces:
            x, y, w, h = face.bbox
            
            # Draw bounding box
            color = (0, 255, 0) if face.is_match else (0, 0, 255)
            cv2.rectangle(overlay_frame, (x, y), (x + w, y + h), color, 2)
            
            # Add label
            if face.user_name:
                label = f"{face.user_name}"
                if st.session_state.show_confidence:
                    label += f" ({face.similarity:.2f})"
            else:
                label = "Unknown"
                if st.session_state.show_confidence:
                    label += f" ({face.confidence:.2f})"
            
            cv2.putText(overlay_frame, label, (x, y - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return overlay_frame
    
    def _update_fps(self):
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time
    
    def _register_user(self, user_name: str, uploaded_files):
        """Register a new user."""
        try:
            # Save uploaded files temporarily
            temp_paths = []
            for uploaded_file in uploaded_files:
                temp_path = f"temp_{uploaded_file.name}"
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                temp_paths.append(temp_path)
            
            # Register user
            success = register_face_from_images(user_name, temp_paths)
            
            # Clean up temporary files
            for temp_path in temp_paths:
                Path(temp_path).unlink(missing_ok=True)
            
            if success:
                st.success(f"User '{user_name}' registered successfully!")
            else:
                st.error(f"Failed to register user '{user_name}'")
                
        except Exception as e:
            st.error(f"Error registering user: {e}")
    
    def _delete_user(self, user_name: str):
        """Delete a user."""
        if st.button(f"Confirm Delete {user_name}", key=f"confirm_delete_{user_name}"):
            success = delete_user(user_name)
            if success:
                st.success(f"User '{user_name}' deleted successfully!")
                st.rerun()
            else:
                st.error(f"Failed to delete user '{user_name}'")
    
    def _test_user(self, user_name: str):
        """Test user recognition."""
        st.info(f"Testing recognition for user '{user_name}' - use the camera to test")
    
    def _show_user_info(self, user: Dict[str, Any]):
        """Show detailed user information."""
        st.json(user)
    
    def _save_settings(self, settings: Dict[str, Any]):
        """Save settings to configuration."""
        config_manager = get_config_manager()
        
        # Update detection settings
        config_manager.update_config('detection', {
            'confidence_threshold': settings['detection_confidence_threshold'],
            'detection_interval': settings['detection_interval'],
            'max_faces': settings['max_faces']
        })
        
        # Update recognition settings
        config_manager.update_config('recognition', {
            'similarity_threshold': settings['recognition_similarity_threshold']
        })
        
        # Save configuration
        config_manager.save_config()
    
    def _reset_settings(self):
        """Reset settings to defaults."""
        config_manager = get_config_manager()
        config_manager._load_config()  # Reload from file
        st.rerun()
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        return {
            'fps': self.current_fps,
            'performance_monitor': self.performance_monitor.get_summary(),
            'detector_info': self.detector_manager.get_detector_info(),
            'tracking_stats': self.tracking_manager.get_performance_stats(),
            'recognition_stats': self.recognition_engine.get_recognition_stats()
        }


def run_streamlit_app(port: int = 8501, host: str = "localhost"):
    """Run the Streamlit application."""
    app = StreamlitApp()
    app.run()


if __name__ == "__main__":
    run_streamlit_app()
