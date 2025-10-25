"""
Face tracking system for PriviaCam.
Provides face tracking for performance optimization and consistent recognition.
"""

import numpy as np
import cv2
from typing import List, Dict, Optional, Tuple, Any
import logging
import time
from dataclasses import dataclass
from collections import defaultdict, deque

from .config import get_config
from .utils import get_logger, performance_timer, calculate_iou, calculate_centroid, calculate_distance
from .detectors import FaceDetectionResult
from .matcher import MatchResult

logger = get_logger(__name__)


@dataclass
class TrackedFace:
    """Represents a tracked face with history."""
    
    track_id: int
    bbox: Tuple[int, int, int, int]
    confidence: float
    user_name: Optional[str] = None
    match_confidence: float = 0.0
    similarity: float = 0.0
    is_match: bool = False
    last_seen: float = 0.0
    first_seen: float = 0.0
    detection_count: int = 0
    bbox_history: List[Tuple[int, int, int, int]] = None
    confidence_history: List[float] = None
    
    def __post_init__(self):
        """Initialize after dataclass creation."""
        if self.bbox_history is None:
            self.bbox_history = []
        if self.confidence_history is None:
            self.confidence_history = []
        
        current_time = time.time()
        self.last_seen = current_time
        if self.first_seen == 0.0:
            self.first_seen = current_time
        
        # Add current data to history
        self.bbox_history.append(self.bbox)
        self.confidence_history.append(self.confidence)
        self.detection_count += 1
    
    def update(self, bbox: Tuple[int, int, int, int], confidence: float,
               match_result: Optional[MatchResult] = None) -> None:
        """
        Update tracked face with new detection.
        
        Args:
            bbox: New bounding box
            confidence: New detection confidence
            match_result: Optional match result
        """
        self.bbox = bbox
        self.confidence = confidence
        self.last_seen = time.time()
        self.detection_count += 1
        
        # Update match information if provided
        if match_result:
            self.user_name = match_result.user_name
            self.match_confidence = match_result.confidence
            self.similarity = match_result.similarity
            self.is_match = match_result.is_match
        
        # Add to history
        self.bbox_history.append(bbox)
        self.confidence_history.append(confidence)
        
        # Keep only recent history
        max_history = 10
        if len(self.bbox_history) > max_history:
            self.bbox_history = self.bbox_history[-max_history:]
        if len(self.confidence_history) > max_history:
            self.confidence_history = self.confidence_history[-max_history:]
    
    def get_smoothed_bbox(self) -> Tuple[int, int, int, int]:
        """
        Get smoothed bounding box from history.
        
        Returns:
            Smoothed bounding box
        """
        if len(self.bbox_history) < 2:
            return self.bbox
        
        # Calculate average of recent bboxes
        recent_bboxes = self.bbox_history[-3:]  # Use last 3 detections
        
        avg_x = int(np.mean([bbox[0] for bbox in recent_bboxes]))
        avg_y = int(np.mean([bbox[1] for bbox in recent_bboxes]))
        avg_w = int(np.mean([bbox[2] for bbox in recent_bboxes]))
        avg_h = int(np.mean([bbox[3] for bbox in recent_bboxes]))
        
        return (avg_x, avg_y, avg_w, avg_h)
    
    def get_average_confidence(self) -> float:
        """
        Get average confidence from history.
        
        Returns:
            Average confidence
        """
        if not self.confidence_history:
            return self.confidence
        
        return np.mean(self.confidence_history[-5:])  # Use last 5 detections
    
    def get_age(self) -> float:
        """
        Get age of track in seconds.
        
        Returns:
            Age in seconds
        """
        return time.time() - self.first_seen
    
    def get_time_since_last_seen(self) -> float:
        """
        Get time since last update in seconds.
        
        Returns:
            Time since last seen in seconds
        """
        return time.time() - self.last_seen
    
    def is_stale(self, max_age: float = 5.0) -> bool:
        """
        Check if track is stale.
        
        Args:
            max_age: Maximum age in seconds
            
        Returns:
            True if track is stale
        """
        return self.get_time_since_last_seen() > max_age
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'track_id': self.track_id,
            'bbox': self.bbox,
            'confidence': self.confidence,
            'user_name': self.user_name,
            'match_confidence': self.match_confidence,
            'similarity': self.similarity,
            'is_match': self.is_match,
            'age': self.get_age(),
            'detection_count': self.detection_count,
            'average_confidence': self.get_average_confidence()
        }


class FaceTracker:
    """Tracks faces across video frames for performance optimization."""
    
    def __init__(self, max_tracks: int = 50, iou_threshold: float = 0.3,
                 max_disappeared: float = 5.0, min_detections: int = 3):
        """
        Initialize face tracker.
        
        Args:
            max_tracks: Maximum number of tracks to maintain
            iou_threshold: IoU threshold for track association
            max_disappeared: Maximum time a track can be missing (seconds)
            min_detections: Minimum detections before considering a track valid
        """
        self.max_tracks = max_tracks
        self.iou_threshold = iou_threshold
        self.max_disappeared = max_disappeared
        self.min_detections = min_detections
        
        # Track management
        self.tracks: Dict[int, TrackedFace] = {}
        self.next_track_id = 1
        self.disappeared_tracks: Dict[int, float] = {}
        
        # Performance tracking
        self.stats = {
            'total_tracks_created': 0,
            'total_tracks_updated': 0,
            'total_tracks_deleted': 0,
            'current_track_count': 0
        }
    
    @performance_timer("face_tracking")
    def update(self, detections: List[FaceDetectionResult], 
               match_results: Optional[List[MatchResult]] = None) -> List[TrackedFace]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of face detection results
            match_results: Optional list of match results
            
        Returns:
            List of active tracked faces
        """
        current_time = time.time()
        
        # Create match result lookup
        match_lookup = {}
        if match_results:
            for match_result in match_results:
                # Use detection bbox as key
                bbox_key = match_result.detection_result.bbox
                match_lookup[bbox_key] = match_result
        
        # If no existing tracks, create new ones
        if not self.tracks:
            for detection in detections:
                self._create_track(detection, match_lookup.get(detection.bbox))
            return list(self.tracks.values())
        
        # Match detections to existing tracks
        matched_tracks = set()
        matched_detections = set()
        
        # Calculate IoU matrix
        iou_matrix = self._calculate_iou_matrix(detections)
        
        # Find best matches
        for track_id, detection_idx in self._find_best_matches(iou_matrix):
            if iou_matrix[track_id][detection_idx] >= self.iou_threshold:
                # Update existing track
                detection = detections[detection_idx]
                match_result = match_lookup.get(detection.bbox)
                self._update_track(track_id, detection, match_result)
                
                matched_tracks.add(track_id)
                matched_detections.add(detection_idx)
        
        # Create new tracks for unmatched detections
        for i, detection in enumerate(detections):
            if i not in matched_detections:
                self._create_track(detection, match_lookup.get(detection.bbox))
        
        # Mark unmatched tracks as disappeared
        for track_id in self.tracks:
            if track_id not in matched_tracks:
                if track_id not in self.disappeared_tracks:
                    self.disappeared_tracks[track_id] = current_time
        
        # Clean up old tracks
        self._cleanup_tracks(current_time)
        
        # Update statistics
        self.stats['current_track_count'] = len(self.tracks)
        
        return list(self.tracks.values())
    
    def _calculate_iou_matrix(self, detections: List[FaceDetectionResult]) -> np.ndarray:
        """Calculate IoU matrix between tracks and detections."""
        if not self.tracks or not detections:
            return np.array([])
        
        iou_matrix = np.zeros((len(self.tracks), len(detections)))
        
        track_ids = list(self.tracks.keys())
        
        for i, track_id in enumerate(track_ids):
            track_bbox = self.tracks[track_id].bbox
            for j, detection in enumerate(detections):
                iou_matrix[i, j] = calculate_iou(track_bbox, detection.bbox)
        
        return iou_matrix
    
    def _find_best_matches(self, iou_matrix: np.ndarray) -> List[Tuple[int, int]]:
        """Find best matches using Hungarian algorithm or greedy approach."""
        if iou_matrix.size == 0:
            return []
        
        matches = []
        used_tracks = set()
        used_detections = set()
        
        # Greedy matching: find highest IoU pairs
        while True:
            best_iou = 0
            best_track_idx = -1
            best_detection_idx = -1
            
            for i in range(iou_matrix.shape[0]):
                if i in used_tracks:
                    continue
                for j in range(iou_matrix.shape[1]):
                    if j in used_detections:
                        continue
                    if iou_matrix[i, j] > best_iou:
                        best_iou = iou_matrix[i, j]
                        best_track_idx = i
                        best_detection_idx = j
            
            if best_iou >= self.iou_threshold:
                matches.append((best_track_idx, best_detection_idx))
                used_tracks.add(best_track_idx)
                used_detections.add(best_detection_idx)
            else:
                break
        
        return matches
    
    def _create_track(self, detection: FaceDetectionResult, 
                     match_result: Optional[MatchResult] = None) -> None:
        """Create a new track."""
        if len(self.tracks) >= self.max_tracks:
            # Remove oldest track
            oldest_track_id = min(self.tracks.keys(), 
                                key=lambda tid: self.tracks[tid].first_seen)
            self._delete_track(oldest_track_id)
        
        track_id = self.next_track_id
        self.next_track_id += 1
        
        # Create tracked face
        tracked_face = TrackedFace(
            track_id=track_id,
            bbox=detection.bbox,
            confidence=detection.confidence
        )
        
        # Update with match result if available
        if match_result:
            tracked_face.update(detection.bbox, detection.confidence, match_result)
        
        self.tracks[track_id] = tracked_face
        self.stats['total_tracks_created'] += 1
        
        logger.debug(f"Created new track {track_id}")
    
    def _update_track(self, track_id: int, detection: FaceDetectionResult,
                     match_result: Optional[MatchResult] = None) -> None:
        """Update an existing track."""
        if track_id in self.tracks:
            self.tracks[track_id].update(detection.bbox, detection.confidence, match_result)
            
            # Remove from disappeared tracks if it was there
            if track_id in self.disappeared_tracks:
                del self.disappeared_tracks[track_id]
            
            self.stats['total_tracks_updated'] += 1
            logger.debug(f"Updated track {track_id}")
    
    def _delete_track(self, track_id: int) -> None:
        """Delete a track."""
        if track_id in self.tracks:
            del self.tracks[track_id]
            if track_id in self.disappeared_tracks:
                del self.disappeared_tracks[track_id]
            self.stats['total_tracks_deleted'] += 1
            logger.debug(f"Deleted track {track_id}")
    
    def _cleanup_tracks(self, current_time: float) -> None:
        """Clean up stale tracks."""
        tracks_to_delete = []
        
        for track_id, disappeared_time in self.disappeared_tracks.items():
            if current_time - disappeared_time > self.max_disappeared:
                tracks_to_delete.append(track_id)
        
        for track_id in tracks_to_delete:
            self._delete_track(track_id)
    
    def get_active_tracks(self) -> List[TrackedFace]:
        """Get list of active tracks."""
        return [track for track in self.tracks.values() 
                if not track.is_stale(self.max_disappeared)]
    
    def get_track_by_id(self, track_id: int) -> Optional[TrackedFace]:
        """Get track by ID."""
        return self.tracks.get(track_id)
    
    def get_tracks_by_user(self, user_name: str) -> List[TrackedFace]:
        """Get tracks for a specific user."""
        return [track for track in self.tracks.values() 
                if track.user_name == user_name and not track.is_stale()]
    
    def get_track_statistics(self) -> Dict[str, Any]:
        """Get tracking statistics."""
        active_tracks = self.get_active_tracks()
        
        return {
            'total_tracks': len(self.tracks),
            'active_tracks': len(active_tracks),
            'disappeared_tracks': len(self.disappeared_tracks),
            'matched_tracks': len([t for t in active_tracks if t.is_match]),
            'unmatched_tracks': len([t for t in active_tracks if not t.is_match]),
            'average_track_age': np.mean([t.get_age() for t in active_tracks]) if active_tracks else 0,
            'stats': self.stats
        }
    
    def reset(self) -> None:
        """Reset tracker state."""
        self.tracks.clear()
        self.disappeared_tracks.clear()
        self.next_track_id = 1
        self.stats = {
            'total_tracks_created': 0,
            'total_tracks_updated': 0,
            'total_tracks_deleted': 0,
            'current_track_count': 0
        }
        logger.info("Face tracker reset")


class TrackingManager:
    """Manages face tracking with performance optimization."""
    
    def __init__(self):
        """Initialize tracking manager."""
        self.config = get_config()
        self.tracker = FaceTracker()
        self.detection_interval = self.config.detection.detection_interval
        self.frame_count = 0
        
        # Performance tracking
        self.last_detection_time = 0
        self.detection_times = deque(maxlen=100)
    
    def should_detect_faces(self) -> bool:
        """Check if face detection should be performed on current frame."""
        return self.frame_count % self.detection_interval == 0
    
    def update(self, detections: List[FaceDetectionResult], 
               match_results: Optional[List[MatchResult]] = None) -> List[TrackedFace]:
        """
        Update tracking with new detections.
        
        Args:
            detections: List of face detection results
            match_results: Optional list of match results
            
        Returns:
            List of tracked faces
        """
        self.frame_count += 1
        
        # Update tracker
        tracked_faces = self.tracker.update(detections, match_results)
        
        # Track detection timing
        if detections:
            current_time = time.time()
            if self.last_detection_time > 0:
                detection_interval = current_time - self.last_detection_time
                self.detection_times.append(detection_interval)
            self.last_detection_time = current_time
        
        return tracked_faces
    
    def get_tracked_faces_for_blur(self) -> List[Tuple[int, int, int, int]]:
        """
        Get bounding boxes of faces that should be blurred.
        
        Returns:
            List of bounding boxes for faces to blur
        """
        active_tracks = self.tracker.get_active_tracks()
        blur_bboxes = []
        
        for track in active_tracks:
            # Blur if not matched or if explicitly marked for blur
            if not track.is_match:
                # Use smoothed bbox for better stability
                smoothed_bbox = track.get_smoothed_bbox()
                blur_bboxes.append(smoothed_bbox)
        
        return blur_bboxes
    
    def get_tracked_faces_for_display(self) -> List[Dict[str, Any]]:
        """
        Get tracked faces information for display.
        
        Returns:
            List of tracked face information
        """
        active_tracks = self.tracker.get_active_tracks()
        return [track.to_dict() for track in active_tracks]
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics."""
        detection_fps = 0.0
        if self.detection_times:
            avg_interval = np.mean(self.detection_times)
            detection_fps = 1.0 / avg_interval if avg_interval > 0 else 0.0
        
        return {
            'frame_count': self.frame_count,
            'detection_interval': self.detection_interval,
            'detection_fps': detection_fps,
            'tracking_stats': self.tracker.get_track_statistics()
        }
    
    def reset(self) -> None:
        """Reset tracking manager."""
        self.tracker.reset()
        self.frame_count = 0
        self.last_detection_time = 0
        self.detection_times.clear()
        logger.info("Tracking manager reset")


# Global tracking manager instance
_tracking_manager: Optional[TrackingManager] = None


def get_tracking_manager() -> TrackingManager:
    """Get global tracking manager instance."""
    global _tracking_manager
    if _tracking_manager is None:
        _tracking_manager = TrackingManager()
    return _tracking_manager


def update_tracking(detections: List[FaceDetectionResult], 
                   match_results: Optional[List[MatchResult]] = None) -> List[TrackedFace]:
    """
    Convenience function to update tracking.
    
    Args:
        detections: List of face detection results
        match_results: Optional list of match results
        
    Returns:
        List of tracked faces
    """
    manager = get_tracking_manager()
    return manager.update(detections, match_results)


def should_detect_faces() -> bool:
    """Check if face detection should be performed."""
    manager = get_tracking_manager()
    return manager.should_detect_faces()


def get_tracked_faces_for_blur() -> List[Tuple[int, int, int, int]]:
    """Get bounding boxes of faces to blur."""
    manager = get_tracking_manager()
    return manager.get_tracked_faces_for_blur()


def reset_tracking() -> None:
    """Reset tracking system."""
    manager = get_tracking_manager()
    manager.reset()
