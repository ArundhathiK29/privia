"""
Face matching system for PriviaCam.
Handles face recognition and matching against registered users.
"""

import numpy as np
import face_recognition
from typing import List, Dict, Optional, Tuple, Any
import logging
import time
from dataclasses import dataclass

from .config import get_config
from .utils import get_logger, performance_timer, calculate_cosine_similarity, normalize_embedding
from .registry import get_registry, FaceEmbedding
from .detectors import FaceDetectionResult

logger = get_logger(__name__)


@dataclass
class MatchResult:
    """Represents a face matching result."""
    
    user_name: str
    confidence: float
    similarity: float
    is_match: bool
    detection_result: FaceDetectionResult
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'user_name': self.user_name,
            'confidence': self.confidence,
            'similarity': self.similarity,
            'is_match': self.is_match,
            'bbox': self.detection_result.bbox,
            'detection_confidence': self.detection_result.confidence
        }


class FaceEmbeddingExtractor:
    """Extracts face embeddings from detected faces."""
    
    def __init__(self):
        """Initialize embedding extractor."""
        self.config = get_config()
        self.embedding_model = self.config.recognition.embedding_model
        self.embedding_size = self.config.recognition.embedding_size
    
    @performance_timer("embedding_extraction")
    def extract_embedding(self, image: np.ndarray, 
                         detection: FaceDetectionResult) -> Optional[np.ndarray]:
        """
        Extract face embedding from detected face region.
        
        Args:
            image: Input image
            detection: Face detection result
            
        Returns:
            Face embedding vector or None if extraction failed
        """
        try:
            # Crop face region
            x, y, w, h = detection.bbox
            face_region = image[y:y+h, x:x+w]
            
            if face_region.size == 0:
                logger.warning("Empty face region for embedding extraction")
                return None
            
            # Extract embedding based on model type
            if self.embedding_model == "face_recognition":
                return self._extract_face_recognition_embedding(face_region)
            elif self.embedding_model == "insightface":
                return self._extract_insightface_embedding(face_region)
            else:
                logger.error(f"Unknown embedding model: {self.embedding_model}")
                return None
                
        except Exception as e:
            logger.error(f"Error extracting face embedding: {e}")
            return None
    
    def _extract_face_recognition_embedding(self, face_region: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using face_recognition library."""
        try:
            # Convert BGR to RGB
            rgb_face = face_region[:, :, ::-1]
            
            # Get face encodings
            encodings = face_recognition.face_encodings(rgb_face)
            
            if encodings:
                embedding = encodings[0]
                # Normalize embedding
                return normalize_embedding(embedding)
            else:
                logger.warning("No face encodings found in face region")
                return None
                
        except Exception as e:
            logger.error(f"Error in face_recognition embedding extraction: {e}")
            return None
    
    def _extract_insightface_embedding(self, face_region: np.ndarray) -> Optional[np.ndarray]:
        """Extract embedding using InsightFace (placeholder implementation)."""
        # This would be implemented with actual InsightFace model
        logger.warning("InsightFace embedding extraction not implemented")
        return None


class FaceMatcher:
    """Matches detected faces against registered users."""
    
    def __init__(self):
        """Initialize face matcher."""
        self.config = get_config()
        self.registry = get_registry()
        self.embedding_extractor = FaceEmbeddingExtractor()
        self.similarity_threshold = self.config.recognition.similarity_threshold
        self.recognition_confidence = self.config.recognition.recognition_confidence
        
        # Cache for registered embeddings
        self._embedding_cache: Dict[str, np.ndarray] = {}
        self._cache_timestamp = 0
        self._cache_ttl = 300  # 5 minutes
    
    def _update_embedding_cache(self) -> None:
        """Update the embedding cache from registry."""
        current_time = time.time()
        
        # Check if cache needs update
        if current_time - self._cache_timestamp < self._cache_ttl:
            return
        
        try:
            # Get all users from registry
            users = self.registry.get_all_users()
            
            # Clear old cache
            self._embedding_cache.clear()
            
            # Load embeddings for each user
            for user in users:
                user_name = user['name']
                embedding = self.registry.get_user_embedding(user_name)
                if embedding is not None:
                    self._embedding_cache[user_name] = normalize_embedding(embedding)
            
            self._cache_timestamp = current_time
            logger.debug(f"Updated embedding cache with {len(self._embedding_cache)} users")
            
        except Exception as e:
            logger.error(f"Error updating embedding cache: {e}")
    
    @performance_timer("face_matching")
    def match_face(self, image: np.ndarray, 
                   detection: FaceDetectionResult) -> Optional[MatchResult]:
        """
        Match a detected face against registered users.
        
        Args:
            image: Input image
            detection: Face detection result
            
        Returns:
            Match result or None if no match found
        """
        try:
            # Update embedding cache if needed
            self._update_embedding_cache()
            
            if not self._embedding_cache:
                logger.warning("No registered users found for matching")
                return None
            
            # Extract embedding from detected face
            face_embedding = self.embedding_extractor.extract_embedding(image, detection)
            if face_embedding is None:
                logger.warning("Failed to extract face embedding")
                return None
            
            # Normalize embedding
            face_embedding = normalize_embedding(face_embedding)
            
            # Find best match
            best_match = self._find_best_match(face_embedding)
            
            if best_match:
                user_name, similarity = best_match
                
                # Calculate overall confidence
                overall_confidence = (detection.confidence + similarity) / 2.0
                
                # Determine if it's a match
                is_match = (similarity >= self.similarity_threshold and 
                           overall_confidence >= self.recognition_confidence)
                
                return MatchResult(
                    user_name=user_name,
                    confidence=overall_confidence,
                    similarity=similarity,
                    is_match=is_match,
                    detection_result=detection
                )
            
            return None
            
        except Exception as e:
            logger.error(f"Error in face matching: {e}")
            return None
    
    def _find_best_match(self, face_embedding: np.ndarray) -> Optional[Tuple[str, float]]:
        """
        Find the best matching user for a face embedding.
        
        Args:
            face_embedding: Face embedding to match
            
        Returns:
            Tuple of (user_name, similarity) or None if no good match
        """
        best_similarity = 0.0
        best_user = None
        
        for user_name, registered_embedding in self._embedding_cache.items():
            # Calculate cosine similarity
            similarity = calculate_cosine_similarity(face_embedding, registered_embedding)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_user = user_name
        
        # Return best match if it meets threshold
        if best_similarity >= self.similarity_threshold:
            return (best_user, best_similarity)
        
        return None
    
    def match_multiple_faces(self, image: np.ndarray, 
                           detections: List[FaceDetectionResult]) -> List[MatchResult]:
        """
        Match multiple detected faces against registered users.
        
        Args:
            image: Input image
            detections: List of face detection results
            
        Returns:
            List of match results
        """
        results = []
        
        for detection in detections:
            match_result = self.match_face(image, detection)
            if match_result:
                results.append(match_result)
        
        return results
    
    def get_registered_users(self) -> List[str]:
        """
        Get list of registered user names.
        
        Returns:
            List of user names
        """
        self._update_embedding_cache()
        return list(self._embedding_cache.keys())
    
    def is_user_registered(self, user_name: str) -> bool:
        """
        Check if a user is registered.
        
        Args:
            user_name: User name to check
            
        Returns:
            True if user is registered, False otherwise
        """
        self._update_embedding_cache()
        return user_name in self._embedding_cache
    
    def get_similarity_threshold(self) -> float:
        """Get current similarity threshold."""
        return self.similarity_threshold
    
    def set_similarity_threshold(self, threshold: float) -> None:
        """
        Set similarity threshold.
        
        Args:
            threshold: New similarity threshold (0.0 to 1.0)
        """
        if 0.0 <= threshold <= 1.0:
            self.similarity_threshold = threshold
            logger.info(f"Similarity threshold set to {threshold}")
        else:
            logger.warning(f"Invalid similarity threshold: {threshold}")
    
    def get_recognition_confidence(self) -> float:
        """Get current recognition confidence threshold."""
        return self.recognition_confidence
    
    def set_recognition_confidence(self, confidence: float) -> None:
        """
        Set recognition confidence threshold.
        
        Args:
            confidence: New confidence threshold (0.0 to 1.0)
        """
        if 0.0 <= confidence <= 1.0:
            self.recognition_confidence = confidence
            logger.info(f"Recognition confidence threshold set to {confidence}")
        else:
            logger.warning(f"Invalid recognition confidence: {confidence}")
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        self._cache_timestamp = 0
        logger.info("Embedding cache cleared")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            'cached_users': len(self._embedding_cache),
            'cache_age_seconds': time.time() - self._cache_timestamp,
            'cache_ttl_seconds': self._cache_ttl
        }


class FaceRecognitionEngine:
    """Main face recognition engine that coordinates detection and matching."""
    
    def __init__(self):
        """Initialize face recognition engine."""
        self.config = get_config()
        self.matcher = FaceMatcher()
        self.embedding_extractor = FaceEmbeddingExtractor()
        
        # Performance tracking
        self.stats = {
            'total_faces_detected': 0,
            'total_faces_matched': 0,
            'total_faces_unmatched': 0,
            'processing_times': []
        }
    
    def recognize_faces(self, image: np.ndarray, 
                       detections: List[FaceDetectionResult]) -> List[MatchResult]:
        """
        Recognize faces in image from detections.
        
        Args:
            image: Input image
            detections: List of face detection results
            
        Returns:
            List of match results
        """
        start_time = time.time()
        
        try:
            # Match faces
            match_results = self.matcher.match_multiple_faces(image, detections)
            
            # Update statistics
            self.stats['total_faces_detected'] += len(detections)
            self.stats['total_faces_matched'] += len([r for r in match_results if r.is_match])
            self.stats['total_faces_unmatched'] += len([r for r in match_results if not r.is_match])
            
            # Track processing time
            processing_time = time.time() - start_time
            self.stats['processing_times'].append(processing_time)
            
            # Keep only recent processing times (last 100)
            if len(self.stats['processing_times']) > 100:
                self.stats['processing_times'] = self.stats['processing_times'][-100:]
            
            return match_results
            
        except Exception as e:
            logger.error(f"Error in face recognition: {e}")
            return []
    
    def get_recognition_stats(self) -> Dict[str, Any]:
        """Get recognition statistics."""
        avg_processing_time = 0.0
        if self.stats['processing_times']:
            avg_processing_time = sum(self.stats['processing_times']) / len(self.stats['processing_times'])
        
        return {
            'total_faces_detected': self.stats['total_faces_detected'],
            'total_faces_matched': self.stats['total_faces_matched'],
            'total_faces_unmatched': self.stats['total_faces_unmatched'],
            'match_rate': (self.stats['total_faces_matched'] / 
                          max(1, self.stats['total_faces_detected'])),
            'average_processing_time': avg_processing_time,
            'registered_users': len(self.matcher.get_registered_users())
        }
    
    def reset_stats(self) -> None:
        """Reset recognition statistics."""
        self.stats = {
            'total_faces_detected': 0,
            'total_faces_matched': 0,
            'total_faces_unmatched': 0,
            'processing_times': []
        }
        logger.info("Recognition statistics reset")


# Global instances
_matcher: Optional[FaceMatcher] = None
_recognition_engine: Optional[FaceRecognitionEngine] = None


def get_matcher() -> FaceMatcher:
    """Get global face matcher instance."""
    global _matcher
    if _matcher is None:
        _matcher = FaceMatcher()
    return _matcher


def get_recognition_engine() -> FaceRecognitionEngine:
    """Get global face recognition engine instance."""
    global _recognition_engine
    if _recognition_engine is None:
        _recognition_engine = FaceRecognitionEngine()
    return _recognition_engine


def recognize_faces(image: np.ndarray, detections: List[FaceDetectionResult]) -> List[MatchResult]:
    """
    Convenience function to recognize faces.
    
    Args:
        image: Input image
        detections: List of face detection results
        
    Returns:
        List of match results
    """
    engine = get_recognition_engine()
    return engine.recognize_faces(image, detections)


def match_face(image: np.ndarray, detection: FaceDetectionResult) -> Optional[MatchResult]:
    """
    Convenience function to match a single face.
    
    Args:
        image: Input image
        detection: Face detection result
        
    Returns:
        Match result or None
    """
    matcher = get_matcher()
    return matcher.match_face(image, detection)
