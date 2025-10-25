"""
Face registration and database management for PriviaCam.
Handles encrypted storage of face embeddings and user data.
"""

import os
import sqlite3
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from datetime import datetime, timedelta
import threading
import logging

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
import numpy as np
import face_recognition
from PIL import Image

from .config import get_config
from .utils import get_logger, ensure_directory, get_data_dir, encode_base64, decode_base64

logger = get_logger(__name__)


class FaceEmbedding:
    """Represents a face embedding with metadata."""
    
    def __init__(self, name: str, embedding: np.ndarray, 
                 confidence: float = 1.0, created_at: Optional[datetime] = None):
        """
        Initialize face embedding.
        
        Args:
            name: User name
            embedding: Face embedding vector
            confidence: Detection confidence
            created_at: Creation timestamp
        """
        self.name = name
        self.embedding = embedding
        self.confidence = confidence
        self.created_at = created_at or datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for storage."""
        return {
            'name': self.name,
            'embedding': self.embedding.tolist(),
            'confidence': self.confidence,
            'created_at': self.created_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FaceEmbedding':
        """Create from dictionary."""
        return cls(
            name=data['name'],
            embedding=np.array(data['embedding']),
            confidence=data['confidence'],
            created_at=datetime.fromisoformat(data['created_at'])
        )


class EncryptionManager:
    """Manages encryption/decryption of sensitive data."""
    
    def __init__(self, key_path: Optional[str] = None):
        """
        Initialize encryption manager.
        
        Args:
            key_path: Path to encryption key file
        """
        self.config = get_config()
        self.key_path = key_path or self.config.database.encryption_key_path
        self._key: Optional[bytes] = None
        self._fernet: Optional[Fernet] = None
        self._lock = threading.Lock()
        self._load_or_generate_key()
    
    def _load_or_generate_key(self) -> None:
        """Load existing key or generate new one."""
        key_file = Path(self.key_path)
        ensure_directory(key_file.parent)
        
        if key_file.exists():
            try:
                with open(key_file, 'rb') as f:
                    self._key = f.read()
                logger.info("Encryption key loaded from file")
            except Exception as e:
                logger.error(f"Error loading encryption key: {e}")
                self._generate_key()
        else:
            self._generate_key()
        
        self._fernet = Fernet(self._key)
    
    def _generate_key(self) -> None:
        """Generate new encryption key."""
        self._key = Fernet.generate_key()
        
        try:
            with open(self.key_path, 'wb') as f:
                f.write(self._key)
            logger.info("New encryption key generated and saved")
        except Exception as e:
            logger.error(f"Error saving encryption key: {e}")
    
    def encrypt_data(self, data: bytes) -> bytes:
        """
        Encrypt data.
        
        Args:
            data: Data to encrypt
            
        Returns:
            Encrypted data
        """
        with self._lock:
            return self._fernet.encrypt(data)
    
    def decrypt_data(self, encrypted_data: bytes) -> bytes:
        """
        Decrypt data.
        
        Args:
            encrypted_data: Encrypted data
            
        Returns:
            Decrypted data
        """
        with self._lock:
            return self._fernet.decrypt(encrypted_data)
    
    def encrypt_embedding(self, embedding: np.ndarray) -> bytes:
        """
        Encrypt face embedding.
        
        Args:
            embedding: Face embedding vector
            
        Returns:
            Encrypted embedding data
        """
        # Convert to JSON and then to bytes
        data = json.dumps(embedding.tolist()).encode('utf-8')
        return self.encrypt_data(data)
    
    def decrypt_embedding(self, encrypted_data: bytes) -> np.ndarray:
        """
        Decrypt face embedding.
        
        Args:
            encrypted_data: Encrypted embedding data
            
        Returns:
            Face embedding vector
        """
        # Decrypt and convert back to numpy array
        data = self.decrypt_data(encrypted_data)
        embedding_list = json.loads(data.decode('utf-8'))
        return np.array(embedding_list)


class FaceRegistry:
    """Manages face registration and database operations."""
    
    def __init__(self, db_path: Optional[str] = None):
        """
        Initialize face registry.
        
        Args:
            db_path: Path to SQLite database
        """
        self.config = get_config()
        self.db_path = db_path or self.config.database.db_path
        self.encryption_manager = EncryptionManager()
        self._lock = threading.Lock()
        
        # Ensure database directory exists
        ensure_directory(Path(self.db_path).parent)
        
        # Initialize database
        self._init_database()
        
        logger.info(f"Face registry initialized with database: {self.db_path}")
    
    def _init_database(self) -> None:
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Create users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    embedding BLOB NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Create user_images table for storing multiple images per user
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    image_path TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    confidence REAL DEFAULT 1.0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                )
            ''')
            
            # Create indexes for better performance
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_name ON users (name)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_user_images_user_id ON user_images (user_id)')
            
            conn.commit()
    
    def register_face(self, name: str, image_paths: List[str], 
                     confidence_threshold: float = 0.6) -> bool:
        """
        Register a face from multiple images.
        
        Args:
            name: User name
            image_paths: List of image file paths
            confidence_threshold: Minimum confidence for face detection
            
        Returns:
            True if registration successful, False otherwise
        """
        with self._lock:
            try:
                # Check if user already exists
                if self.user_exists(name):
                    logger.warning(f"User '{name}' already exists")
                    return False
                
                embeddings = []
                valid_images = []
                
                # Process each image
                for image_path in image_paths:
                    if not os.path.exists(image_path):
                        logger.warning(f"Image not found: {image_path}")
                        continue
                    
                    try:
                        # Load and process image
                        embedding = self._extract_face_embedding(image_path, confidence_threshold)
                        if embedding is not None:
                            embeddings.append(embedding)
                            valid_images.append(image_path)
                        else:
                            logger.warning(f"No face detected in: {image_path}")
                    except Exception as e:
                        logger.error(f"Error processing image {image_path}: {e}")
                        continue
                
                if not embeddings:
                    logger.error(f"No valid faces found in any of the provided images for user '{name}'")
                    return False
                
                # Calculate mean embedding
                mean_embedding = np.mean(embeddings, axis=0)
                mean_confidence = np.mean([e.confidence for e in embeddings])
                
                # Encrypt embedding
                encrypted_embedding = self.encryption_manager.encrypt_embedding(mean_embedding)
                
                # Store in database
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # Insert user
                    cursor.execute('''
                        INSERT INTO users (name, embedding, confidence)
                        VALUES (?, ?, ?)
                    ''', (name, encrypted_embedding, mean_confidence))
                    
                    user_id = cursor.lastrowid
                    
                    # Insert individual images
                    for i, (image_path, embedding) in enumerate(zip(valid_images, embeddings)):
                        encrypted_img_embedding = self.encryption_manager.encrypt_embedding(embedding.embedding)
                        cursor.execute('''
                            INSERT INTO user_images (user_id, image_path, embedding, confidence)
                            VALUES (?, ?, ?, ?)
                        ''', (user_id, image_path, encrypted_img_embedding, embedding.confidence))
                    
                    conn.commit()
                
                logger.info(f"Successfully registered user '{name}' with {len(valid_images)} images")
                return True
                
            except Exception as e:
                logger.error(f"Error registering face for user '{name}': {e}")
                return False
    
    def _extract_face_embedding(self, image_path: str, 
                               confidence_threshold: float = 0.6) -> Optional[FaceEmbedding]:
        """
        Extract face embedding from image.
        
        Args:
            image_path: Path to image file
            confidence_threshold: Minimum confidence for face detection
            
        Returns:
            Face embedding or None if no face detected
        """
        try:
            # Load image
            image = face_recognition.load_image_file(image_path)
            
            # Find face locations
            face_locations = face_recognition.face_locations(image, model='hog')
            
            if not face_locations:
                return None
            
            # Use the largest face if multiple faces found
            face_locations = sorted(face_locations, 
                                  key=lambda x: (x[2] - x[0]) * (x[1] - x[3]), 
                                  reverse=True)
            
            # Extract embedding
            face_encodings = face_recognition.face_encodings(image, face_locations)
            
            if not face_encodings:
                return None
            
            # Return embedding with confidence
            embedding = face_encodings[0]
            confidence = 1.0  # face_recognition doesn't provide confidence, assume high
            
            return FaceEmbedding(
                name="",  # Will be set by caller
                embedding=embedding,
                confidence=confidence
            )
            
        except Exception as e:
            logger.error(f"Error extracting face embedding from {image_path}: {e}")
            return None
    
    def get_user_embedding(self, name: str) -> Optional[np.ndarray]:
        """
        Get user's face embedding.
        
        Args:
            name: User name
            
        Returns:
            Face embedding or None if user not found
        """
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute('SELECT embedding FROM users WHERE name = ?', (name,))
                    result = cursor.fetchone()
                    
                    if result:
                        encrypted_embedding = result[0]
                        return self.encryption_manager.decrypt_embedding(encrypted_embedding)
                    
                    return None
                    
            except Exception as e:
                logger.error(f"Error getting embedding for user '{name}': {e}")
                return None
    
    def get_all_users(self) -> List[Dict[str, Any]]:
        """
        Get all registered users.
        
        Returns:
            List of user information dictionaries
        """
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute('''
                        SELECT name, confidence, created_at, updated_at
                        FROM users
                        ORDER BY name
                    ''')
                    
                    users = []
                    for row in cursor.fetchall():
                        users.append({
                            'name': row[0],
                            'confidence': row[1],
                            'created_at': row[2],
                            'updated_at': row[3]
                        })
                    
                    return users
                    
            except Exception as e:
                logger.error(f"Error getting all users: {e}")
                return []
    
    def user_exists(self, name: str) -> bool:
        """
        Check if user exists.
        
        Args:
            name: User name
            
        Returns:
            True if user exists, False otherwise
        """
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    cursor.execute('SELECT COUNT(*) FROM users WHERE name = ?', (name,))
                    count = cursor.fetchone()[0]
                    return count > 0
                    
            except Exception as e:
                logger.error(f"Error checking if user exists: {e}")
                return False
    
    def delete_user(self, name: str) -> bool:
        """
        Delete user and all associated data.
        
        Args:
            name: User name
            
        Returns:
            True if deletion successful, False otherwise
        """
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # Delete user (cascade will delete user_images)
                    cursor.execute('DELETE FROM users WHERE name = ?', (name,))
                    deleted_count = cursor.rowcount
                    
                    conn.commit()
                    
                    if deleted_count > 0:
                        logger.info(f"Successfully deleted user '{name}'")
                        return True
                    else:
                        logger.warning(f"User '{name}' not found for deletion")
                        return False
                        
            except Exception as e:
                logger.error(f"Error deleting user '{name}': {e}")
                return False
    
    def clear_all_data(self) -> bool:
        """
        Clear all user data from database.
        
        Returns:
            True if successful, False otherwise
        """
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # Delete all data
                    cursor.execute('DELETE FROM user_images')
                    cursor.execute('DELETE FROM users')
                    
                    # Reset auto-increment counters
                    cursor.execute('DELETE FROM sqlite_sequence WHERE name IN ("users", "user_images")')
                    
                    conn.commit()
                
                logger.info("Successfully cleared all user data")
                return True
                
            except Exception as e:
                logger.error(f"Error clearing all data: {e}")
                return False
    
    def get_database_stats(self) -> Dict[str, Any]:
        """
        Get database statistics.
        
        Returns:
            Dictionary with database statistics
        """
        with self._lock:
            try:
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # Get user count
                    cursor.execute('SELECT COUNT(*) FROM users')
                    user_count = cursor.fetchone()[0]
                    
                    # Get image count
                    cursor.execute('SELECT COUNT(*) FROM user_images')
                    image_count = cursor.fetchone()[0]
                    
                    # Get database size
                    db_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0
                    
                    return {
                        'user_count': user_count,
                        'image_count': image_count,
                        'database_size_bytes': db_size,
                        'database_size_mb': db_size / (1024 * 1024)
                    }
                    
            except Exception as e:
                logger.error(f"Error getting database stats: {e}")
                return {}
    
    def cleanup_old_data(self, max_age_days: int = 365) -> int:
        """
        Clean up old data based on age.
        
        Args:
            max_age_days: Maximum age in days
            
        Returns:
            Number of records deleted
        """
        with self._lock:
            try:
                cutoff_date = datetime.now() - timedelta(days=max_age_days)
                
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.cursor()
                    
                    # Delete old user images
                    cursor.execute('''
                        DELETE FROM user_images 
                        WHERE created_at < ?
                    ''', (cutoff_date.isoformat(),))
                    
                    deleted_images = cursor.rowcount
                    
                    # Delete users with no remaining images
                    cursor.execute('''
                        DELETE FROM users 
                        WHERE id NOT IN (SELECT DISTINCT user_id FROM user_images)
                        AND created_at < ?
                    ''', (cutoff_date.isoformat(),))
                    
                    deleted_users = cursor.rowcount
                    
                    conn.commit()
                
                total_deleted = deleted_images + deleted_users
                logger.info(f"Cleaned up {total_deleted} old records")
                return total_deleted
                
            except Exception as e:
                logger.error(f"Error cleaning up old data: {e}")
                return 0
    
    def backup_database(self, backup_path: str) -> bool:
        """
        Create backup of database.
        
        Args:
            backup_path: Path for backup file
            
        Returns:
            True if backup successful, False otherwise
        """
        try:
            import shutil
            ensure_directory(Path(backup_path).parent)
            shutil.copy2(self.db_path, backup_path)
            logger.info(f"Database backed up to: {backup_path}")
            return True
        except Exception as e:
            logger.error(f"Error creating database backup: {e}")
            return False
    
    def restore_database(self, backup_path: str) -> bool:
        """
        Restore database from backup.
        
        Args:
            backup_path: Path to backup file
            
        Returns:
            True if restore successful, False otherwise
        """
        try:
            if not os.path.exists(backup_path):
                logger.error(f"Backup file not found: {backup_path}")
                return False
            
            import shutil
            shutil.copy2(backup_path, self.db_path)
            logger.info(f"Database restored from: {backup_path}")
            return True
        except Exception as e:
            logger.error(f"Error restoring database: {e}")
            return False


# Global registry instance
_registry: Optional[FaceRegistry] = None


def get_registry() -> FaceRegistry:
    """Get global face registry instance."""
    global _registry
    if _registry is None:
        _registry = FaceRegistry()
    return _registry


def register_face_from_images(name: str, image_paths: List[str]) -> bool:
    """
    Convenience function to register a face from images.
    
    Args:
        name: User name
        image_paths: List of image file paths
        
    Returns:
        True if registration successful, False otherwise
    """
    registry = get_registry()
    return registry.register_face(name, image_paths)


def get_user_embedding(name: str) -> Optional[np.ndarray]:
    """
    Convenience function to get user embedding.
    
    Args:
        name: User name
        
    Returns:
        Face embedding or None if user not found
    """
    registry = get_registry()
    return registry.get_user_embedding(name)


def list_users() -> List[Dict[str, Any]]:
    """
    Convenience function to list all users.
    
    Returns:
        List of user information dictionaries
    """
    registry = get_registry()
    return registry.get_all_users()


def delete_user(name: str) -> bool:
    """
    Convenience function to delete a user.
    
    Args:
        name: User name
        
    Returns:
        True if deletion successful, False otherwise
    """
    registry = get_registry()
    return registry.delete_user(name)
