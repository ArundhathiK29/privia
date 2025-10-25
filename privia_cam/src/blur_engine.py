"""
Blur engine for PriviaCam.
Provides various blur effects for face anonymization.
"""

import cv2
import numpy as np
from typing import Tuple, Optional, Union, List
import logging
from enum import Enum

from .config import get_config
from .utils import get_logger, performance_timer

logger = get_logger(__name__)


class BlurType(Enum):
    """Available blur types."""
    GAUSSIAN = "gaussian"
    PIXELATE = "pixelate"
    MOSAIC = "mosaic"
    BOX = "box"
    MEDIAN = "median"


class BlurEngine:
    """Engine for applying various blur effects to face regions."""
    
    def __init__(self):
        """Initialize blur engine."""
        self.config = get_config()
        self.blur_config = self.config.blur
        
        # Default parameters
        self.default_intensity = self.blur_config.default_intensity
        self.min_intensity = self.blur_config.min_intensity
        self.max_intensity = self.blur_config.max_intensity
        
        # Blur-specific parameters
        self.gaussian_kernel_size = self.blur_config.gaussian_kernel_size
        self.pixelate_block_size = self.blur_config.pixelate_block_size
        self.mosaic_block_size = self.blur_config.mosaic_block_size
    
    def apply_blur(self, image: np.ndarray, bbox: Tuple[int, int, int, int], 
                   blur_type: Union[str, BlurType], intensity: Optional[int] = None) -> np.ndarray:
        """
        Apply blur effect to a region of the image.
        
        Args:
            image: Input image
            bbox: Bounding box (x, y, width, height)
            blur_type: Type of blur to apply
            intensity: Blur intensity (1-10), uses default if None
            
        Returns:
            Image with blur applied to the specified region
        """
        if intensity is None:
            intensity = self.default_intensity
        
        # Validate intensity
        intensity = max(self.min_intensity, min(self.max_intensity, intensity))
        
        # Convert string to enum if needed
        if isinstance(blur_type, str):
            try:
                blur_type = BlurType(blur_type.lower())
            except ValueError:
                logger.warning(f"Unknown blur type: {blur_type}, using gaussian")
                blur_type = BlurType.GAUSSIAN
        
        # Extract region
        x, y, w, h = bbox
        
        # Ensure coordinates are within image bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, image.shape[1] - x)
        h = min(h, image.shape[0] - y)
        
        if w <= 0 or h <= 0:
            logger.warning("Invalid bounding box for blur")
            return image
        
        # Extract face region
        face_region = image[y:y+h, x:x+w].copy()
        
        # Apply blur based on type
        if blur_type == BlurType.GAUSSIAN:
            blurred_region = self._apply_gaussian_blur(face_region, intensity)
        elif blur_type == BlurType.PIXELATE:
            blurred_region = self._apply_pixelate_blur(face_region, intensity)
        elif blur_type == BlurType.MOSAIC:
            blurred_region = self._apply_mosaic_blur(face_region, intensity)
        elif blur_type == BlurType.BOX:
            blurred_region = self._apply_box_blur(face_region, intensity)
        elif blur_type == BlurType.MEDIAN:
            blurred_region = self._apply_median_blur(face_region, intensity)
        else:
            logger.warning(f"Unsupported blur type: {blur_type}")
            blurred_region = self._apply_gaussian_blur(face_region, intensity)
        
        # Replace region in original image
        result_image = image.copy()
        result_image[y:y+h, x:x+w] = blurred_region
        
        return result_image
    
    @performance_timer("gaussian_blur")
    def _apply_gaussian_blur(self, region: np.ndarray, intensity: int) -> np.ndarray:
        """
        Apply Gaussian blur to region.
        
        Args:
            region: Face region to blur
            intensity: Blur intensity (1-10)
            
        Returns:
            Blurred region
        """
        # Calculate kernel size based on intensity
        # Higher intensity = larger kernel
        base_kernel_size = self.gaussian_kernel_size
        kernel_size = base_kernel_size + (intensity - 5) * 4
        
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        # Ensure minimum kernel size
        kernel_size = max(3, kernel_size)
        
        # Apply Gaussian blur
        return cv2.GaussianBlur(region, (kernel_size, kernel_size), 0)
    
    @performance_timer("pixelate_blur")
    def _apply_pixelate_blur(self, region: np.ndarray, intensity: int) -> np.ndarray:
        """
        Apply pixelate blur to region.
        
        Args:
            region: Face region to blur
            intensity: Blur intensity (1-10)
            
        Returns:
            Pixelated region
        """
        # Calculate block size based on intensity
        # Higher intensity = larger blocks
        base_block_size = self.pixelate_block_size
        block_size = base_block_size + (intensity - 5) * 3
        
        # Ensure minimum block size
        block_size = max(2, block_size)
        
        # Get region dimensions
        h, w = region.shape[:2]
        
        # Calculate number of blocks
        blocks_h = h // block_size
        blocks_w = w // block_size
        
        # Create pixelated version
        pixelated = region.copy()
        
        for i in range(blocks_h):
            for j in range(blocks_w):
                # Define block boundaries
                y1 = i * block_size
                y2 = min((i + 1) * block_size, h)
                x1 = j * block_size
                x2 = min((j + 1) * block_size, w)
                
                # Calculate average color for the block
                block = region[y1:y2, x1:x2]
                avg_color = np.mean(block, axis=(0, 1))
                
                # Fill block with average color
                pixelated[y1:y2, x1:x2] = avg_color
        
        return pixelated
    
    @performance_timer("mosaic_blur")
    def _apply_mosaic_blur(self, region: np.ndarray, intensity: int) -> np.ndarray:
        """
        Apply mosaic blur to region.
        
        Args:
            region: Face region to blur
            intensity: Blur intensity (1-10)
            
        Returns:
            Mosaic blurred region
        """
        # Calculate block size based on intensity
        # Higher intensity = larger blocks
        base_block_size = self.mosaic_block_size
        block_size = base_block_size + (intensity - 5) * 2
        
        # Ensure minimum block size
        block_size = max(2, block_size)
        
        # Get region dimensions
        h, w = region.shape[:2]
        
        # Create mosaic version
        mosaic = region.copy()
        
        # Process in blocks
        for i in range(0, h, block_size):
            for j in range(0, w, block_size):
                # Define block boundaries
                y1 = i
                y2 = min(i + block_size, h)
                x1 = j
                x2 = min(j + block_size, w)
                
                # Get block
                block = region[y1:y2, x1:x2]
                
                # Calculate average color
                avg_color = np.mean(block, axis=(0, 1))
                
                # Fill block with average color
                mosaic[y1:y2, x1:x2] = avg_color
        
        return mosaic
    
    @performance_timer("box_blur")
    def _apply_box_blur(self, region: np.ndarray, intensity: int) -> np.ndarray:
        """
        Apply box blur to region.
        
        Args:
            region: Face region to blur
            intensity: Blur intensity (1-10)
            
        Returns:
            Box blurred region
        """
        # Calculate kernel size based on intensity
        kernel_size = 3 + (intensity - 1) * 2
        
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        # Apply box filter
        return cv2.boxFilter(region, -1, (kernel_size, kernel_size))
    
    @performance_timer("median_blur")
    def _apply_median_blur(self, region: np.ndarray, intensity: int) -> np.ndarray:
        """
        Apply median blur to region.
        
        Args:
            region: Face region to blur
            intensity: Blur intensity (1-10)
            
        Returns:
            Median blurred region
        """
        # Calculate kernel size based on intensity
        kernel_size = 3 + (intensity - 1) * 2
        
        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        # Apply median filter
        return cv2.medianBlur(region, kernel_size)
    
    def apply_multiple_blurs(self, image: np.ndarray, 
                           bboxes: List[Tuple[int, int, int, int]], 
                           blur_type: Union[str, BlurType], 
                           intensity: Optional[int] = None) -> np.ndarray:
        """
        Apply blur to multiple regions in an image.
        
        Args:
            image: Input image
            bboxes: List of bounding boxes (x, y, width, height)
            blur_type: Type of blur to apply
            intensity: Blur intensity (1-10)
            
        Returns:
            Image with blur applied to all specified regions
        """
        result_image = image.copy()
        
        for bbox in bboxes:
            result_image = self.apply_blur(result_image, bbox, blur_type, intensity)
        
        return result_image
    
    def get_available_blur_types(self) -> List[str]:
        """
        Get list of available blur types.
        
        Returns:
            List of blur type names
        """
        return [blur_type.value for blur_type in BlurType]
    
    def validate_blur_type(self, blur_type: str) -> bool:
        """
        Validate if blur type is supported.
        
        Args:
            blur_type: Blur type to validate
            
        Returns:
            True if valid, False otherwise
        """
        try:
            BlurType(blur_type.lower())
            return True
        except ValueError:
            return False
    
    def get_blur_parameters(self, blur_type: Union[str, BlurType]) -> dict:
        """
        Get parameters for a specific blur type.
        
        Args:
            blur_type: Blur type
            
        Returns:
            Dictionary of parameters
        """
        if isinstance(blur_type, str):
            try:
                blur_type = BlurType(blur_type.lower())
            except ValueError:
                return {}
        
        if blur_type == BlurType.GAUSSIAN:
            return {
                'kernel_size': self.gaussian_kernel_size,
                'description': 'Gaussian blur with configurable kernel size'
            }
        elif blur_type == BlurType.PIXELATE:
            return {
                'block_size': self.pixelate_block_size,
                'description': 'Pixelate effect with configurable block size'
            }
        elif blur_type == BlurType.MOSAIC:
            return {
                'block_size': self.mosaic_block_size,
                'description': 'Mosaic effect with configurable block size'
            }
        elif blur_type == BlurType.BOX:
            return {
                'description': 'Box filter blur'
            }
        elif blur_type == BlurType.MEDIAN:
            return {
                'description': 'Median filter blur'
            }
        else:
            return {}
    
    def set_intensity_range(self, min_intensity: int, max_intensity: int) -> None:
        """
        Set intensity range for blur effects.
        
        Args:
            min_intensity: Minimum intensity (1-10)
            max_intensity: Maximum intensity (1-10)
        """
        if 1 <= min_intensity <= 10 and 1 <= max_intensity <= 10 and min_intensity <= max_intensity:
            self.min_intensity = min_intensity
            self.max_intensity = max_intensity
            logger.info(f"Intensity range set to {min_intensity}-{max_intensity}")
        else:
            logger.warning("Invalid intensity range")
    
    def set_default_intensity(self, intensity: int) -> None:
        """
        Set default blur intensity.
        
        Args:
            intensity: Default intensity (1-10)
        """
        if self.min_intensity <= intensity <= self.max_intensity:
            self.default_intensity = intensity
            logger.info(f"Default intensity set to {intensity}")
        else:
            logger.warning(f"Invalid default intensity: {intensity}")
    
    def get_intensity_info(self) -> dict:
        """
        Get intensity configuration information.
        
        Returns:
            Dictionary with intensity information
        """
        return {
            'default_intensity': self.default_intensity,
            'min_intensity': self.min_intensity,
            'max_intensity': self.max_intensity,
            'range': f"{self.min_intensity}-{self.max_intensity}"
        }


class BlurEffect:
    """Represents a blur effect configuration."""
    
    def __init__(self, blur_type: Union[str, BlurType], intensity: int = 5):
        """
        Initialize blur effect.
        
        Args:
            blur_type: Type of blur
            intensity: Blur intensity (1-10)
        """
        if isinstance(blur_type, str):
            try:
                self.blur_type = BlurType(blur_type.lower())
            except ValueError:
                logger.warning(f"Unknown blur type: {blur_type}, using gaussian")
                self.blur_type = BlurType.GAUSSIAN
        else:
            self.blur_type = blur_type
        
        self.intensity = max(1, min(10, intensity))
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            'blur_type': self.blur_type.value,
            'intensity': self.intensity
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> 'BlurEffect':
        """Create from dictionary."""
        return cls(
            blur_type=data.get('blur_type', 'gaussian'),
            intensity=data.get('intensity', 5)
        )


# Global blur engine instance
_blur_engine: Optional[BlurEngine] = None


def get_blur_engine() -> BlurEngine:
    """Get global blur engine instance."""
    global _blur_engine
    if _blur_engine is None:
        _blur_engine = BlurEngine()
    return _blur_engine


def apply_blur(image: np.ndarray, bbox: Tuple[int, int, int, int], 
               blur_type: Union[str, BlurType], intensity: Optional[int] = None) -> np.ndarray:
    """
    Convenience function to apply blur to image region.
    
    Args:
        image: Input image
        bbox: Bounding box (x, y, width, height)
        blur_type: Type of blur to apply
        intensity: Blur intensity (1-10)
        
    Returns:
        Image with blur applied
    """
    engine = get_blur_engine()
    return engine.apply_blur(image, bbox, blur_type, intensity)


def apply_multiple_blurs(image: np.ndarray, bboxes: List[Tuple[int, int, int, int]], 
                        blur_type: Union[str, BlurType], intensity: Optional[int] = None) -> np.ndarray:
    """
    Convenience function to apply blur to multiple regions.
    
    Args:
        image: Input image
        bboxes: List of bounding boxes
        blur_type: Type of blur to apply
        intensity: Blur intensity (1-10)
        
    Returns:
        Image with blur applied to all regions
    """
    engine = get_blur_engine()
    return engine.apply_multiple_blurs(image, bboxes, blur_type, intensity)
