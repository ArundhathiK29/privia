"""
Configuration management for PriviaCam.
Handles loading and validation of configuration settings.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class DetectionConfig:
    """Configuration for face detection."""
    primary_detector: str = "mediapipe"
    fallback_detector: str = "opencv_dnn"
    confidence_threshold: float = 0.5
    min_face_size: int = 50
    detection_interval: int = 3
    max_faces: int = 10


@dataclass
class RecognitionConfig:
    """Configuration for face recognition."""
    similarity_threshold: float = 0.55
    embedding_model: str = "face_recognition"
    embedding_size: int = 128
    recognition_confidence: float = 0.6


@dataclass
class BlurConfig:
    """Configuration for blur effects."""
    types: List[str] = field(default_factory=lambda: ["gaussian", "pixelate", "mosaic"])
    default_type: str = "gaussian"
    default_intensity: int = 5
    min_intensity: int = 1
    max_intensity: int = 10
    gaussian_kernel_size: int = 21
    pixelate_block_size: int = 20
    mosaic_block_size: int = 15


@dataclass
class PerformanceConfig:
    """Configuration for performance optimization."""
    target_fps: int = 30
    input_resolution: List[int] = field(default_factory=lambda: [640, 360])
    output_resolution: List[int] = field(default_factory=lambda: [1280, 720])
    use_gpu: bool = True
    gpu_device: int = 0
    max_workers: int = 4
    async_processing: bool = True


@dataclass
class DatabaseConfig:
    """Configuration for database settings."""
    db_path: str = "data/registry.db"
    encryption_key_path: str = "data/keys/encryption.key"
    key_derivation_iterations: int = 100000
    max_users: int = 1000
    cleanup_interval: int = 86400


@dataclass
class SecurityConfig:
    """Configuration for security settings."""
    max_storage_days: int = 365
    log_anonymization_stats: bool = True
    store_face_images: bool = False
    require_consent: bool = True
    consent_timeout: int = 30


@dataclass
class UIConfig:
    """Configuration for user interface."""
    streamlit_port: int = 8501
    streamlit_host: str = "localhost"
    show_fps: bool = True
    show_face_count: bool = True
    show_confidence: bool = True
    keyboard_controls: bool = True
    mouse_controls: bool = True


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    log_file: str = "logs/privia_cam.log"
    max_log_size: int = 10485760
    backup_count: int = 5
    log_detection: bool = True
    log_recognition: bool = True
    log_performance: bool = True
    log_security: bool = True


@dataclass
class ModelsConfig:
    """Configuration for model paths."""
    mediapipe_model: str = "models/face_detection_short_range.tflite"
    opencv_prototxt: str = "models/opencv_face_detector.pbtxt"
    opencv_weights: str = "models/opencv_face_detector_uint8.pb"
    insightface_model: str = "models/buffalo_l.onnx"


@dataclass
class CameraConfig:
    """Configuration for camera settings."""
    device_id: int = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    auto_exposure: bool = True
    auto_white_balance: bool = True
    fallback_resolution: List[int] = field(default_factory=lambda: [640, 480])
    fallback_fps: int = 15


@dataclass
class DevelopmentConfig:
    """Configuration for development settings."""
    debug_mode: bool = False
    test_mode: bool = False
    mock_camera: bool = False
    profile_performance: bool = False
    save_debug_frames: bool = False


@dataclass
class PriviaCamConfig:
    """Main configuration class for PriviaCam."""
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    recognition: RecognitionConfig = field(default_factory=RecognitionConfig)
    blur: BlurConfig = field(default_factory=BlurConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    models: ModelsConfig = field(default_factory=ModelsConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    development: DevelopmentConfig = field(default_factory=DevelopmentConfig)


class ConfigManager:
    """Manages configuration loading, validation, and updates."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file. If None, uses default path.
        """
        self.config_path = config_path or self._get_default_config_path()
        self.config: Optional[PriviaCamConfig] = None
        self._load_config()
    
    def _get_default_config_path(self) -> str:
        """Get default configuration file path."""
        # Get the directory containing this file
        current_dir = Path(__file__).parent
        return str(current_dir / "config.yaml")
    
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        try:
            if not os.path.exists(self.config_path):
                logger.warning(f"Config file not found at {self.config_path}, using defaults")
                self.config = PriviaCamConfig()
                return
            
            with open(self.config_path, 'r', encoding='utf-8') as file:
                config_data = yaml.safe_load(file)
            
            if not config_data:
                logger.warning("Empty config file, using defaults")
                self.config = PriviaCamConfig()
                return
            
            # Convert dict to dataclass
            self.config = self._dict_to_config(config_data)
            logger.info(f"Configuration loaded from {self.config_path}")
            
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            logger.info("Using default configuration")
            self.config = PriviaCamConfig()
    
    def _dict_to_config(self, config_dict: Dict[str, Any]) -> PriviaCamConfig:
        """Convert dictionary to PriviaCamConfig dataclass."""
        config = PriviaCamConfig()
        
        # Map each section
        if 'detection' in config_dict:
            config.detection = DetectionConfig(**config_dict['detection'])
        
        if 'recognition' in config_dict:
            config.recognition = RecognitionConfig(**config_dict['recognition'])
        
        if 'blur' in config_dict:
            config.blur = BlurConfig(**config_dict['blur'])
        
        if 'performance' in config_dict:
            config.performance = PerformanceConfig(**config_dict['performance'])
        
        if 'database' in config_dict:
            config.database = DatabaseConfig(**config_dict['database'])
        
        if 'security' in config_dict:
            config.security = SecurityConfig(**config_dict['security'])
        
        if 'ui' in config_dict:
            config.ui = UIConfig(**config_dict['ui'])
        
        if 'logging' in config_dict:
            config.logging = LoggingConfig(**config_dict['logging'])
        
        if 'models' in config_dict:
            config.models = ModelsConfig(**config_dict['models'])
        
        if 'camera' in config_dict:
            config.camera = CameraConfig(**config_dict['camera'])
        
        if 'development' in config_dict:
            config.development = DevelopmentConfig(**config_dict['development'])
        
        return config
    
    def get_config(self) -> PriviaCamConfig:
        """Get current configuration."""
        if self.config is None:
            self._load_config()
        return self.config
    
    def update_config(self, section: str, updates: Dict[str, Any]) -> None:
        """
        Update configuration section.
        
        Args:
            section: Configuration section name
            updates: Dictionary of updates to apply
        """
        if self.config is None:
            self.config = PriviaCamConfig()
        
        # Get the section object
        section_obj = getattr(self.config, section, None)
        if section_obj is None:
            logger.error(f"Unknown configuration section: {section}")
            return
        
        # Update the section
        for key, value in updates.items():
            if hasattr(section_obj, key):
                setattr(section_obj, key, value)
                logger.info(f"Updated {section}.{key} = {value}")
            else:
                logger.warning(f"Unknown configuration key: {section}.{key}")
    
    def save_config(self, path: Optional[str] = None) -> None:
        """
        Save current configuration to file.
        
        Args:
            path: Path to save configuration. If None, uses current config path.
        """
        save_path = path or self.config_path
        
        try:
            # Convert dataclass to dictionary
            config_dict = self._config_to_dict(self.config)
            
            # Ensure directory exists
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # Save to YAML file
            with open(save_path, 'w', encoding='utf-8') as file:
                yaml.dump(config_dict, file, default_flow_style=False, indent=2)
            
            logger.info(f"Configuration saved to {save_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def _config_to_dict(self, config: PriviaCamConfig) -> Dict[str, Any]:
        """Convert PriviaCamConfig dataclass to dictionary."""
        config_dict = {}
        
        # Convert each section
        config_dict['detection'] = self._dataclass_to_dict(config.detection)
        config_dict['recognition'] = self._dataclass_to_dict(config.recognition)
        config_dict['blur'] = self._dataclass_to_dict(config.blur)
        config_dict['performance'] = self._dataclass_to_dict(config.performance)
        config_dict['database'] = self._dataclass_to_dict(config.database)
        config_dict['security'] = self._dataclass_to_dict(config.security)
        config_dict['ui'] = self._dataclass_to_dict(config.ui)
        config_dict['logging'] = self._dataclass_to_dict(config.logging)
        config_dict['models'] = self._dataclass_to_dict(config.models)
        config_dict['camera'] = self._dataclass_to_dict(config.camera)
        config_dict['development'] = self._dataclass_to_dict(config.development)
        
        return config_dict
    
    def _dataclass_to_dict(self, obj) -> Dict[str, Any]:
        """Convert dataclass to dictionary."""
        if hasattr(obj, '__dataclass_fields__'):
            return {field.name: getattr(obj, field.name) for field in obj.__dataclass_fields__.values()}
        return {}
    
    def validate_config(self) -> List[str]:
        """
        Validate current configuration.
        
        Returns:
            List of validation errors (empty if valid)
        """
        errors = []
        
        if self.config is None:
            errors.append("Configuration not loaded")
            return errors
        
        # Validate detection settings
        if self.config.detection.confidence_threshold < 0 or self.config.detection.confidence_threshold > 1:
            errors.append("Detection confidence threshold must be between 0 and 1")
        
        if self.config.detection.min_face_size < 10:
            errors.append("Minimum face size must be at least 10 pixels")
        
        # Validate recognition settings
        if self.config.recognition.similarity_threshold < 0 or self.config.recognition.similarity_threshold > 1:
            errors.append("Recognition similarity threshold must be between 0 and 1")
        
        # Validate blur settings
        if self.config.blur.default_intensity < self.config.blur.min_intensity:
            errors.append("Default blur intensity must be >= minimum intensity")
        
        if self.config.blur.default_intensity > self.config.blur.max_intensity:
            errors.append("Default blur intensity must be <= maximum intensity")
        
        # Validate performance settings
        if self.config.performance.target_fps < 1:
            errors.append("Target FPS must be at least 1")
        
        if len(self.config.performance.input_resolution) != 2:
            errors.append("Input resolution must have exactly 2 values [width, height]")
        
        if len(self.config.performance.output_resolution) != 2:
            errors.append("Output resolution must have exactly 2 values [width, height]")
        
        return errors


# Global configuration instance
_config_manager: Optional[ConfigManager] = None


def get_config() -> PriviaCamConfig:
    """Get global configuration instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager.get_config()


def get_config_manager() -> ConfigManager:
    """Get global configuration manager instance."""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def reload_config() -> None:
    """Reload configuration from file."""
    global _config_manager
    if _config_manager is not None:
        _config_manager._load_config()
