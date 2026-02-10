"""
Configuration Management Module for Data Ingestion

Handles loading, validation, and management of configuration settings
for the data ingestion system.
"""

import os
import yaml
import json
from typing import Dict, Any, Optional, Union
from pathlib import Path
import logging
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class ValidationConfig:
    """Configuration for file validation"""
    max_file_sizes: Dict[str, int]
    max_pages: int
    blocked_extensions: list
    enable_security_scan: bool
    strict_type_validation: bool

@dataclass
class ParsingConfig:
    """Configuration for document parsing"""
    preserve_layout: bool
    extract_sections: bool
    clean_text: bool
    section_patterns: Dict[str, Dict[str, list]]

@dataclass
class MetadataConfig:
    """Configuration for metadata management"""
    storage_type: str
    metadata_dir: str
    database: Dict[str, Any]
    enable_duplicate_detection: bool
    retention_period: int

@dataclass
class SecurityConfig:
    """Configuration for security scanning"""
    enable_security_scan: bool
    enable_deep_scan: bool
    max_file_size: int
    risk_threshold: float
    enable_content_sanitization: bool
    exclude_patterns: list

@dataclass
class LoggingConfig:
    """Configuration for logging"""
    level: str
    file: str
    console: bool
    format: str
    rotation: Dict[str, Any]
    components: Dict[str, str]

@dataclass
class PerformanceConfig:
    """Configuration for performance optimization"""
    enable_caching: bool
    cache_dir: str
    cache_ttl: int
    memory_limit: int
    enable_memory_monitoring: bool
    processing_timeout: int

class ConfigManager:
    """
    Configuration manager for data ingestion system.
    
    Features:
    - YAML/JSON configuration loading
    - Environment variable override
    - Configuration validation
    - Default value management
    - Runtime configuration updates
    """
    
    DEFAULT_CONFIG_PATHS = [
        'config/data_ingestion_config.yaml',
        'config/data_ingestion_config.json',
        '../config/data_ingestion_config.yaml',
        '../../config/data_ingestion_config.yaml'
    ]
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = {}
        self._load_config()
        self._validate_config()
    
    def _load_config(self):
        """Load configuration from file and environment variables."""
        # Find configuration file
        config_file = self._find_config_file()
        
        if config_file and config_file.exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    if config_file.suffix.lower() == '.yaml' or config_file.suffix.lower() == '.yml':
                        self.config = yaml.safe_load(f)
                    elif config_file.suffix.lower() == '.json':
                        self.config = json.load(f)
                    else:
                        raise ValueError(f"Unsupported config file format: {config_file.suffix}")
                
                logger.info(f"Loaded configuration from {config_file}")
            except Exception as e:
                logger.error(f"Failed to load configuration from {config_file}: {e}")
                self.config = self._get_default_config()
        else:
            logger.warning("Configuration file not found, using defaults")
            self.config = self._get_default_config()
        
        # Override with environment variables
        self._apply_environment_overrides()
    
    def _find_config_file(self) -> Optional[Path]:
        """Find configuration file in standard locations."""
        if self.config_path:
            config_path = Path(self.config_path)
            if config_path.exists():
                return config_path
        
        # Try default paths
        for path_str in self.DEFAULT_CONFIG_PATHS:
            path = Path(path_str)
            if path.exists():
                return path
        
        return None
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'general': {
                'max_workers': 4,
                'enable_parallel': True,
                'chunk_size': 10,
                'max_batch_size': 100,
                'default_encoding': 'utf-8',
                'enable_progress_tracking': True
            },
            'validation': {
                'max_file_sizes': {
                    'resume': 10485760,  # 10MB
                    'job_description': 5242880,  # 5MB
                    'batch': 52428800  # 50MB
                },
                'max_pages': 20,
                'blocked_extensions': ['.exe', '.bat', '.cmd', '.com', '.pif', '.scr', '.vbs', '.js'],
                'enable_security_scan': True,
                'strict_type_validation': True
            },
            'parsing': {
                'resume': {
                    'preserve_layout': True,
                    'extract_sections': True,
                    'clean_text': True
                },
                'job_description': {
                    'preserve_layout': True,
                    'extract_sections': True,
                    'clean_text': True
                }
            },
            'metadata': {
                'storage_type': 'file',
                'metadata_dir': 'data/metadata',
                'database': {
                    'db_type': 'sqlite',
                    'database_file': 'data/metadata.db'
                },
                'enable_duplicate_detection': True,
                'retention_period': 365
            },
            'security': {
                'enable_security_scan': True,
                'enable_deep_scan': True,
                'max_file_size': 52428800,  # 50MB
                'risk_threshold': 7.0,
                'enable_content_sanitization': True,
                'exclude_patterns': ['*.log', '*.tmp', '*.bak']
            },
            'logging': {
                'level': 'INFO',
                'file': 'logs/data_ingestion.log',
                'console': True,
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'rotation': {
                    'enabled': True,
                    'max_size': 10485760,  # 10MB
                    'backup_count': 5
                },
                'components': {
                    'validators': 'INFO',
                    'parsers': 'INFO',
                    'metadata': 'INFO',
                    'batch_processor': 'INFO',
                    'security': 'WARNING'
                }
            },
            'performance': {
                'enable_caching': True,
                'cache_dir': 'data/cache',
                'cache_ttl': 3600,
                'memory_limit': 1024,
                'enable_memory_monitoring': True,
                'processing_timeout': 300
            }
        }
    
    def _apply_environment_overrides(self):
        """Apply environment variable overrides to configuration."""
        env_mappings = {
            'DATA_INGESTION_MAX_WORKERS': ('general', 'max_workers', int),
            'DATA_INGESTION_ENABLE_PARALLEL': ('general', 'enable_parallel', bool),
            'DATA_INGESTION_CHUNK_SIZE': ('general', 'chunk_size', int),
            'DATA_INGESTION_MAX_BATCH_SIZE': ('general', 'max_batch_size', int),
            'DATA_INGESTION_DEFAULT_ENCODING': ('general', 'default_encoding', str),
            
            'DATA_INGESTION_MAX_RESUME_SIZE': ('validation', 'max_file_sizes', 'resume', int),
            'DATA_INGESTION_MAX_JD_SIZE': ('validation', 'max_file_sizes', 'job_description', int),
            'DATA_INGESTION_MAX_PAGES': ('validation', 'max_pages', int),
            'DATA_INGESTION_ENABLE_SECURITY_SCAN': ('validation', 'enable_security_scan', bool),
            
            'DATA_INGESTION_METADATA_STORAGE': ('metadata', 'storage_type', str),
            'DATA_INGESTION_METADATA_DIR': ('metadata', 'metadata_dir', str),
            'DATA_INGESTION_ENABLE_DUPLICATE_DETECTION': ('metadata', 'enable_duplicate_detection', bool),
            
            'DATA_INGESTION_SECURITY_RISK_THRESHOLD': ('security', 'risk_threshold', float),
            'DATA_INGESTION_ENABLE_CONTENT_SANITIZATION': ('security', 'enable_content_sanitization', bool),
            
            'DATA_INGESTION_LOG_LEVEL': ('logging', 'level', str),
            'DATA_INGESTION_LOG_FILE': ('logging', 'file', str),
            'DATA_INGESTION_LOG_CONSOLE': ('logging', 'console', bool),
            
            'DATA_INGESTION_ENABLE_CACHING': ('performance', 'enable_caching', bool),
            'DATA_INGESTION_CACHE_DIR': ('performance', 'cache_dir', str),
            'DATA_INGESTION_CACHE_TTL': ('performance', 'cache_ttl', int),
            'DATA_INGESTION_MEMORY_LIMIT': ('performance', 'memory_limit', int),
            'DATA_INGESTION_PROCESSING_TIMEOUT': ('performance', 'processing_timeout', int)
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                try:
                    # Navigate to the configuration location
                    current = self.config
                    for key in config_path[:-2]:
                        if key not in current:
                            current[key] = {}
                        current = current[key]
                    
                    # Handle nested dictionary for max_file_sizes
                    if len(config_path) == 4:
                        dict_key, final_key = config_path[-2], config_path[-1]
                        if dict_key not in current:
                            current[dict_key] = {}
                        
                        # Convert value to appropriate type
                        value_type = config_path[-1]
                        if value_type == int:
                            current[dict_key][final_key] = int(env_value)
                        elif value_type == float:
                            current[dict_key][final_key] = float(env_value)
                        elif value_type == bool:
                            current[dict_key][final_key] = env_value.lower() in ('true', '1', 'yes', 'on')
                        else:
                            current[dict_key][final_key] = env_value
                    else:
                        # Handle simple key-value pairs
                        final_key, value_type = config_path[-2], config_path[-1]
                        if value_type == int:
                            current[final_key] = int(env_value)
                        elif value_type == float:
                            current[final_key] = float(env_value)
                        elif value_type == bool:
                            current[final_key] = env_value.lower() in ('true', '1', 'yes', 'on')
                        else:
                            current[final_key] = env_value
                    
                    logger.info(f"Applied environment override: {env_var}")
                
                except (ValueError, KeyError) as e:
                    logger.warning(f"Failed to apply environment override {env_var}: {e}")
    
    def _validate_config(self):
        """Validate configuration values."""
        try:
            # Validate general settings
            general = self.config.get('general', {})
            if general.get('max_workers', 0) <= 0:
                raise ValueError("max_workers must be positive")
            if general.get('chunk_size', 0) <= 0:
                raise ValueError("chunk_size must be positive")
            if general.get('max_batch_size', 0) <= 0:
                raise ValueError("max_batch_size must be positive")
            
            # Validate validation settings
            validation = self.config.get('validation', {})
            max_sizes = validation.get('max_file_sizes', {})
            for doc_type, size in max_sizes.items():
                if size <= 0:
                    raise ValueError(f"max_file_sizes.{doc_type} must be positive")
            
            # Validate metadata settings
            metadata = self.config.get('metadata', {})
            if metadata.get('storage_type') not in ['file', 'database']:
                raise ValueError("metadata.storage_type must be 'file' or 'database'")
            
            # Validate security settings
            security = self.config.get('security', {})
            risk_threshold = security.get('risk_threshold', 0)
            if not (0 <= risk_threshold <= 10):
                raise ValueError("security.risk_threshold must be between 0 and 10")
            
            # Validate logging settings
            logging_config = self.config.get('logging', {})
            valid_log_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
            if logging_config.get('level') not in valid_log_levels:
                raise ValueError(f"logging.level must be one of {valid_log_levels}")
            
            logger.info("Configuration validation passed")
        
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            raise
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        current = self.config
        
        try:
            for k in keys:
                current = current[k]
            return current
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """
        Set configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        current = self.config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        # Set the value
        current[keys[-1]] = value
        logger.info(f"Configuration updated: {key} = {value}")
    
    def get_validation_config(self) -> ValidationConfig:
        """Get validation configuration."""
        validation = self.config.get('validation', {})
        return ValidationConfig(
            max_file_sizes=validation.get('max_file_sizes', {}),
            max_pages=validation.get('max_pages', 20),
            blocked_extensions=validation.get('blocked_extensions', []),
            enable_security_scan=validation.get('enable_security_scan', True),
            strict_type_validation=validation.get('strict_type_validation', True)
        )
    
    def get_parsing_config(self, document_type: str = 'resume') -> ParsingConfig:
        """Get parsing configuration for specific document type."""
        parsing = self.config.get('parsing', {})
        doc_config = parsing.get(document_type, {})
        
        return ParsingConfig(
            preserve_layout=doc_config.get('preserve_layout', True),
            extract_sections=doc_config.get('extract_sections', True),
            clean_text=doc_config.get('clean_text', True),
            section_patterns=doc_config.get('section_patterns', {})
        )
    
    def get_metadata_config(self) -> MetadataConfig:
        """Get metadata configuration."""
        metadata = self.config.get('metadata', {})
        return MetadataConfig(
            storage_type=metadata.get('storage_type', 'file'),
            metadata_dir=metadata.get('metadata_dir', 'data/metadata'),
            database=metadata.get('database', {}),
            enable_duplicate_detection=metadata.get('enable_duplicate_detection', True),
            retention_period=metadata.get('retention_period', 365)
        )
    
    def get_security_config(self) -> SecurityConfig:
        """Get security configuration."""
        security = self.config.get('security', {})
        return SecurityConfig(
            enable_security_scan=security.get('enable_security_scan', True),
            enable_deep_scan=security.get('enable_deep_scan', True),
            max_file_size=security.get('max_file_size', 52428800),
            risk_threshold=security.get('risk_threshold', 7.0),
            enable_content_sanitization=security.get('enable_content_sanitization', True),
            exclude_patterns=security.get('exclude_patterns', [])
        )
    
    def get_logging_config(self) -> LoggingConfig:
        """Get logging configuration."""
        logging_config = self.config.get('logging', {})
        return LoggingConfig(
            level=logging_config.get('level', 'INFO'),
            file=logging_config.get('file', 'logs/data_ingestion.log'),
            console=logging_config.get('console', True),
            format=logging_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
            rotation=logging_config.get('rotation', {}),
            components=logging_config.get('components', {})
        )
    
    def get_performance_config(self) -> PerformanceConfig:
        """Get performance configuration."""
        performance = self.config.get('performance', {})
        return PerformanceConfig(
            enable_caching=performance.get('enable_caching', True),
            cache_dir=performance.get('cache_dir', 'data/cache'),
            cache_ttl=performance.get('cache_ttl', 3600),
            memory_limit=performance.get('memory_limit', 1024),
            enable_memory_monitoring=performance.get('enable_memory_monitoring', True),
            processing_timeout=performance.get('processing_timeout', 300)
        )
    
    def save_config(self, file_path: Optional[str] = None):
        """
        Save current configuration to file.
        
        Args:
            file_path: Path to save configuration (optional)
        """
        if file_path is None:
            file_path = self.config_path or 'config/data_ingestion_config.yaml'
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                if file_path.suffix.lower() in ['.yaml', '.yml']:
                    yaml.dump(self.config, f, default_flow_style=False, indent=2)
                elif file_path.suffix.lower() == '.json':
                    json.dump(self.config, f, indent=2)
                else:
                    raise ValueError(f"Unsupported config file format: {file_path.suffix}")
            
            logger.info(f"Configuration saved to {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise
    
    def reload_config(self):
        """Reload configuration from file."""
        logger.info("Reloading configuration...")
        self._load_config()
        self._validate_config()
        logger.info("Configuration reloaded successfully")
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get complete configuration dictionary."""
        return self.config.copy()
    
    def update_config(self, updates: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates
        """
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if isinstance(value, dict) and key in base_dict and isinstance(base_dict[key], dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(self.config, updates)
        self._validate_config()
        logger.info("Configuration updated successfully")
