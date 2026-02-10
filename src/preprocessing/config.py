"""
Configuration Management Module for Text Preprocessing

Handles loading, validation, and management of configuration settings
for the text preprocessing system.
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
class CleaningConfig:
    """Configuration for text cleaning"""
    preserve_case: bool = False
    remove_boilerplate: bool = True
    preserve_structure: bool = True
    normalize_encoding: bool = True
    min_text_length: int = 10

@dataclass
class StopwordConfig:
    """Configuration for stopword handling"""
    preserve_case: bool = False
    use_domain_terms: bool = True
    custom_stopwords: list = None
    custom_domain_terms: list = None
    
    def __post_init__(self):
        if self.custom_stopwords is None:
            self.custom_stopwords = []
        if self.custom_domain_terms is None:
            self.custom_domain_terms = []

@dataclass
class LemmatizerConfig:
    """Configuration for text lemmatization"""
    use_spacy: bool = True
    spacy_model: str = 'en_core_web_sm'
    preserve_technical_terms: bool = True
    custom_rules: dict = None
    batch_size: int = 1000
    
    def __post_init__(self):
        if self.custom_rules is None:
            self.custom_rules = {}

@dataclass
class SegmentationConfig:
    """Configuration for text segmentation"""
    use_spacy: bool = True
    spacy_model: str = 'en_core_web_sm'
    preserve_structure: bool = True
    min_sentence_length: int = 5
    max_sentence_length: int = 500

@dataclass
class NormalizerConfig:
    """Configuration for text normalization"""
    normalize_numbers: bool = True
    normalize_dates: bool = True
    expand_abbreviations: bool = True
    normalize_experience: bool = True
    preserve_technical_acronyms: bool = False
    custom_rules: dict = None
    
    def __post_init__(self):
        if self.custom_rules is None:
            self.custom_rules = {}

@dataclass
class PIIConfig:
    """Configuration for PII detection"""
    detect_emails: bool = True
    detect_phones: bool = True
    detect_ssn: bool = True
    detect_credit_cards: bool = True
    detect_addresses: bool = True
    detect_urls: bool = True
    detect_names: bool = False
    detect_social_media: bool = True
    masking_strategy: str = 'partial'  # 'partial', 'full', 'hash'
    preserve_professional: bool = True
    custom_patterns: dict = None
    
    def __post_init__(self):
        if self.custom_patterns is None:
            self.custom_patterns = {}

@dataclass
class PreprocessingConfig:
    """Complete configuration for text preprocessing"""
    # Component configurations
    cleaning: CleaningConfig = None
    stopwords: StopwordConfig = None
    lemmatizer: LemmatizerConfig = None
    segmentation: SegmentationConfig = None
    normalizer: NormalizerConfig = None
    pii: PIIConfig = None
    
    # Pipeline settings
    enable_cleaning: bool = True
    enable_stopword_removal: bool = True
    enable_lemmatization: bool = True
    enable_segmentation: bool = True
    enable_normalization: bool = True
    enable_pii_detection: bool = True
    
    # Pipeline options
    preserve_intermediate_results: bool = True
    enable_traceability: bool = True
    batch_size: int = 100
    max_workers: int = 4
    
    def __post_init__(self):
        if self.cleaning is None:
            self.cleaning = CleaningConfig()
        if self.stopwords is None:
            self.stopwords = StopwordConfig()
        if self.lemmatizer is None:
            self.lemmatizer = LemmatizerConfig()
        if self.segmentation is None:
            self.segmentation = SegmentationConfig()
        if self.normalizer is None:
            self.normalizer = NormalizerConfig()
        if self.pii is None:
            self.pii = PIIConfig()

class PreprocessingConfigManager:
    """
    Configuration manager for text preprocessing system.
    
    Features:
    - YAML/JSON configuration loading
    - Environment variable override
    - Configuration validation
    - Default value management
    - Runtime configuration updates
    - Component-specific configurations
    """
    
    DEFAULT_CONFIG_PATHS = [
        'config/preprocessing_config.yaml',
        'config/preprocessing_config.json',
        '../config/preprocessing_config.yaml',
        '../../config/preprocessing_config.yaml'
    ]
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = PreprocessingConfig()
        self._load_config()
        self._validate_config()
    
    def _load_config(self):
        """Load configuration from file and environment variables."""
        # Find configuration file
        config_file = self._find_config_file()
        
        if config_file and config_file.exists():
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    if config_file.suffix.lower() in ['.yaml', '.yml']:
                        config_data = yaml.safe_load(f)
                    elif config_file.suffix.lower() == '.json':
                        config_data = json.load(f)
                    else:
                        raise ValueError(f"Unsupported config file format: {config_file.suffix}")
                
                # Update configuration with loaded data
                self._update_config_from_dict(config_data)
                
                logger.info(f"Loaded configuration from {config_file}")
            except Exception as e:
                logger.error(f"Failed to load configuration from {config_file}: {e}")
                self.config = PreprocessingConfig()  # Use defaults
        else:
            logger.warning("Configuration file not found, using defaults")
            self.config = PreprocessingConfig()
        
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
    
    def _update_config_from_dict(self, config_data: Dict[str, Any]):
        """Update configuration from dictionary."""
        # Update pipeline settings
        for key in ['enable_cleaning', 'enable_stopword_removal', 'enable_lemmatization',
                   'enable_segmentation', 'enable_normalization', 'enable_pii_detection',
                   'preserve_intermediate_results', 'enable_traceability', 'batch_size', 'max_workers']:
            if key in config_data:
                setattr(self.config, key, config_data[key])
        
        # Update component configurations
        if 'cleaning' in config_data:
            self._update_dataclass(self.config.cleaning, config_data['cleaning'])
        
        if 'stopwords' in config_data:
            self._update_dataclass(self.config.stopwords, config_data['stopwords'])
        
        if 'lemmatizer' in config_data:
            self._update_dataclass(self.config.lemmatizer, config_data['lemmatizer'])
        
        if 'segmentation' in config_data:
            self._update_dataclass(self.config.segmentation, config_data['segmentation'])
        
        if 'normalizer' in config_data:
            self._update_dataclass(self.config.normalizer, config_data['normalizer'])
        
        if 'pii' in config_data:
            self._update_dataclass(self.config.pii, config_data['pii'])
    
    def _update_dataclass(self, dataclass_instance, update_dict):
        """Update dataclass instance with dictionary values."""
        for key, value in update_dict.items():
            if hasattr(dataclass_instance, key):
                setattr(dataclass_instance, key, value)
    
    def _apply_environment_overrides(self):
        """Apply environment variable overrides to configuration."""
        env_mappings = {
            # Pipeline settings
            'PREPROCESSING_ENABLE_CLEANING': ('enable_cleaning', bool),
            'PREPROCESSING_ENABLE_STOPWORDS': ('enable_stopword_removal', bool),
            'PREPROCESSING_ENABLE_LEMMATIZATION': ('enable_lemmatization', bool),
            'PREPROCESSING_ENABLE_SEGMENTATION': ('enable_segmentation', bool),
            'PREPROCESSING_ENABLE_NORMALIZATION': ('enable_normalization', bool),
            'PREPROCESSING_ENABLE_PII': ('enable_pii_detection', bool),
            'PREPROCESSING_BATCH_SIZE': ('batch_size', int),
            'PREPROCESSING_MAX_WORKERS': ('max_workers', int),
            
            # Cleaning settings
            'PREPROCESSING_CLEANING_PRESERVE_CASE': ('cleaning', 'preserve_case', bool),
            'PREPROCESSING_CLEANING_REMOVE_BOILERPLATE': ('cleaning', 'remove_boilerplate', bool),
            'PREPROCESSING_CLEANING_PRESERVE_STRUCTURE': ('cleaning', 'preserve_structure', bool),
            
            # Lemmatizer settings
            'PREPROCESSING_LEMMATIZER_USE_SPACY': ('lemmatizer', 'use_spacy', bool),
            'PREPROCESSING_LEMMATIZER_SPACY_MODEL': ('lemmatizer', 'spacy_model', str),
            'PREPROCESSING_LEMMATIZER_PRESERVE_TECHNICAL': ('lemmatizer', 'preserve_technical_terms', bool),
            
            # Segmentation settings
            'PREPROCESSING_SEGMENTATION_USE_SPACY': ('segmentation', 'use_spacy', bool),
            'PREPROCESSING_SEGMENTATION_MIN_SENTENCE': ('segmentation', 'min_sentence_length', int),
            'PREPROCESSING_SEGMENTATION_MAX_SENTENCE': ('segmentation', 'max_sentence_length', int),
            
            # Normalization settings
            'PREPROCESSING_NORMALIZER_NUMBERS': ('normalizer', 'normalize_numbers', bool),
            'PREPROCESSING_NORMALIZER_DATES': ('normalizer', 'normalize_dates', bool),
            'PREPROCESSING_NORMALIZER_ABBREVIATIONS': ('normalizer', 'expand_abbreviations', bool),
            'PREPROCESSING_NORMALIZER_EXPERIENCE': ('normalizer', 'normalize_experience', bool),
            
            # PII settings
            'PREPROCESSING_PII_EMAILS': ('pii', 'detect_emails', bool),
            'PREPROCESSING_PII_PHONES': ('pii', 'detect_phones', bool),
            'PREPROCESSING_PII_SSN': ('pii', 'detect_ssn', bool),
            'PREPROCESSING_PII_MASKING_STRATEGY': ('pii', 'masking_strategy', str),
            'PREPROCESSING_PII_PRESERVE_PROFESSIONAL': ('pii', 'preserve_professional', bool),
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value is not None:
                try:
                    if len(config_path) == 2:
                        # Simple setting
                        key, value_type = config_path
                        if value_type == bool:
                            setattr(self.config, key, env_value.lower() in ('true', '1', 'yes', 'on'))
                        elif value_type == int:
                            setattr(self.config, key, int(env_value))
                        else:
                            setattr(self.config, key, env_value)
                    elif len(config_path) == 3:
                        # Nested setting
                        component, key, value_type = config_path
                        component_instance = getattr(self.config, component)
                        if value_type == bool:
                            setattr(component_instance, key, env_value.lower() in ('true', '1', 'yes', 'on'))
                        elif value_type == int:
                            setattr(component_instance, key, int(env_value))
                        else:
                            setattr(component_instance, key, env_value)
                    
                    logger.info(f"Applied environment override: {env_var}")
                
                except (ValueError, AttributeError) as e:
                    logger.warning(f"Failed to apply environment override {env_var}: {e}")
    
    def _validate_config(self):
        """Validate configuration values."""
        try:
            # Validate pipeline settings
            if self.config.batch_size <= 0:
                raise ValueError("batch_size must be positive")
            if self.config.max_workers <= 0:
                raise ValueError("max_workers must be positive")
            
            # Validate cleaning config
            if self.config.cleaning.min_text_length < 0:
                raise ValueError("cleaning.min_text_length must be non-negative")
            
            # Validate lemmatizer config
            if self.config.lemmatizer.batch_size <= 0:
                raise ValueError("lemmatizer.batch_size must be positive")
            
            # Validate segmentation config
            if self.config.segmentation.min_sentence_length < 0:
                raise ValueError("segmentation.min_sentence_length must be non-negative")
            if self.config.segmentation.max_sentence_length <= self.config.segmentation.min_sentence_length:
                raise ValueError("segmentation.max_sentence_length must be greater than min_sentence_length")
            
            # Validate PII config
            valid_masking_strategies = ['partial', 'full', 'hash']
            if self.config.pii.masking_strategy not in valid_masking_strategies:
                raise ValueError(f"pii.masking_strategy must be one of {valid_masking_strategies}")
            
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
                current = getattr(current, k)
            return current
        except (AttributeError, TypeError):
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
            current = getattr(current, k)
        
        # Set the value
        setattr(current, keys[-1], value)
        logger.info(f"Configuration updated: {key} = {value}")
    
    def get_cleaning_config(self) -> CleaningConfig:
        """Get cleaning configuration."""
        return self.config.cleaning
    
    def get_stopword_config(self) -> StopwordConfig:
        """Get stopword configuration."""
        return self.config.stopwords
    
    def get_lemmatizer_config(self) -> LemmatizerConfig:
        """Get lemmatizer configuration."""
        return self.config.lemmatizer
    
    def get_segmentation_config(self) -> SegmentationConfig:
        """Get segmentation configuration."""
        return self.config.segmentation
    
    def get_normalizer_config(self) -> NormalizerConfig:
        """Get normalizer configuration."""
        return self.config.normalizer
    
    def get_pii_config(self) -> PIIConfig:
        """Get PII configuration."""
        return self.config.pii
    
    def get_pipeline_config(self) -> Dict[str, Any]:
        """Get pipeline configuration."""
        return {
            'enable_cleaning': self.config.enable_cleaning,
            'enable_stopword_removal': self.config.enable_stopword_removal,
            'enable_lemmatization': self.config.enable_lemmatization,
            'enable_segmentation': self.config.enable_segmentation,
            'enable_normalization': self.config.enable_normalization,
            'enable_pii_detection': self.config.enable_pii_detection,
            'preserve_intermediate_results': self.config.preserve_intermediate_results,
            'enable_traceability': self.config.enable_traceability,
            'batch_size': self.config.batch_size,
            'max_workers': self.config.max_workers
        }
    
    def save_config(self, file_path: Optional[str] = None):
        """
        Save current configuration to file.
        
        Args:
            file_path: Path to save configuration (optional)
        """
        if file_path is None:
            file_path = self.config_path or 'config/preprocessing_config.yaml'
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Convert to dictionary
            config_dict = {
                'enable_cleaning': self.config.enable_cleaning,
                'enable_stopword_removal': self.config.enable_stopword_removal,
                'enable_lemmatization': self.config.enable_lemmatization,
                'enable_segmentation': self.config.enable_segmentation,
                'enable_normalization': self.config.enable_normalization,
                'enable_pii_detection': self.config.enable_pii_detection,
                'preserve_intermediate_results': self.config.preserve_intermediate_results,
                'enable_traceability': self.config.enable_traceability,
                'batch_size': self.config.batch_size,
                'max_workers': self.config.max_workers,
                'cleaning': asdict(self.config.cleaning),
                'stopwords': asdict(self.config.stopwords),
                'lemmatizer': asdict(self.config.lemmatizer),
                'segmentation': asdict(self.config.segmentation),
                'normalizer': asdict(self.config.normalizer),
                'pii': asdict(self.config.pii)
            }
            
            with open(file_path, 'w', encoding='utf-8') as f:
                if file_path.suffix.lower() in ['.yaml', '.yml']:
                    yaml.dump(config_dict, f, default_flow_style=False, indent=2)
                elif file_path.suffix.lower() == '.json':
                    json.dump(config_dict, f, indent=2)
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
    
    def get_all_config(self) -> PreprocessingConfig:
        """Get complete configuration object."""
        return self.config
    
    def update_config(self, updates: Dict[str, Any]):
        """
        Update configuration with new values.
        
        Args:
            updates: Dictionary of configuration updates
        """
        def deep_update(base_dict, update_dict):
            for key, value in update_dict.items():
                if isinstance(value, dict) and hasattr(base_dict, key):
                    nested = getattr(base_dict, key)
                    if hasattr(nested, '__dict__'):
                        deep_update(nested, value)
                    else:
                        setattr(base_dict, key, value)
                else:
                    setattr(base_dict, key, value)
        
        deep_update(self.config, updates)
        self._validate_config()
        logger.info("Configuration updated successfully")
    
    def create_default_config_file(self, file_path: str):
        """
        Create a default configuration file.
        
        Args:
            file_path: Path to create the configuration file
        """
        default_config = PreprocessingConfig()
        
        # Temporarily set this config as current
        original_config = self.config
        self.config = default_config
        
        try:
            self.save_config(file_path)
            logger.info(f"Default configuration file created at {file_path}")
        finally:
            self.config = original_config
