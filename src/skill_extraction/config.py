"""
Configuration Management Module for Skill Extraction

Handles loading, validation, and management of configuration settings
for the skill extraction system.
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
class ExtractionConfig:
    """Configuration for skill extraction"""
    use_rule_based: bool = True
    use_ml_approach: bool = True
    min_confidence_threshold: float = 0.5
    max_skills_per_document: int = 100
    enable_context_analysis: bool = True
    spacy_model: str = 'en_core_web_sm'

@dataclass
class NormalizationConfig:
    """Configuration for skill normalization"""
    enable_case_normalization: bool = True
    enable_whitespace_normalization: bool = True
    enable_abbreviation_expansion: bool = True
    enable_variation_normalization: bool = True
    enable_pattern_normalization: bool = True
    preserve_multi_word_skills: bool = True

@dataclass
class ContextConfig:
    """Configuration for context analysis"""
    enable_section_analysis: bool = True
    enable_context_classification: bool = True
    enable_importance_detection: bool = True
    enable_surrounding_analysis: bool = True
    context_window_size: int = 100
    min_relevance_threshold: float = 0.3

@dataclass
class CoOccurrenceConfig:
    """Configuration for co-occurrence analysis"""
    enable_sentence_analysis: bool = True
    enable_section_analysis: bool = True
    enable_network_analysis: bool = True
    enable_clustering: bool = True
    context_window_sizes: list = None
    min_co_occurrence_threshold: int = 2
    relationship_strength_threshold: float = 0.1
    max_co_occurrences_per_skill: int = 50
    
    def __post_init__(self):
        if self.context_window_sizes is None:
            self.context_window_sizes = [50, 100, 200]

@dataclass
class ConfidenceConfig:
    """Configuration for confidence scoring"""
    enable_context_scoring: bool = True
    enable_taxonomy_validation: bool = True
    enable_linguistic_analysis: bool = True
    enable_position_scoring: bool = True
    enable_frequency_scoring: bool = True
    enable_custom_validation: bool = True
    custom_validation_rules: dict = None
    
    def __post_init__(self):
        if self.custom_validation_rules is None:
            self.custom_validation_rules = {}

@dataclass
class PipelineConfig:
    """Configuration for skill extraction pipeline"""
    # Component enablement
    enable_normalization: bool = True
    enable_context_analysis: bool = True
    enable_co_occurrence_analysis: bool = True
    enable_confidence_scoring: bool = True
    
    # Extraction settings
    extraction: ExtractionConfig = None
    normalization: NormalizationConfig = None
    context: ContextConfig = None
    co_occurrence: CoOccurrenceConfig = None
    confidence: ConfidenceConfig = None
    
    # Output settings
    include_intermediate_results: bool = True
    include_statistics: bool = True
    include_traceability: bool = True
    
    # Performance settings
    enable_caching: bool = True
    batch_size: int = 50
    max_workers: int = 4
    
    # Validation settings
    validate_taxonomy: bool = True
    validate_skills: bool = True
    
    def __post_init__(self):
        if self.extraction is None:
            self.extraction = ExtractionConfig()
        if self.normalization is None:
            self.normalization = NormalizationConfig()
        if self.context is None:
            self.context = ContextConfig()
        if self.co_occurrence is None:
            self.co_occurrence = CoOccurrenceConfig()
        if self.confidence is None:
            self.confidence = ConfidenceConfig()

class SkillExtractionConfigManager:
    """
    Configuration manager for skill extraction system.
    
    Features:
    - YAML/JSON configuration loading
    - Environment variable override
    - Configuration validation
    - Default value management
    - Runtime configuration updates
    - Component-specific configurations
    - Taxonomy configuration
    """
    
    DEFAULT_CONFIG_PATHS = [
        'config/skill_extraction_config.yaml',
        'config/skill_extraction_config.json',
        '../config/skill_extraction_config.yaml',
        '../../config/skill_extraction_config.yaml'
    ]
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = PipelineConfig()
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
                self.config = PipelineConfig()  # Use defaults
        else:
            logger.warning("Configuration file not found, using defaults")
            self.config = PipelineConfig()
        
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
        for key in ['enable_normalization', 'enable_context_analysis', 
                   'enable_co_occurrence_analysis', 'enable_confidence_scoring',
                   'include_intermediate_results', 'include_statistics', 'include_traceability',
                   'enable_caching', 'batch_size', 'max_workers', 'validate_taxonomy', 'validate_skills']:
            if key in config_data:
                setattr(self.config, key, config_data[key])
        
        # Update component configurations
        if 'extraction' in config_data:
            self._update_dataclass(self.config.extraction, config_data['extraction'])
        
        if 'normalization' in config_data:
            self._update_dataclass(self.config.normalization, config_data['normalization'])
        
        if 'context' in config_data:
            self._update_dataclass(self.config.context, config_data['context'])
        
        if 'co_occurrence' in config_data:
            self._update_dataclass(self.config.co_occurrence, config_data['co_occurrence'])
        
        if 'confidence' in config_data:
            self._update_dataclass(self.config.confidence, config_data['confidence'])
    
    def _update_dataclass(self, dataclass_instance, update_dict):
        """Update dataclass instance with dictionary values."""
        for key, value in update_dict.items():
            if hasattr(dataclass_instance, key):
                setattr(dataclass_instance, key, value)
    
    def _apply_environment_overrides(self):
        """Apply environment variable overrides to configuration."""
        env_mappings = {
            # Pipeline settings
            'SKILL_EXTRACTION_ENABLE_NORMALIZATION': ('enable_normalization', bool),
            'SKILL_EXTRACTION_ENABLE_CONTEXT': ('enable_context_analysis', bool),
            'SKILL_EXTRACTION_ENABLE_COOCCURRENCE': ('enable_co_occurrence_analysis', bool),
            'SKILL_EXTRACTION_ENABLE_CONFIDENCE': ('enable_confidence_scoring', bool),
            'SKILL_EXTRACTION_BATCH_SIZE': ('batch_size', int),
            'SKILL_EXTRACTION_MAX_WORKERS': ('max_workers', int),
            
            # Extraction settings
            'SKILL_EXTRACTION_USE_RULE_BASED': ('extraction', 'use_rule_based', bool),
            'SKILL_EXTRACTION_USE_ML': ('extraction', 'use_ml_approach', bool),
            'SKILL_EXTRACTION_MIN_CONFIDENCE': ('extraction', 'min_confidence_threshold', float),
            'SKILL_EXTRACTION_MAX_SKILLS': ('extraction', 'max_skills_per_document', int),
            'SKILL_EXTRACTION_SPACY_MODEL': ('extraction', 'spacy_model', str),
            
            # Normalization settings
            'SKILL_EXTRACTION_NORMALIZE_CASE': ('normalization', 'enable_case_normalization', bool),
            'SKILL_EXTRACTION_NORMALIZE_WHITESPACE': ('normalization', 'enable_whitespace_normalization', bool),
            'SKILL_EXTRACTION_EXPAND_ABBREVIATIONS': ('normalization', 'enable_abbreviation_expansion', bool),
            
            # Context settings
            'SKILL_EXTRACTION_ENABLE_SECTIONS': ('context', 'enable_section_analysis', bool),
            'SKILL_EXTRACTION_CONTEXT_WINDOW': ('context', 'context_window_size', int),
            'SKILL_EXTRACTION_MIN_RELEVANCE': ('context', 'min_relevance_threshold', float),
            
            # Co-occurrence settings
            'SKILL_EXTRACTION_ENABLE_SENTENCE_ANALYSIS': ('co_occurrence', 'enable_sentence_analysis', bool),
            'SKILL_EXTRACTION_ENABLE_NETWORK': ('co_occurrence', 'enable_network_analysis', bool),
            'SKILL_EXTRACTION_ENABLE_CLUSTERING': ('co_occurrence', 'enable_clustering', bool),
            'SKILL_EXTRACTION_MIN_COOCCURRENCE': ('co_occurrence', 'min_co_occurrence_threshold', int),
            
            # Confidence settings
            'SKILL_EXTRACTION_ENABLE_CONTEXT_SCORING': ('confidence', 'enable_context_scoring', bool),
            'SKILL_EXTRACTION_ENABLE_TAXONOMY_VALIDATION': ('confidence', 'enable_taxonomy_validation', bool),
            'SKILL_EXTRACTION_ENABLE_LINGUISTIC': ('confidence', 'enable_linguistic_analysis', bool),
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
                        elif value_type == float:
                            setattr(self.config, key, float(env_value))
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
                        elif value_type == float:
                            setattr(component_instance, key, float(env_value))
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
            
            # Validate extraction config
            if not (0.0 <= self.config.extraction.min_confidence_threshold <= 1.0):
                raise ValueError("extraction.min_confidence_threshold must be between 0.0 and 1.0")
            if self.config.extraction.max_skills_per_document <= 0:
                raise ValueError("extraction.max_skills_per_document must be positive")
            
            # Validate context config
            if not (0.0 <= self.config.context.min_relevance_threshold <= 1.0):
                raise ValueError("context.min_relevance_threshold must be between 0.0 and 1.0")
            if self.config.context.context_window_size <= 0:
                raise ValueError("context.context_window_size must be positive")
            
            # Validate co-occurrence config
            if self.config.co_occurrence.min_co_occurrence_threshold < 1:
                raise ValueError("co_occurrence.min_co_occurrence_threshold must be at least 1")
            if not (0.0 <= self.config.co_occurrence.relationship_strength_threshold <= 1.0):
                raise ValueError("co_occurrence.relationship_strength_threshold must be between 0.0 and 1.0")
            if self.config.co_occurrence.max_co_occurrences_per_skill <= 0:
                raise ValueError("co_occurrence.max_co_occurrences_per_skill must be positive")
            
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
    
    def get_extraction_config(self) -> ExtractionConfig:
        """Get extraction configuration."""
        return self.config.extraction
    
    def get_normalization_config(self) -> NormalizationConfig:
        """Get normalization configuration."""
        return self.config.normalization
    
    def get_context_config(self) -> ContextConfig:
        """Get context analysis configuration."""
        return self.config.context
    
    def get_co_occurrence_config(self) -> CoOccurrenceConfig:
        """Get co-occurrence analysis configuration."""
        return self.config.co_occurrence
    
    def get_confidence_config(self) -> ConfidenceConfig:
        """Get confidence scoring configuration."""
        return self.config.confidence
    
    def get_pipeline_config(self) -> PipelineConfig:
        """Get complete pipeline configuration."""
        return self.config
    
    def save_config(self, file_path: Optional[str] = None):
        """
        Save current configuration to file.
        
        Args:
            file_path: Path to save configuration (optional)
        """
        if file_path is None:
            file_path = self.config_path or 'config/skill_extraction_config.yaml'
        
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Convert to dictionary
            config_dict = {
                'enable_normalization': self.config.enable_normalization,
                'enable_context_analysis': self.config.enable_context_analysis,
                'enable_co_occurrence_analysis': self.config.enable_co_occurrence_analysis,
                'enable_confidence_scoring': self.config.enable_confidence_scoring,
                'include_intermediate_results': self.config.include_intermediate_results,
                'include_statistics': self.config.include_statistics,
                'include_traceability': self.config.include_traceability,
                'enable_caching': self.config.enable_caching,
                'batch_size': self.config.batch_size,
                'max_workers': self.config.max_workers,
                'validate_taxonomy': self.config.validate_taxonomy,
                'validate_skills': self.config.validate_skills,
                'extraction': asdict(self.config.extraction),
                'normalization': asdict(self.config.normalization),
                'context': asdict(self.config.context),
                'co_occurrence': asdict(self.config.co_occurrence),
                'confidence': asdict(self.config.confidence)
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
    
    def get_all_config(self) -> PipelineConfig:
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
        default_config = PipelineConfig()
        
        # Temporarily set this config as current
        original_config = self.config
        self.config = default_config
        
        try:
            self.save_config(file_path)
            logger.info(f"Default configuration file created at {file_path}")
        finally:
            self.config = original_config
    
    def validate_taxonomy_config(self, taxonomy_path: str) -> bool:
        """
        Validate taxonomy configuration.
        
        Args:
            taxonomy_path: Path to taxonomy file
            
        Returns:
            True if valid, False otherwise
        """
        try:
            if not Path(taxonomy_path).exists():
                logger.error(f"Taxonomy file not found: {taxonomy_path}")
                return False
            
            # Try to load taxonomy
            from .taxonomy import SkillTaxonomy
            taxonomy = SkillTaxonomy(taxonomy_path)
            
            # Basic validation
            stats = taxonomy.get_statistics()
            if stats['total_skills'] == 0:
                logger.error("Taxonomy contains no skills")
                return False
            
            logger.info(f"Taxonomy validation passed: {stats['total_skills']} skills")
            return True
        
        except Exception as e:
            logger.error(f"Taxonomy validation failed: {e}")
            return False
    
    def get_performance_config(self) -> Dict[str, Any]:
        """
        Get performance-related configuration.
        
        Returns:
            Dictionary with performance settings
        """
        return {
            'batch_size': self.config.batch_size,
            'max_workers': self.config.max_workers,
            'enable_caching': self.config.enable_caching,
            'max_skills_per_document': self.config.extraction.max_skills_per_document,
            'context_window_sizes': self.config.co_occurrence.context_window_sizes,
            'max_co_occurrences_per_skill': self.config.co_occurrence.max_co_occurrences_per_skill
        }
    
    def optimize_for_performance(self):
        """
        Optimize configuration for performance.
        """
        # Increase batch size for better throughput
        self.config.batch_size = min(self.config.batch_size * 2, 200)
        
        # Increase max workers for parallel processing
        self.config.max_workers = min(self.config.max_workers * 2, 8)
        
        # Disable expensive features for speed
        self.config.enable_co_occurrence_analysis = False
        self.config.co_occurrence.enable_network_analysis = False
        self.config.co_occurrence.enable_clustering = False
        
        # Reduce context window sizes
        self.config.co_occurrence.context_window_sizes = [50, 100]
        
        logger.info("Configuration optimized for performance")
    
    def optimize_for_accuracy(self):
        """
        Optimize configuration for accuracy.
        """
        # Enable all features for maximum accuracy
        self.config.enable_normalization = True
        self.config.enable_context_analysis = True
        self.config.enable_co_occurrence_analysis = True
        self.config.enable_confidence_scoring = True
        
        # Enable expensive analysis features
        self.config.co_occurrence.enable_network_analysis = True
        self.config.co_occurrence.enable_clustering = True
        
        # Increase context window sizes
        self.config.co_occurrence.context_window_sizes = [100, 200, 300]
        
        # Lower confidence threshold for more skills
        self.config.extraction.min_confidence_threshold = 0.3
        
        logger.info("Configuration optimized for accuracy")
