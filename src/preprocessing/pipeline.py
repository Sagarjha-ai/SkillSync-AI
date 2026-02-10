"""
Preprocessing Pipeline Module for Text Preprocessing

Orchestrates the complete text preprocessing pipeline for resumes and job descriptions.
Coordinates all preprocessing components and provides a unified interface.
"""

import time
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, asdict
import logging
from datetime import datetime

from .text_cleaner import TextCleaner, CleaningResult
from .stopwords import StopwordHandler, StopwordResult
from .lemmatizer import TextLemmatizer, LemmatizationResult
from .segmentation import TextSegmenter, SegmentationResult
from .normalizer import TextNormalizer, NormalizationResult
from .pii_detector import PIIDetector, PIIResult

logger = logging.getLogger(__name__)

@dataclass
class PipelineResult:
    """Data class for complete preprocessing pipeline results"""
    original_text: str
    final_text: str
    document_type: str
    processing_steps: List[str]
    intermediate_results: Dict[str, Any]
    pipeline_stats: Dict[str, Any]
    processing_time: float
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

@dataclass
class PipelineConfig:
    """Configuration for preprocessing pipeline"""
    # Text cleaning
    enable_cleaning: bool = True
    cleaning_config: Dict = None
    
    # Stopword removal
    enable_stopword_removal: bool = True
    stopword_config: Dict = None
    
    # Lemmatization
    enable_lemmatization: bool = True
    lemmatizer_config: Dict = None
    
    # Segmentation
    enable_segmentation: bool = True
    segmentation_config: Dict = None
    
    # Normalization
    enable_normalization: bool = True
    normalizer_config: Dict = None
    
    # PII detection
    enable_pii_detection: bool = True
    pii_config: Dict = None
    
    # Pipeline settings
    preserve_intermediate_results: bool = True
    enable_traceability: bool = True
    progress_callback: Optional[Callable] = None

class PreprocessingPipeline:
    """
    Complete preprocessing pipeline for resumes and job descriptions.
    
    Features:
    - Orchestrates all preprocessing components
    - Configurable pipeline steps
    - Progress tracking and callbacks
    - Intermediate result preservation
    - Performance monitoring
    - Error handling and recovery
    - Batch processing support
    - Comprehensive logging
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize preprocessing pipeline with configuration.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        
        # Initialize components
        self._initialize_components()
        
        # Define processing steps
        self.processing_steps = []
        self._setup_processing_steps()
        
        logger.info("PreprocessingPipeline initialized")
    
    def _initialize_components(self):
        """Initialize all preprocessing components."""
        # Text cleaner
        if self.config.enable_cleaning:
            self.text_cleaner = TextCleaner(
                self.config.cleaning_config or {}
            )
        
        # Stopword handler
        if self.config.enable_stopword_removal:
            self.stopword_handler = StopwordHandler(
                self.config.stopword_config or {}
            )
        
        # Lemmatizer
        if self.config.enable_lemmatization:
            self.lemmatizer = TextLemmatizer(
                self.config.lemmatizer_config or {}
            )
        
        # Text segmenter
        if self.config.enable_segmentation:
            self.text_segmenter = TextSegmenter(
                self.config.segmentation_config or {}
            )
        
        # Text normalizer
        if self.config.enable_normalization:
            self.text_normalizer = TextNormalizer(
                self.config.normalizer_config or {}
            )
        
        # PII detector
        if self.config.enable_pii_detection:
            self.pii_detector = PIIDetector(
                self.config.pii_config or {}
            )
    
    def _setup_processing_steps(self):
        """Setup the processing steps order."""
        self.processing_steps = []
        
        if self.config.enable_cleaning:
            self.processing_steps.append('cleaning')
        
        if self.config.enable_pii_detection:
            self.processing_steps.append('pii_detection')
        
        if self.config.enable_normalization:
            self.processing_steps.append('normalization')
        
        if self.config.enable_segmentation:
            self.processing_steps.append('segmentation')
        
        if self.config.enable_stopword_removal:
            self.processing_steps.append('stopword_removal')
        
        if self.config.enable_lemmatization:
            self.processing_steps.append('lemmatization')
    
    def process_text(self, text: str, document_type: str = 'resume') -> PipelineResult:
        """
        Process text through the complete preprocessing pipeline.
        
        Args:
            text: Text to process
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            PipelineResult with final text and all intermediate results
        """
        start_time = time.time()
        
        if not text:
            return PipelineResult(
                original_text=text,
                final_text='',
                document_type=document_type,
                processing_steps=[],
                intermediate_results={},
                pipeline_stats={'error': 'Empty text provided'},
                processing_time=0.0
            )
        
        try:
            current_text = text
            intermediate_results = {}
            processing_stats = {
                'original_length': len(text),
                'original_words': len(text.split()),
                'steps_completed': [],
                'step_times': {},
                'errors': []
            }
            
            # Process each step
            for step in self.processing_steps:
                step_start_time = time.time()
                
                try:
                    if step == 'cleaning':
                        result = self.text_cleaner.clean_text(current_text, document_type)
                        current_text = result.cleaned_text
                        if self.config.preserve_intermediate_results:
                            intermediate_results['cleaning'] = asdict(result)
                        processing_stats['steps_completed'].append(step)
                        
                    elif step == 'pii_detection':
                        result = self.pii_detector.detect_and_clean_pii(current_text, document_type)
                        current_text = result.cleaned_text
                        if self.config.preserve_intermediate_results:
                            intermediate_results['pii_detection'] = asdict(result)
                        processing_stats['steps_completed'].append(step)
                        
                    elif step == 'normalization':
                        result = self.text_normalizer.normalize_text(current_text, document_type)
                        current_text = result.normalized_text
                        if self.config.preserve_intermediate_results:
                            intermediate_results['normalization'] = asdict(result)
                        processing_stats['steps_completed'].append(step)
                        
                    elif step == 'segmentation':
                        result = self.text_segmenter.segment_text(current_text, document_type)
                        # Segmentation doesn't modify the text, but we store the result
                        if self.config.preserve_intermediate_results:
                            intermediate_results['segmentation'] = asdict(result)
                        processing_stats['steps_completed'].append(step)
                        
                    elif step == 'stopword_removal':
                        result = self.stopword_handler.remove_stopwords(current_text, document_type)
                        current_text = result.processed_text
                        if self.config.preserve_intermediate_results:
                            intermediate_results['stopword_removal'] = asdict(result)
                        processing_stats['steps_completed'].append(step)
                        
                    elif step == 'lemmatization':
                        result = self.lemmatizer.lemmatize_text(current_text, document_type)
                        current_text = result.lemmatized_text
                        if self.config.preserve_intermediate_results:
                            intermediate_results['lemmatization'] = asdict(result)
                        processing_stats['steps_completed'].append(step)
                    
                    # Record step time
                    step_time = time.time() - step_start_time
                    processing_stats['step_times'][step] = step_time
                    
                    # Call progress callback if provided
                    if self.config.progress_callback:
                        progress = {
                            'step': step,
                            'completed_steps': len(processing_stats['steps_completed']),
                            'total_steps': len(self.processing_steps),
                            'progress_percentage': (len(processing_stats['steps_completed']) / len(self.processing_steps)) * 100,
                            'current_text_length': len(current_text)
                        }
                        self.config.progress_callback(progress)
                
                except Exception as e:
                    error_msg = f"Step '{step}' failed: {str(e)}"
                    processing_stats['errors'].append(error_msg)
                    logger.error(error_msg)
                    # Continue with next step
                    continue
            
            # Calculate final statistics
            processing_time = time.time() - start_time
            processing_stats.update({
                'final_length': len(current_text),
                'final_words': len(current_text.split()),
                'length_reduction': len(text) - len(current_text),
                'length_reduction_percentage': ((len(text) - len(current_text)) / len(text) * 100) if text else 0,
                'total_processing_time': processing_time,
                'steps_failed': len(self.processing_steps) - len(processing_stats['steps_completed'])
            })
            
            logger.info(f"Pipeline completed: {len(processing_stats['steps_completed'])}/{len(self.processing_steps)} steps successful")
            
            return PipelineResult(
                original_text=text,
                final_text=current_text,
                document_type=document_type,
                processing_steps=processing_stats['steps_completed'],
                intermediate_results=intermediate_results,
                pipeline_stats=processing_stats,
                processing_time=processing_time
            )
        
        except Exception as e:
            error_msg = f"Pipeline processing failed: {str(e)}"
            logger.error(error_msg)
            
            return PipelineResult(
                original_text=text,
                final_text=text,  # Return original on error
                document_type=document_type,
                processing_steps=[],
                intermediate_results={},
                pipeline_stats={'error': error_msg},
                processing_time=time.time() - start_time
            )
    
    def process_batch(self, texts: List[str], 
                     document_types: List[str] = None) -> List[PipelineResult]:
        """
        Process multiple texts through the pipeline.
        
        Args:
            texts: List of texts to process
            document_types: List of document types (optional)
            
        Returns:
            List of PipelineResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.process_text(text, doc_type)
            results.append(result)
        
        return results
    
    def get_pipeline_summary(self, results: List[PipelineResult]) -> Dict[str, Any]:
        """
        Get summary statistics for batch processing results.
        
        Args:
            results: List of PipelineResult objects
            
        Returns:
            Dictionary with summary statistics
        """
        if not results:
            return {}
        
        total_documents = len(results)
        successful_documents = sum(1 for r in results if not r.pipeline_stats.get('error'))
        
        # Calculate averages
        avg_processing_time = sum(r.processing_time for r in results) / total_documents
        avg_length_reduction = sum(r.pipeline_stats.get('length_reduction_percentage', 0) for r in results) / total_documents
        
        # Step success rates
        step_success_counts = {}
        step_total_counts = {}
        
        for result in results:
            for step in self.processing_steps:
                step_total_counts[step] = step_total_counts.get(step, 0) + 1
                if step in result.processing_steps:
                    step_success_counts[step] = step_success_counts.get(step, 0) + 1
        
        step_success_rates = {
            step: (step_success_counts.get(step, 0) / step_total_counts[step]) * 100
            for step in self.processing_steps
        }
        
        # Error analysis
        errors = []
        for result in results:
            errors.extend(result.pipeline_stats.get('errors', []))
        
        return {
            'total_documents': total_documents,
            'successful_documents': successful_documents,
            'success_rate': (successful_documents / total_documents) * 100,
            'average_processing_time': round(avg_processing_time, 3),
            'average_length_reduction': round(avg_length_reduction, 2),
            'step_success_rates': step_success_rates,
            'total_errors': len(errors),
            'unique_errors': list(set(errors)),
            'pipeline_steps': self.processing_steps
        }
    
    def add_processing_step(self, step_name: str, step_function: Callable, position: Optional[int] = None):
        """
        Add a custom processing step to the pipeline.
        
        Args:
            step_name: Name of the step
            step_function: Function to execute for this step
            position: Position to insert step (None for end)
        """
        if position is None:
            self.processing_steps.append(step_name)
        else:
            self.processing_steps.insert(position, step_name)
        
        # Store the function
        setattr(self, f'custom_step_{step_name}', step_function)
        
        logger.info(f"Added custom processing step: {step_name}")
    
    def remove_processing_step(self, step_name: str):
        """
        Remove a processing step from the pipeline.
        
        Args:
            step_name: Name of the step to remove
        """
        if step_name in self.processing_steps:
            self.processing_steps.remove(step_name)
            logger.info(f"Removed processing step: {step_name}")
        else:
            logger.warning(f"Step '{step_name}' not found in pipeline")
    
    def reorder_steps(self, new_order: List[str]):
        """
        Reorder the processing steps.
        
        Args:
            new_order: New order of processing steps
        """
        # Validate all steps exist
        for step in new_order:
            if step not in self.processing_steps:
                raise ValueError(f"Step '{step}' not found in current pipeline")
        
        # Validate all original steps are included
        if set(new_order) != set(self.processing_steps):
            raise ValueError("New order must include all existing steps")
        
        self.processing_steps = new_order
        logger.info(f"Reordered processing steps: {new_order}")
    
    def get_step_statistics(self, results: List[PipelineResult], step_name: str) -> Dict[str, Any]:
        """
        Get detailed statistics for a specific processing step.
        
        Args:
            results: List of PipelineResult objects
            step_name: Name of the step to analyze
            
        Returns:
            Dictionary with step-specific statistics
        """
        step_results = []
        
        for result in results:
            if step_name in result.intermediate_results:
                step_results.append(result.intermediate_results[step_name])
        
        if not step_results:
            return {'error': f'No results found for step: {step_name}'}
        
        # Calculate step-specific statistics based on step type
        if step_name == 'cleaning':
            return self._analyze_cleaning_results(step_results)
        elif step_name == 'stopword_removal':
            return self._analyze_stopword_results(step_results)
        elif step_name == 'lemmatization':
            return self._analyze_lemmatization_results(step_results)
        elif step_name == 'segmentation':
            return self._analyze_segmentation_results(step_results)
        elif step_name == 'normalization':
            return self._analyze_normalization_results(step_results)
        elif step_name == 'pii_detection':
            return self._analyze_pii_results(step_results)
        else:
            return {'step_results_count': len(step_results)}
    
    def _analyze_cleaning_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze cleaning step results."""
        total_original_length = sum(r.get('original_length', 0) for r in results)
        total_final_length = sum(r.get('cleaning_stats', {}).get('final_length', 0) for r in results)
        total_boilerplate_removed = sum(r.get('cleaning_stats', {}).get('boilerplate_removed', 0) for r in results)
        
        return {
            'total_documents': len(results),
            'total_original_length': total_original_length,
            'total_final_length': total_final_length,
            'total_length_reduction': total_original_length - total_final_length,
            'average_reduction_percentage': ((total_original_length - total_final_length) / total_original_length * 100) if total_original_length > 0 else 0,
            'total_boilerplate_removed': total_boilerplate_removed
        }
    
    def _analyze_stopword_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze stopword removal results."""
        total_stopwords_removed = sum(r.get('removal_stats', {}).get('stopwords_removed', 0) for r in results)
        total_domain_terms_preserved = sum(r.get('removal_stats', {}).get('domain_terms_preserved', 0) for r in results)
        
        return {
            'total_documents': len(results),
            'total_stopwords_removed': total_stopwords_removed,
            'total_domain_terms_preserved': total_domain_terms_preserved,
            'average_stopwords_per_document': total_stopwords_removed / len(results) if results else 0,
            'average_domain_terms_per_document': total_domain_terms_preserved / len(results) if results else 0
        }
    
    def _analyze_lemmatization_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze lemmatization results."""
        total_technical_terms_preserved = sum(r.get('processing_stats', {}).get('technical_terms_preserved', 0) for r in results)
        total_custom_rules_applied = sum(r.get('processing_stats', {}).get('custom_rules_applied', 0) for r in results)
        
        return {
            'total_documents': len(results),
            'total_technical_terms_preserved': total_technical_terms_preserved,
            'total_custom_rules_applied': total_custom_rules_applied,
            'average_technical_terms_per_document': total_technical_terms_preserved / len(results) if results else 0
        }
    
    def _analyze_segmentation_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze segmentation results."""
        total_sentences = sum(r.get('segmentation_stats', {}).get('total_sentences', 0) for r in results)
        total_sections = sum(r.get('segmentation_stats', {}).get('total_sections', 0) for r in results)
        
        return {
            'total_documents': len(results),
            'total_sentences': total_sentences,
            'total_sections': total_sections,
            'average_sentences_per_document': total_sentences / len(results) if results else 0,
            'average_sections_per_document': total_sections / len(results) if results else 0
        }
    
    def _analyze_normalization_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze normalization results."""
        total_numerical_expressions = sum(r.get('normalization_stats', {}).get('numerical_expressions_found', 0) for r in results)
        total_abbreviations_expanded = sum(r.get('normalization_stats', {}).get('abbreviations_expanded', 0) for r in results)
        
        return {
            'total_documents': len(results),
            'total_numerical_expressions': total_numerical_expressions,
            'total_abbreviations_expanded': total_abbreviations_expanded,
            'average_numerical_expressions_per_document': total_numerical_expressions / len(results) if results else 0,
            'average_abbreviations_per_document': total_abbreviations_expanded / len(results) if results else 0
        }
    
    def _analyze_pii_results(self, results: List[Dict]) -> Dict[str, Any]:
        """Analyze PII detection results."""
        total_pii_detected = sum(len(r.get('pii_detected', [])) for r in results)
        
        # Count by PII type
        pii_types = {}
        for result in results:
            for pii in result.get('pii_detected', []):
                pii_type = pii.get('type', 'unknown')
                pii_types[pii_type] = pii_types.get(pii_type, 0) + 1
        
        return {
            'total_documents': len(results),
            'total_pii_detected': total_pii_detected,
            'average_pii_per_document': total_pii_detected / len(results) if results else 0,
            'pii_by_type': pii_types
        }
    
    def export_configuration(self) -> Dict[str, Any]:
        """
        Export the current pipeline configuration.
        
        Returns:
            Dictionary with pipeline configuration
        """
        return {
            'config': asdict(self.config),
            'processing_steps': self.processing_steps,
            'components': {
                'cleaning': self.config.enable_cleaning,
                'stopword_removal': self.config.enable_stopword_removal,
                'lemmatization': self.config.enable_lemmatization,
                'segmentation': self.config.enable_segmentation,
                'normalization': self.config.enable_normalization,
                'pii_detection': self.config.enable_pii_detection
            }
        }
    
    def load_configuration(self, config_dict: Dict[str, Any]):
        """
        Load pipeline configuration from dictionary.
        
        Args:
            config_dict: Configuration dictionary
        """
        # Update config
        if 'config' in config_dict:
            self.config = PipelineConfig(**config_dict['config'])
        
        # Update processing steps
        if 'processing_steps' in config_dict:
            self.processing_steps = config_dict['processing_steps']
        
        # Reinitialize components
        self._initialize_components()
        
        logger.info("Pipeline configuration loaded")
