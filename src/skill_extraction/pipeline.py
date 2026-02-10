"""
Skill Extraction Pipeline Module

Orchestrates the complete skill extraction pipeline, coordinating all components
and providing a unified interface for skill extraction from documents.
"""

import time
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime
import logging

from .taxonomy import SkillTaxonomy, SkillEntry, SkillCategory
from .extractor import SkillExtractor, ExtractedSkill, ExtractionResult
from .normalizer import SkillNormalizer, NormalizationResult
from .context_analyzer import SkillContextAnalyzer, ContextAnalysis, ContextResult
from .co_occurrence import SkillCoOccurrenceAnalyzer, PatternAnalysis
from .confidence_scorer import ConfidenceScorer, ScoringResult

logger = logging.getLogger(__name__)

@dataclass
class PipelineConfig:
    """Configuration for skill extraction pipeline"""
    # Component enablement
    enable_normalization: bool = True
    enable_context_analysis: bool = True
    enable_co_occurrence_analysis: bool = True
    enable_confidence_scoring: bool = True
    
    # Extraction settings
    use_rule_based: bool = True
    use_ml_approach: bool = True
    min_confidence_threshold: float = 0.5
    max_skills_per_document: int = 100
    
    # Analysis settings
    enable_pattern_detection: bool = True
    enable_clustering: bool = True
    context_window_sizes: List[int] = field(default_factory=lambda: [50, 100, 200])
    
    # Output settings
    include_intermediate_results: bool = True
    include_statistics: bool = True
    include_traceability: bool = True
    
    # Performance settings
    enable_caching: bool = True
    batch_size: int = 50
    max_workers: int = 4

@dataclass
class ExtractedSkillInfo:
    """Complete information about an extracted skill"""
    name: str
    canonical_name: str
    category: SkillCategory
    confidence: float
    context: str
    position: Tuple[int, int]
    frequency: int
    extraction_method: str
    context_type: str
    importance_level: str
    relevance_score: float
    validation_score: float
    surrounding_skills: List[str]
    contextual_evidence: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class PipelineResult:
    """Complete result of skill extraction pipeline"""
    original_text: str
    document_type: str
    extracted_skills: List[ExtractedSkillInfo]
    extraction_result: ExtractionResult
    context_result: Optional[ContextResult]
    pattern_result: Optional[PatternAnalysis]
    scoring_results: List[ScoringResult]
    pipeline_stats: Dict[str, Any]
    processing_time: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class SkillExtractionPipeline:
    """
    Complete skill extraction pipeline orchestrating all components.
    
    Features:
    - End-to-end skill extraction
    - Component coordination and data flow
    - Progress tracking and callbacks
    - Performance optimization
    - Error handling and recovery
    - Batch processing support
    - Comprehensive logging and traceability
    - Configurable pipeline steps
    - Integration-ready output format
    """
    
    def __init__(self, taxonomy: Optional[SkillTaxonomy] = None, config: Optional[PipelineConfig] = None):
        """
        Initialize skill extraction pipeline.
        
        Args:
            taxonomy: SkillTaxonomy instance (creates default if None)
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        self.taxonomy = taxonomy or SkillTaxonomy()
        
        # Initialize components
        self._initialize_components()
        
        # Setup pipeline steps
        self.pipeline_steps = []
        self._setup_pipeline_steps()
        
        logger.info("SkillExtractionPipeline initialized")
    
    def _initialize_components(self):
        """Initialize all pipeline components."""
        # Skill extractor
        extractor_config = {
            'use_ml_approach': self.config.use_ml_approach,
            'use_rule_based': self.config.use_rule_based,
            'min_confidence_threshold': self.config.min_confidence_threshold,
            'max_skills_per_document': self.config.max_skills_per_document,
            'enable_context_analysis': self.config.enable_context_analysis
        }
        self.extractor = SkillExtractor(self.taxonomy, extractor_config)
        
        # Skill normalizer
        if self.config.enable_normalization:
            normalizer_config = {
                'enable_case_normalization': True,
                'enable_whitespace_normalization': True,
                'enable_abbreviation_expansion': True,
                'enable_variation_normalization': True
            }
            self.normalizer = SkillNormalizer(self.taxonomy, normalizer_config)
        
        # Context analyzer
        if self.config.enable_context_analysis:
            context_config = {
                'enable_section_analysis': True,
                'enable_context_classification': True,
                'enable_importance_detection': True,
                'context_window_size': 100
            }
            self.context_analyzer = SkillContextAnalyzer(self.taxonomy, context_config)
        
        # Co-occurrence analyzer
        if self.config.enable_co_occurrence_analysis:
            co_config = {
                'enable_sentence_analysis': True,
                'enable_section_analysis': True,
                'enable_network_analysis': True,
                'enable_clustering': self.config.enable_clustering,
                'context_window_sizes': self.config.context_window_sizes
            }
            self.co_occurrence_analyzer = SkillCoOccurrenceAnalyzer(self.taxonomy, co_config)
        
        # Confidence scorer
        if self.config.enable_confidence_scoring:
            scorer_config = {
                'enable_context_scoring': True,
                'enable_taxonomy_validation': True,
                'enable_linguistic_analysis': True,
                'enable_position_scoring': True
            }
            self.confidence_scorer = ConfidenceScorer(self.taxonomy, scorer_config)
    
    def _setup_pipeline_steps(self):
        """Setup the pipeline processing steps."""
        if self.config.enable_normalization:
            self.pipeline_steps.append('normalization')
        
        self.pipeline_steps.append('extraction')
        
        if self.config.enable_context_analysis:
            self.pipeline_steps.append('context_analysis')
        
        if self.config.enable_co_occurrence_analysis:
            self.pipeline_steps.append('co_occurrence_analysis')
        
        if self.config.enable_confidence_scoring:
            self.pipeline_steps.append('confidence_scoring')
    
    def extract_skills(self, text: str, document_type: str = 'resume',
                      progress_callback: Optional[Callable] = None) -> PipelineResult:
        """
        Extract skills from text using the complete pipeline.
        
        Args:
            text: Input text to process
            document_type: Type of document ('resume' or 'job_description')
            progress_callback: Optional progress callback function
            
        Returns:
            PipelineResult with complete extraction information
        """
        start_time = time.time()
        
        if not text:
            return PipelineResult(
                original_text=text,
                document_type=document_type,
                extracted_skills=[],
                extraction_result=ExtractionResult(text, [], {}, 0.0),
                context_result=None,
                pattern_result=None,
                scoring_results=[],
                pipeline_stats={'error': 'Empty text provided'},
                processing_time=0.0
            )
        
        try:
            # Initialize results
            extraction_result = None
            context_result = None
            pattern_result = None
            scoring_results = []
            intermediate_results = {}
            
            # Step 1: Skill Extraction
            if progress_callback:
                progress_callback({'step': 'extraction', 'progress': 10})
            
            extraction_result = self.extractor.extract_skills(text, document_type)
            
            if not extraction_result.extracted_skills:
                logger.warning("No skills extracted from text")
                return self._create_empty_result(text, document_type, extraction_result, start_time)
            
            # Step 2: Normalization (if enabled)
            if self.config.enable_normalization and progress_callback:
                progress_callback({'step': 'normalization', 'progress': 30})
            
            normalized_skills = []
            if self.config.enable_normalization:
                for skill in extraction_result.extracted_skills:
                    norm_result = self.normalizer.normalize_skill(skill.name)
                    normalized_skills.append(norm_result)
            else:
                # Create dummy normalization results
                for skill in extraction_result.extracted_skills:
                    from .normalizer import NormalizationResult
                    dummy_norm = NormalizationResult(
                        original_skill=skill.name,
                        normalized_skill=skill.name,
                        canonical_name=skill.canonical_name,
                        category=skill.category,
                        confidence=skill.confidence,
                        normalization_method='none',
                        transformations_applied=[]
                    )
                    normalized_skills.append(dummy_norm)
            
            # Step 3: Context Analysis (if enabled)
            if self.config.enable_context_analysis and progress_callback:
                progress_callback({'step': 'context_analysis', 'progress': 50})
            
            skill_names = [norm.canonical_name for norm in normalized_skills]
            
            if self.config.enable_context_analysis:
                context_result = self.context_analyzer.analyze_context(text, skill_names, document_type)
            else:
                # Create dummy context result
                from .context_analyzer import ContextResult
                dummy_context = ContextResult(
                    original_text=text,
                    document_type=document_type,
                    context_analyses=[],
                    section_mapping={},
                    processing_stats={'disabled': True}
                )
                context_result = dummy_context
            
            # Step 4: Co-occurrence Analysis (if enabled)
            if self.config.enable_co_occurrence_analysis and progress_callback:
                progress_callback({'step': 'co_occurrence_analysis', 'progress': 70})
            
            if self.config.enable_co_occurrence_analysis:
                pattern_result = self.co_occurrence_analyzer.analyze_patterns(text, skill_names, document_type)
            
            # Step 5: Confidence Scoring (if enabled)
            if self.config.enable_confidence_scoring and progress_callback:
                progress_callback({'step': 'confidence_scoring', 'progress': 90})
            
            if self.config.enable_confidence_scoring:
                scoring_results = self._score_skills(extraction_result.extracted_skills, 
                                                 context_result, document_type)
            
            # Step 6: Assemble final results
            if progress_callback:
                progress_callback({'step': 'finalization', 'progress': 100})
            
            final_skills = self._assemble_final_skills(extraction_result.extracted_skills,
                                                      normalized_skills,
                                                      context_result,
                                                      scoring_results)
            
            # Calculate pipeline statistics
            pipeline_stats = self._calculate_pipeline_stats(
                text, extraction_result, context_result, pattern_result, scoring_results
            )
            
            processing_time = time.time() - start_time
            
            logger.info(f"Pipeline completed: extracted {len(final_skills)} skills in {processing_time:.3f}s")
            
            return PipelineResult(
                original_text=text,
                document_type=document_type,
                extracted_skills=final_skills,
                extraction_result=extraction_result,
                context_result=context_result,
                pattern_result=pattern_result,
                scoring_results=scoring_results,
                pipeline_stats=pipeline_stats,
                processing_time=processing_time
            )
        
        except Exception as e:
            logger.error(f"Pipeline processing failed: {e}")
            return PipelineResult(
                original_text=text,
                document_type=document_type,
                extracted_skills=[],
                extraction_result=extraction_result or ExtractionResult(text, [], {}, 0.0),
                context_result=context_result,
                pattern_result=pattern_result,
                scoring_results=scoring_results,
                pipeline_stats={'error': str(e)},
                processing_time=time.time() - start_time
            )
    
    def _score_skills(self, extracted_skills: List[ExtractedSkill], 
                      context_result: Optional[ContextResult], 
                      document_type: str) -> List[ScoringResult]:
        """Score confidence for all extracted skills."""
        scoring_results = []
        
        # Create context analysis lookup
        context_lookup = {}
        if context_result:
            for analysis in context_result.context_analyses:
                context_lookup[analysis.skill_name] = analysis
        
        total_skills = len(extracted_skills)
        
        for skill in extracted_skills:
            context_analysis = context_lookup.get(skill.canonical_name)
            
            scoring_result = self.confidence_scorer.score_skill_confidence(
                skill_name=skill.canonical_name,
                original_confidence=skill.confidence,
                context_analysis=context_analysis,
                extraction_method=skill.extraction_method,
                frequency=skill.frequency,
                total_skills=total_skills,
                document_type=document_type
            )
            
            scoring_results.append(scoring_result)
        
        return scoring_results
    
    def _assemble_final_skills(self, extracted_skills: List[ExtractedSkill],
                             normalized_skills: List[NormalizationResult],
                             context_result: Optional[ContextResult],
                             scoring_results: List[ScoringResult]) -> List[ExtractedSkillInfo]:
        """Assemble final skill information from all components."""
        final_skills = []
        
        # Create lookups
        context_lookup = {}
        if context_result:
            for analysis in context_result.context_analyses:
                context_lookup[analysis.skill_name] = analysis
        
        scoring_lookup = {result.skill_name: result for result in scoring_results}
        
        for i, skill in enumerate(extracted_skills):
            norm_result = normalized_skills[i] if i < len(normalized_skills) else None
            context_analysis = context_lookup.get(skill.canonical_name)
            scoring_result = scoring_lookup.get(skill.canonical_name)
            
            # Use the best confidence score available
            final_confidence = skill.confidence
            if scoring_result:
                final_confidence = scoring_result.final_confidence
            
            final_skill = ExtractedSkillInfo(
                name=skill.name,
                canonical_name=skill.canonical_name,
                category=skill.category,
                confidence=final_confidence,
                context=skill.context,
                position=skill.position,
                frequency=skill.frequency,
                extraction_method=skill.extraction_method,
                context_type=context_analysis.context_type if context_analysis else 'general',
                importance_level=context_analysis.importance_level if context_analysis else 'medium',
                relevance_score=context_analysis.relevance_score if context_analysis else 0.5,
                validation_score=scoring_result.validation_result.validation_score if scoring_result else 0.5,
                surrounding_skills=context_analysis.surrounding_skills if context_analysis else [],
                contextual_evidence=context_analysis.contextual_evidence if context_analysis else []
            )
            
            final_skills.append(final_skill)
        
        # Sort by confidence and frequency
        final_skills.sort(key=lambda x: (x.confidence, x.frequency), reverse=True)
        
        return final_skills
    
    def _calculate_pipeline_stats(self, text: str, extraction_result: ExtractionResult,
                                context_result: Optional[ContextResult],
                                pattern_result: Optional[PatternAnalysis],
                                scoring_results: List[ScoringResult]) -> Dict[str, Any]:
        """Calculate comprehensive pipeline statistics."""
        stats = {
            'text_length': len(text),
            'text_words': len(text.split()),
            'pipeline_steps_completed': self.pipeline_steps,
            'extraction_stats': extraction_result.extraction_stats,
            'processing_time_breakdown': {}
        }
        
        # Add context statistics
        if context_result:
            stats['context_stats'] = context_result.processing_stats
        
        # Add pattern statistics
        if pattern_result:
            stats['pattern_stats'] = pattern_result.pattern_statistics
        
        # Add scoring statistics
        if scoring_results:
            from .confidence_scorer import ConfidenceScorer
            temp_scorer = ConfidenceScorer(self.taxonomy)
            stats['scoring_stats'] = temp_scorer.get_confidence_statistics(scoring_results)
        
        # Component performance
        stats['component_performance'] = {
            'extraction_time': extraction_result.processing_time,
            'normalization_enabled': self.config.enable_normalization,
            'context_analysis_enabled': self.config.enable_context_analysis,
            'co_occurrence_enabled': self.config.enable_co_occurrence_analysis,
            'confidence_scoring_enabled': self.config.enable_confidence_scoring
        }
        
        return stats
    
    def _create_empty_result(self, text: str, document_type: str,
                            extraction_result: ExtractionResult, start_time: float) -> PipelineResult:
        """Create empty result when no skills are extracted."""
        return PipelineResult(
            original_text=text,
            document_type=document_type,
            extracted_skills=[],
            extraction_result=extraction_result,
            context_result=None,
            pattern_result=None,
            scoring_results=[],
            pipeline_stats={'no_skills_found': True},
            processing_time=time.time() - start_time
        )
    
    def extract_skills_batch(self, texts: List[str], document_types: List[str] = None,
                           progress_callback: Optional[Callable] = None) -> List[PipelineResult]:
        """
        Extract skills from multiple texts in batch.
        
        Args:
            texts: List of texts to process
            document_types: List of document types (optional)
            progress_callback: Optional progress callback
            
        Returns:
            List of PipelineResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        total_docs = len(texts)
        
        for i, (text, doc_type) in enumerate(zip(texts, document_types)):
            if progress_callback:
                progress_callback({
                    'document': i + 1,
                    'total_documents': total_docs,
                    'progress_percentage': ((i + 1) / total_docs) * 100
                })
            
            result = self.extract_skills(text, doc_type, progress_callback)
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
        total_skills = sum(len(r.extracted_skills) for r in results)
        
        # Calculate averages
        avg_processing_time = sum(r.processing_time for r in results) / total_documents
        avg_skills_per_document = total_skills / total_documents if total_documents > 0 else 0
        
        # Skill category distribution
        category_counts = {}
        for result in results:
            for skill in result.extracted_skills:
                category = skill.category.value
                category_counts[category] = category_counts.get(category, 0) + 1
        
        # Confidence distribution
        confidence_levels = {'high': 0, 'medium': 0, 'low': 0}
        for result in results:
            for skill in result.extracted_skills:
                if skill.confidence >= 0.8:
                    confidence_levels['high'] += 1
                elif skill.confidence >= 0.6:
                    confidence_levels['medium'] += 1
                else:
                    confidence_levels['low'] += 1
        
        return {
            'total_documents': total_documents,
            'successful_documents': successful_documents,
            'success_rate': (successful_documents / total_documents) * 100,
            'total_skills_extracted': total_skills,
            'average_skills_per_document': avg_skills_per_document,
            'average_processing_time': avg_processing_time,
            'category_distribution': category_counts,
            'confidence_distribution': confidence_levels,
            'pipeline_config': {
                'normalization_enabled': self.config.enable_normalization,
                'context_analysis_enabled': self.config.enable_context_analysis,
                'co_occurrence_enabled': self.config.enable_co_occurrence_analysis,
                'confidence_scoring_enabled': self.config.enable_confidence_scoring
            }
        }
    
    def filter_skills(self, skills: List[ExtractedSkillInfo],
                      min_confidence: float = 0.6,
                      categories: Optional[List[SkillCategory]] = None,
                      max_skills: Optional[int] = None) -> List[ExtractedSkillInfo]:
        """
        Filter extracted skills based on criteria.
        
        Args:
            skills: List of extracted skills
            min_confidence: Minimum confidence threshold
            categories: List of categories to include (optional)
            max_skills: Maximum number of skills to return (optional)
            
        Returns:
            Filtered list of skills
        """
        filtered_skills = []
        
        for skill in skills:
            # Confidence filter
            if skill.confidence < min_confidence:
                continue
            
            # Category filter
            if categories and skill.category not in categories:
                continue
            
            filtered_skills.append(skill)
        
        # Limit number of skills
        if max_skills and len(filtered_skills) > max_skills:
            filtered_skills = filtered_skills[:max_skills]
        
        return filtered_skills
    
    def export_results(self, results: List[PipelineResult], file_path: str, format: str = 'json'):
        """
        Export pipeline results to file.
        
        Args:
            results: List of PipelineResult objects
            file_path: Path to export file
            format: Export format ('json', 'csv')
        """
        try:
            if format == 'json':
                self._export_json(results, file_path)
            elif format == 'csv':
                self._export_csv(results, file_path)
            else:
                raise ValueError(f"Unsupported export format: {format}")
            
            logger.info(f"Results exported to {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to export results: {e}")
            raise
    
    def _export_json(self, results: List[PipelineResult], file_path: str):
        """Export results as JSON."""
        import json
        
        export_data = []
        
        for result in results:
            doc_data = {
                'document_type': result.document_type,
                'text_length': len(result.original_text),
                'processing_time': result.processing_time,
                'extracted_skills': []
            }
            
            for skill in result.extracted_skills:
                skill_data = {
                    'name': skill.name,
                    'canonical_name': skill.canonical_name,
                    'category': skill.category.value,
                    'confidence': skill.confidence,
                    'frequency': skill.frequency,
                    'extraction_method': skill.extraction_method,
                    'context_type': skill.context_type,
                    'importance_level': skill.importance_level,
                    'relevance_score': skill.relevance_score,
                    'position': skill.position,
                    'context': skill.context[:200] + '...' if len(skill.context) > 200 else skill.context
                }
                doc_data['extracted_skills'].append(skill_data)
            
            export_data.append(doc_data)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
    
    def _export_csv(self, results: List[PipelineResult], file_path: str):
        """Export results as CSV."""
        import csv
        
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow([
                'document_type', 'skill_name', 'canonical_name', 'category',
                'confidence', 'frequency', 'extraction_method', 'context_type',
                'importance_level', 'relevance_score', 'position'
            ])
            
            # Data rows
            for result in results:
                for skill in result.extracted_skills:
                    writer.writerow([
                        result.document_type,
                        skill.name,
                        skill.canonical_name,
                        skill.category.value,
                        skill.confidence,
                        skill.frequency,
                        skill.extraction_method,
                        skill.context_type,
                        skill.importance_level,
                        skill.relevance_score,
                        f"{skill.position[0]}-{skill.position[1]}"
                    ])
    
    def update_taxonomy(self, new_skills: List[SkillEntry]):
        """
        Update the taxonomy with new skills.
        
        Args:
            new_skills: List of new SkillEntry objects
        """
        self.taxonomy.update_taxonomy(new_skills)
        
        # Reinitialize components with updated taxonomy
        self._initialize_components()
        
        logger.info(f"Updated taxonomy with {len(new_skills)} new skills")
    
    def get_component_info(self) -> Dict[str, Any]:
        """
        Get information about pipeline components.
        
        Returns:
            Dictionary with component information
        """
        return {
            'taxonomy_stats': self.taxonomy.get_statistics(),
            'pipeline_config': {
                'normalization_enabled': self.config.enable_normalization,
                'context_analysis_enabled': self.config.enable_context_analysis,
                'co_occurrence_enabled': self.config.enable_co_occurrence_analysis,
                'confidence_scoring_enabled': self.config.enable_confidence_scoring,
                'use_rule_based': self.config.use_rule_based,
                'use_ml_approach': self.config.use_ml_approach,
                'min_confidence_threshold': self.config.min_confidence_threshold,
                'max_skills_per_document': self.config.max_skills_per_document
            },
            'pipeline_steps': self.pipeline_steps
        }
