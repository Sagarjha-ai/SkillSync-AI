"""
Confidence Scoring and Validation System for Skill Extraction

Provides comprehensive confidence scoring and validation for extracted skills
using multiple factors and validation rules.
"""

import re
from typing import Dict, List, Optional, Tuple, Set, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
import logging
from collections import defaultdict
import math

# ML imports (optional)
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

from .taxonomy import SkillTaxonomy, SkillEntry, SkillCategory
from .context_analyzer import ContextAnalysis

logger = logging.getLogger(__name__)

@dataclass
class ConfidenceFactors:
    """Factors contributing to confidence score"""
    extraction_method_score: float = 0.0
    context_relevance_score: float = 0.0
    taxonomy_match_score: float = 0.0
    frequency_score: float = 0.0
    position_score: float = 0.0
    linguistic_score: float = 0.0
    pattern_score: float = 0.0
    validation_score: float = 0.0
    
    def total_score(self) -> float:
        """Calculate total confidence score"""
        return (self.extraction_method_score * 0.2 +
                self.context_relevance_score * 0.2 +
                self.taxonomy_match_score * 0.15 +
                self.frequency_score * 0.15 +
                self.position_score * 0.1 +
                self.linguistic_score * 0.1 +
                self.pattern_score * 0.05 +
                self.validation_score * 0.05)

@dataclass
class ValidationResult:
    """Result of skill validation"""
    is_valid: bool
    validation_reasons: List[str]
    warning_reasons: List[str]
    error_reasons: List[str]
    confidence_adjustment: float
    validation_score: float

@dataclass
class ScoringResult:
    """Result of confidence scoring"""
    skill_name: str
    original_confidence: float
    final_confidence: float
    confidence_factors: ConfidenceFactors
    validation_result: ValidationResult
    confidence_level: str  # 'high', 'medium', 'low'
    recommendation: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class ConfidenceScorer:
    """
    Advanced confidence scoring and validation system for skill extraction.
    
    Features:
    - Multi-factor confidence scoring
    - Context-aware confidence adjustment
    - Taxonomy-based validation
    - Linguistic pattern analysis
    - Position-based scoring
    - Frequency-based validation
    - Custom validation rules
    - Confidence level classification
    - Recommendation system
    """
    
    # Confidence level thresholds
    CONFIDENCE_THRESHOLDS = {
        'high': 0.8,
        'medium': 0.6,
        'low': 0.4
    }
    
    # Extraction method weights
    EXTRACTION_METHOD_WEIGHTS = {
        'taxonomy_based': 0.95,
        'ml_based': 0.85,
        'rule_based': 0.75,
        'hybrid': 0.90
    }
    
    # Position weights (earlier in document = higher confidence)
    POSITION_WEIGHTS = {
        'skills_section': 0.9,
        'requirements': 0.9,
        'summary': 0.8,
        'experience': 0.7,
        'education': 0.6,
        'projects': 0.7,
        'general': 0.5
    }
    
    # Linguistic indicators
    POSITIVE_INDICATORS = [
        'proficient', 'expert', 'advanced', 'skilled', 'experienced',
        'certified', 'specialized', 'master', 'senior', 'lead'
    ]
    
    NEGATIVE_INDICATORS = [
        'basic', 'beginner', 'junior', 'entry', 'learning', 'familiar',
        'some', 'limited', 'introductory', 'basic knowledge'
    ]
    
    # Validation rules
    VALIDATION_RULES = {
        'min_skill_length': 2,
        'max_skill_length': 50,
        'min_confidence_threshold': 0.3,
        'required_context_keywords': [],
        'forbidden_context_keywords': ['salary', 'benefits', 'location', 'company'],
        'max_frequency_ratio': 0.1  # Skill shouldn't appear more than 10% of total skills
    }
    
    def __init__(self, taxonomy: SkillTaxonomy, config: Optional[Dict] = None):
        """
        Initialize confidence scorer.
        
        Args:
            taxonomy: SkillTaxonomy instance
            config: Configuration dictionary
        """
        self.taxonomy = taxonomy
        self.config = config or {}
        
        # Configuration options
        self.enable_context_scoring = self.config.get('enable_context_scoring', True)
        self.enable_taxonomy_validation = self.config.get('enable_taxonomy_validation', True)
        self.enable_linguistic_analysis = self.config.get('enable_linguistic_analysis', True)
        self.enable_position_scoring = self.config.get('enable_position_scoring', True)
        self.enable_frequency_scoring = self.config.get('enable_frequency_scoring', True)
        self.enable_custom_validation = self.config.get('enable_custom_validation', True)
        self.custom_validation_rules = self.config.get('custom_validation_rules', {})
        
        # Merge custom validation rules
        self.VALIDATION_RULES.update(self.custom_validation_rules)
        
        logger.info("ConfidenceScorer initialized")
    
    def score_skill_confidence(self, skill_name: str, original_confidence: float,
                              context_analysis: Optional[ContextAnalysis] = None,
                              extraction_method: str = 'rule_based',
                              frequency: int = 1,
                              total_skills: int = 1,
                              document_type: str = 'resume') -> ScoringResult:
        """
        Calculate comprehensive confidence score for a skill.
        
        Args:
            skill_name: Name of the skill
            original_confidence: Original confidence from extraction
            context_analysis: Context analysis result (optional)
            extraction_method: Method used for extraction
            frequency: Frequency of skill in document
            total_skills: Total number of skills extracted
            document_type: Type of document
            
        Returns:
            ScoringResult with detailed confidence analysis
        """
        try:
            # Initialize confidence factors
            factors = ConfidenceFactors()
            
            # Step 1: Extraction method scoring
            factors.extraction_method_score = self._score_extraction_method(extraction_method)
            
            # Step 2: Context relevance scoring
            if self.enable_context_scoring and context_analysis:
                factors.context_relevance_score = self._score_context_relevance(context_analysis)
            
            # Step 3: Taxonomy match scoring
            if self.enable_taxonomy_validation:
                factors.taxonomy_match_score = self._score_taxonomy_match(skill_name)
            
            # Step 4: Frequency scoring
            if self.enable_frequency_scoring:
                factors.frequency_score = self._score_frequency(frequency, total_skills)
            
            # Step 5: Position scoring
            if self.enable_position_scoring and context_analysis:
                factors.position_score = self._score_position(context_analysis)
            
            # Step 6: Linguistic scoring
            if self.enable_linguistic_analysis and context_analysis:
                factors.linguistic_score = self._score_linguistic_factors(context_analysis)
            
            # Step 7: Pattern scoring
            factors.pattern_score = self._score_pattern_factors(skill_name, context_analysis)
            
            # Step 8: Validation scoring
            validation_result = self._validate_skill(skill_name, context_analysis, 
                                                     frequency, total_skills)
            factors.validation_score = validation_result.validation_score
            
            # Calculate final confidence
            base_confidence = factors.total_score()
            final_confidence = min(max(base_confidence + validation_result.confidence_adjustment, 0.0), 1.0)
            
            # Determine confidence level
            confidence_level = self._determine_confidence_level(final_confidence)
            
            # Generate recommendation
            recommendation = self._generate_recommendation(final_confidence, validation_result)
            
            return ScoringResult(
                skill_name=skill_name,
                original_confidence=original_confidence,
                final_confidence=final_confidence,
                confidence_factors=factors,
                validation_result=validation_result,
                confidence_level=confidence_level,
                recommendation=recommendation
            )
        
        except Exception as e:
            logger.error(f"Confidence scoring failed for '{skill_name}': {e}")
            return ScoringResult(
                skill_name=skill_name,
                original_confidence=original_confidence,
                final_confidence=max(original_confidence - 0.2, 0.0),
                confidence_factors=ConfidenceFactors(),
                validation_result=ValidationResult(
                    is_valid=False,
                    validation_reasons=[],
                    warning_reasons=[],
                    error_reasons=[f"Scoring error: {str(e)}"],
                    confidence_adjustment=-0.2,
                    validation_score=0.0
                ),
                confidence_level='low',
                recommendation="Manual review required due to scoring error"
            )
    
    def _score_extraction_method(self, extraction_method: str) -> float:
        """Score based on extraction method."""
        return self.EXTRACTION_METHOD_WEIGHTS.get(extraction_method, 0.5)
    
    def _score_context_relevance(self, context_analysis: ContextAnalysis) -> float:
        """Score based on context relevance."""
        if not context_analysis:
            return 0.5
        
        score = 0.0
        
        # Relevance score
        score += context_analysis.relevance_score * 0.6
        
        # Importance level
        importance_scores = {'high': 1.0, 'medium': 0.7, 'low': 0.4}
        score += importance_scores.get(context_analysis.importance_level, 0.5) * 0.3
        
        # Confidence boost from context
        score += context_analysis.confidence_boost * 0.1
        
        return min(score, 1.0)
    
    def _score_taxonomy_match(self, skill_name: str) -> float:
        """Score based on taxonomy match."""
        skill_entry = self.taxonomy.get_skill(skill_name)
        
        if skill_entry:
            # Exact match gets highest score
            if skill_entry.canonical_name.lower() == skill_name.lower():
                return 1.0
            
            # Synonym match gets high score
            if skill_name.lower() in [s.lower() for s in skill_entry.synonyms]:
                return 0.9
            
            # Abbreviation match gets medium score
            if skill_name.lower() in [a.lower() for a in skill_entry.abbreviations]:
                return 0.8
            
            # Partial match gets lower score
            return 0.6
        
        # No taxonomy match
        return 0.3
    
    def _score_frequency(self, frequency: int, total_skills: int) -> float:
        """Score based on skill frequency."""
        if total_skills == 0:
            return 0.5
        
        frequency_ratio = frequency / total_skills
        
        # Optimal frequency is 1-3 occurrences
        if frequency == 1:
            return 0.8
        elif frequency <= 3:
            return 1.0
        elif frequency <= 5:
            return 0.7
        else:
            # Too many occurrences might indicate false positives
            return max(0.3, 1.0 - (frequency - 5) * 0.1)
    
    def _score_position(self, context_analysis: ContextAnalysis) -> float:
        """Score based on position in document."""
        if not context_analysis:
            return 0.5
        
        # Document section scoring
        section_score = self.POSITION_WEIGHTS.get(context_analysis.document_section, 0.5)
        
        # Position within section (earlier is better)
        position_score = max(0.3, 1.0 - context_analysis.section_position)
        
        # Section position gets 70% weight, position within section gets 30%
        return section_score * 0.7 + position_score * 0.3
    
    def _score_linguistic_factors(self, context_analysis: ContextAnalysis) -> float:
        """Score based on linguistic indicators."""
        if not context_analysis:
            return 0.5
        
        score = 0.5  # Base score
        
        # Check for positive indicators
        context_lower = ' '.join(context_analysis.context_keywords).lower()
        
        positive_count = sum(1 for indicator in self.POSITIVE_INDICATORS 
                           if indicator in context_lower)
        negative_count = sum(1 for indicator in self.NEGATIVE_INDICATORS 
                           if indicator in context_lower)
        
        # Adjust score based on indicators
        if positive_count > 0:
            score += min(positive_count * 0.2, 0.4)
        
        if negative_count > 0:
            score -= min(negative_count * 0.15, 0.3)
        
        return max(0.0, min(score, 1.0))
    
    def _score_pattern_factors(self, skill_name: str, context_analysis: Optional[ContextAnalysis]) -> float:
        """Score based on pattern factors."""
        score = 0.5
        
        # Multi-word skills get higher score
        if len(skill_name.split()) > 1:
            score += 0.2
        
        # Skills with contextual evidence get higher score
        if context_analysis and context_analysis.contextual_evidence:
            score += min(len(context_analysis.contextual_evidence) * 0.1, 0.3)
        
        return min(score, 1.0)
    
    def _validate_skill(self, skill_name: str, context_analysis: Optional[ContextAnalysis],
                        frequency: int, total_skills: int) -> ValidationResult:
        """Validate skill and return validation result."""
        is_valid = True
        validation_reasons = []
        warning_reasons = []
        error_reasons = []
        confidence_adjustment = 0.0
        
        # Length validation
        if len(skill_name) < self.VALIDATION_RULES['min_skill_length']:
            is_valid = False
            error_reasons.append(f"Skill name too short: {len(skill_name)} chars")
            confidence_adjustment -= 0.3
        
        if len(skill_name) > self.VALIDATION_RULES['max_skill_length']:
            is_valid = False
            error_reasons.append(f"Skill name too long: {len(skill_name)} chars")
            confidence_adjustment -= 0.2
        
        # Frequency validation
        if total_skills > 0:
            frequency_ratio = frequency / total_skills
            if frequency_ratio > self.VALIDATION_RULES['max_frequency_ratio']:
                warning_reasons.append(f"High frequency ratio: {frequency_ratio:.2f}")
                confidence_adjustment -= 0.1
        
        # Context validation
        if context_analysis:
            # Check for forbidden context keywords
            context_text = ' '.join(context_analysis.context_keywords).lower()
            for forbidden in self.VALIDATION_RULES['forbidden_context_keywords']:
                if forbidden in context_text:
                    warning_reasons.append(f"Found forbidden context: {forbidden}")
                    confidence_adjustment -= 0.15
            
            # Check for required context keywords
            if self.VALIDATION_RULES['required_context_keywords']:
                found_required = any(keyword in context_text 
                                   for keyword in self.VALIDATION_RULES['required_context_keywords'])
                if not found_required:
                    warning_reasons.append("Missing required context keywords")
                    confidence_adjustment -= 0.1
        
        # Taxonomy validation
        if self.enable_taxonomy_validation:
            skill_entry = self.taxonomy.get_skill(skill_name)
            if not skill_entry:
                warning_reasons.append("Skill not found in taxonomy")
                confidence_adjustment -= 0.1
            else:
                validation_reasons.append(f"Found in taxonomy: {skill_entry.category.value}")
        
        # Custom validation rules
        if self.enable_custom_validation:
            custom_adjustment = self._apply_custom_validation_rules(skill_name, context_analysis)
            confidence_adjustment += custom_adjustment
        
        # Calculate validation score
        validation_score = max(0.0, 1.0 + confidence_adjustment)
        
        return ValidationResult(
            is_valid=is_valid,
            validation_reasons=validation_reasons,
            warning_reasons=warning_reasons,
            error_reasons=error_reasons,
            confidence_adjustment=confidence_adjustment,
            validation_score=validation_score
        )
    
    def _apply_custom_validation_rules(self, skill_name: str, 
                                     context_analysis: Optional[ContextAnalysis]) -> float:
        """Apply custom validation rules."""
        adjustment = 0.0
        
        # Add custom validation logic here based on self.custom_validation_rules
        
        return adjustment
    
    def _determine_confidence_level(self, confidence: float) -> str:
        """Determine confidence level from score."""
        if confidence >= self.CONFIDENCE_THRESHOLDS['high']:
            return 'high'
        elif confidence >= self.CONFIDENCE_THRESHOLDS['medium']:
            return 'medium'
        else:
            return 'low'
    
    def _generate_recommendation(self, confidence: float, 
                                validation_result: ValidationResult) -> str:
        """Generate recommendation based on confidence and validation."""
        if validation_result.error_reasons:
            return "Reject: Critical validation errors found"
        
        if confidence >= 0.9:
            return "Accept: High confidence with strong validation"
        elif confidence >= 0.8:
            return "Accept: High confidence"
        elif confidence >= 0.7:
            return "Accept: Good confidence"
        elif confidence >= 0.6:
            return "Review: Medium confidence, consider context"
        elif confidence >= 0.4:
            return "Review: Low confidence, manual verification recommended"
        else:
            return "Reject: Very low confidence"
    
    def score_skills_batch(self, skills_data: List[Dict[str, Any]]) -> List[ScoringResult]:
        """
        Score multiple skills in batch.
        
        Args:
            skills_data: List of dictionaries with skill information
            
        Returns:
            List of ScoringResult objects
        """
        results = []
        
        for skill_data in skills_data:
            result = self.score_skill_confidence(
                skill_name=skill_data.get('name', ''),
                original_confidence=skill_data.get('confidence', 0.5),
                context_analysis=skill_data.get('context_analysis'),
                extraction_method=skill_data.get('extraction_method', 'rule_based'),
                frequency=skill_data.get('frequency', 1),
                total_skills=skill_data.get('total_skills', 1),
                document_type=skill_data.get('document_type', 'resume')
            )
            results.append(result)
        
        return results
    
    def filter_skills_by_confidence(self, skills: List[ScoringResult], 
                                  min_confidence: float = 0.6,
                                  require_valid: bool = True) -> List[ScoringResult]:
        """
        Filter skills by confidence and validation criteria.
        
        Args:
            skills: List of scoring results
            min_confidence: Minimum confidence threshold
            require_valid: Whether to require validation to pass
            
        Returns:
            Filtered list of skills
        """
        filtered_skills = []
        
        for skill in skills:
            if skill.final_confidence >= min_confidence:
                if not require_valid or skill.validation_result.is_valid:
                    filtered_skills.append(skill)
        
        return filtered_skills
    
    def get_confidence_statistics(self, results: List[ScoringResult]) -> Dict[str, Any]:
        """
        Get statistics for confidence scoring results.
        
        Args:
            results: List of scoring results
            
        Returns:
            Dictionary with confidence statistics
        """
        if not results:
            return {}
        
        stats = {
            'total_skills': len(results),
            'confidence_levels': {},
            'average_confidence': 0.0,
            'validation_stats': {},
            'factor_averages': {},
            'recommendation_stats': {}
        }
        
        # Confidence level distribution
        for result in results:
            level = result.confidence_level
            stats['confidence_levels'][level] = stats['confidence_levels'].get(level, 0) + 1
        
        # Average confidence
        stats['average_confidence'] = sum(r.final_confidence for r in results) / len(results)
        
        # Validation statistics
        valid_count = sum(1 for r in results if r.validation_result.is_valid)
        stats['validation_stats'] = {
            'valid_skills': valid_count,
            'invalid_skills': len(results) - valid_count,
            'validation_rate': valid_count / len(results)
        }
        
        # Factor averages
        if results:
            factors = results[0].confidence_factors
            for factor_name in factors.__dataclass_fields__:
                avg_value = sum(getattr(r.confidence_factors, factor_name) for r in results) / len(results)
                stats['factor_averages'][factor_name] = avg_value
        
        # Recommendation statistics
        for result in results:
            rec = result.recommendation
            stats['recommendation_stats'][rec] = stats['recommendation_stats'].get(rec, 0) + 1
        
        return stats
    
    def adjust_confidence_thresholds(self, new_thresholds: Dict[str, float]):
        """
        Adjust confidence thresholds.
        
        Args:
            new_thresholds: Dictionary with new threshold values
        """
        self.CONFIDENCE_THRESHOLDS.update(new_thresholds)
        logger.info(f"Updated confidence thresholds: {self.CONFIDENCE_THRESHOLDS}")
    
    def add_custom_validation_rule(self, rule_name: str, rule_config: Dict[str, Any]):
        """
        Add a custom validation rule.
        
        Args:
            rule_name: Name of the rule
            rule_config: Rule configuration
        """
        self.custom_validation_rules[rule_name] = rule_config
        logger.info(f"Added custom validation rule: {rule_name}")
    
    def export_scoring_results(self, results: List[ScoringResult], file_path: str):
        """
        Export scoring results to file.
        
        Args:
            results: List of scoring results
            file_path: Path to export file
        """
        import json
        
        export_data = []
        
        for result in results:
            export_data.append({
                'skill_name': result.skill_name,
                'original_confidence': result.original_confidence,
                'final_confidence': result.final_confidence,
                'confidence_level': result.confidence_level,
                'recommendation': result.recommendation,
                'confidence_factors': {
                    'extraction_method_score': result.confidence_factors.extraction_method_score,
                    'context_relevance_score': result.confidence_factors.context_relevance_score,
                    'taxonomy_match_score': result.confidence_factors.taxonomy_match_score,
                    'frequency_score': result.confidence_factors.frequency_score,
                    'position_score': result.confidence_factors.position_score,
                    'linguistic_score': result.confidence_factors.linguistic_score,
                    'pattern_score': result.confidence_factors.pattern_score,
                    'validation_score': result.confidence_factors.validation_score,
                    'total_score': result.confidence_factors.total_score()
                },
                'validation_result': {
                    'is_valid': result.validation_result.is_valid,
                    'validation_reasons': result.validation_result.validation_reasons,
                    'warning_reasons': result.validation_result.warning_reasons,
                    'error_reasons': result.validation_result.error_reasons,
                    'confidence_adjustment': result.validation_result.confidence_adjustment,
                    'validation_score': result.validation_result.validation_score
                },
                'timestamp': result.timestamp
            })
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Scoring results exported to {file_path}")
