"""
Skill Extraction Module for Resume-Job Description Matching System

This module provides comprehensive skill extraction capabilities for resumes and job descriptions.
It combines rule-based and ML-based approaches to identify both technical and non-technical skills
with high precision and recall, supporting various linguistic forms and contexts.
"""

from .taxonomy import SkillTaxonomy, SkillCategory, SkillEntry
from .extractor import SkillExtractor, ExtractionResult
from .normalizer import SkillNormalizer, NormalizationResult
from .context_analyzer import SkillContextAnalyzer, ContextResult
from .confidence_scorer import ConfidenceScorer, ScoringResult
from .pipeline import SkillExtractionPipeline, PipelineResult
from .config import SkillExtractionConfig, ConfigManager

__version__ = "1.0.0"
__author__ = "SkillSync AI Team"

# Main exports for easy access
__all__ = [
    # Core classes
    'SkillExtractor',
    'SkillTaxonomy',
    'SkillNormalizer',
    'SkillContextAnalyzer',
    'ConfidenceScorer',
    'SkillExtractionPipeline',
    
    # Data classes
    'ExtractionResult',
    'SkillCategory',
    'SkillEntry',
    'NormalizationResult',
    'ContextResult',
    'ScoringResult',
    'PipelineResult',
    
    # Configuration
    'SkillExtractionConfig',
    'ConfigManager',
]

# Module description
MODULE_DESCRIPTION = """
Skill Extraction Module for Resume-Job Description Matching System

Features:
- Hybrid rule-based and ML-based skill extraction
- Comprehensive skill taxonomy with 1000+ skills
- Multi-word skill expression detection
- Skill normalization and canonicalization
- Context-aware skill relevance analysis
- Confidence scoring and validation
- Skill co-occurrence pattern detection
- Domain-specific skill handling
- High precision and recall extraction
- Scalable for large document volumes
- Traceability to original text spans
- Integration-ready for embedding and scoring stages

Supported Document Types:
- Resumes (all sections)
- Job descriptions (requirements, responsibilities, qualifications)
- Technical specifications
- Professional profiles

Skill Categories:
- Technical Skills (Programming, Tools, Technologies)
- Soft Skills (Communication, Leadership, Problem-solving)
- Domain Skills (Industry-specific, Role-specific)
- Certifications (Professional, Technical)
- Languages (Programming, Spoken)
- Tools & Platforms (Software, Hardware, Cloud)
"""

# Quick start example
QUICK_START_EXAMPLE = '''
from src.skill_extraction import SkillExtractionPipeline

# Initialize pipeline
pipeline = SkillExtractionPipeline()

# Extract skills from resume
resume_result = pipeline.extract_skills(resume_text, document_type='resume')

# Extract skills from job description
jd_result = pipeline.extract_skills(jd_text, document_type='job_description')

# Get extracted skills with confidence scores
skills = resume_result.extracted_skills
for skill in skills:
    print(f"Skill: {skill.name}")
    print(f"Category: {skill.category}")
    print(f"Confidence: {skill.confidence:.2f}")
    print(f"Context: {skill.context}")
    print("---")
'''

logger = logging.getLogger(__name__)
logger.info(f"Skill Extraction Module v{__version__} initialized")
