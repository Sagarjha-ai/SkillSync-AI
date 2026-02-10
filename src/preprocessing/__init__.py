"""
Text Preprocessing Module for Resume-Job Description Matching System

This module handles comprehensive text preprocessing for resumes and job descriptions,
providing clean, semantically rich text optimized for downstream NLP processing.

Features:
- Text normalization and cleaning
- Domain-aware stopword handling
- Linguistic processing (lemmatization, tokenization)
- Section and sentence segmentation
- Numerical expression normalization
- Abbreviation and acronym expansion
- PII detection and cleaning
- Configurable preprocessing pipelines
- Comprehensive logging and traceability
"""

from .text_cleaner import TextCleaner
from .stopwords import StopwordHandler
from .lemmatizer import TextLemmatizer
from .segmentation import TextSegmenter
from .normalizer import TextNormalizer
from .pii_detector import PIIDetector
from .pipeline import PreprocessingPipeline
from .config import PreprocessingConfig

__version__ = "1.0.0"
__author__ = "Resume Matching System Team"

__all__ = [
    "TextCleaner",
    "StopwordHandler", 
    "TextLemmatizer",
    "TextSegmenter",
    "TextNormalizer",
    "PIIDetector",
    "PreprocessingPipeline",
    "PreprocessingConfig"
]
