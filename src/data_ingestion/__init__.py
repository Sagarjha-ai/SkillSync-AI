"""
Data Ingestion Module for Resume-Job Description Matching System

This module handles the ingestion of resumes and job descriptions from various sources
and formats, providing clean, validated text data for downstream NLP processing.

Supported Formats:
- Resumes: PDF, DOCX, TXT
- Job Descriptions: Text, PDF, Database records

Features:
- File validation (type, size, encoding)
- Multi-format parsing with structure preservation
- Metadata extraction and storage
- Batch processing support
- Duplicate detection
- Security sanitization
- Comprehensive logging
"""

from .validators import FileValidator, ValidationResult
from .resume_parser import ResumeParser
from .jd_parser import JobDescriptionParser
from .batch_processor import BatchProcessor
from .metadata_extractor import MetadataExtractor

__version__ = "1.0.0"
__author__ = "Resume Matching System Team"

__all__ = [
    "FileValidator",
    "ValidationResult", 
    "ResumeParser",
    "JobDescriptionParser",
    "BatchProcessor",
    "MetadataExtractor"
]
