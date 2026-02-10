"""
File Validation Module for Data Ingestion

Handles file type validation, size limits, encoding detection, and security checks
for resumes and job descriptions before processing.
"""

import os
import hashlib
import magic
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class ValidationResult:
    """Data class for validation results"""
    is_valid: bool
    file_type: str
    file_size: int
    encoding: Optional[str] = None
    checksum: Optional[str] = None
    errors: List[str] = None
    warnings: List[str] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []

class FileValidator:
    """
    Comprehensive file validator for resumes and job descriptions.
    
    Features:
    - File type validation (PDF, DOCX, TXT)
    - File size limits
    - Encoding detection and normalization
    - Security checks (malicious content detection)
    - Checksum generation for duplicate detection
    """
    
    # Supported file types and their MIME types
    SUPPORTED_TYPES = {
        'pdf': ['application/pdf'],
        'docx': ['application/vnd.openxmlformats-officedocument.wordprocessingml.document'],
        'txt': ['text/plain', 'application/x-tex', 'text/x-log']
    }
    
    # Maximum file sizes (in bytes)
    MAX_FILE_SIZES = {
        'resume': 10 * 1024 * 1024,  # 10MB
        'job_description': 5 * 1024 * 1024,  # 5MB
        'batch': 50 * 1024 * 1024  # 50MB for batch uploads
    }
    
    # Maximum pages for PDF files
    MAX_PAGES = 20
    
    # Dangerous file extensions to block
    BLOCKED_EXTENSIONS = {
        '.exe', '.bat', '.cmd', '.com', '.pif', '.scr', '.vbs', '.js', 
        '.jar', '.app', '.deb', '.pkg', '.dmg', '.rpm', '.msi'
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize file validator with configuration.
        
        Args:
            config: Configuration dictionary with custom limits and rules
        """
        self.config = config or {}
        self.max_file_sizes = self.config.get('max_file_sizes', self.MAX_FILE_SIZES)
        self.max_pages = self.config.get('max_pages', self.MAX_PAGES)
        self.blocked_extensions = self.config.get('blocked_extensions', self.BLOCKED_EXTENSIONS)
        
        # Initialize python-magic for MIME type detection
        try:
            self.magic_detector = magic.Magic(mime=True)
        except Exception as e:
            logger.warning(f"Failed to initialize python-magic: {e}")
            self.magic_detector = None
    
    def validate_file(self, file_path: Union[str, Path], 
                     document_type: str = 'resume') -> ValidationResult:
        """
        Validate a single file for ingestion.
        
        Args:
            file_path: Path to the file to validate
            document_type: Type of document ('resume', 'job_description', 'batch')
            
        Returns:
            ValidationResult with validation details
        """
        file_path = Path(file_path)
        result = ValidationResult(
            is_valid=False,
            file_type='',
            file_size=0
        )
        
        try:
            # Check if file exists
            if not file_path.exists():
                result.errors.append(f"File does not exist: {file_path}")
                return result
            
            # Check file extension
            if file_path.suffix.lower() in self.blocked_extensions:
                result.errors.append(f"Blocked file extension: {file_path.suffix}")
                return result
            
            # Get file size
            file_size = file_path.stat().st_size
            result.file_size = file_size
            
            # Check file size limits
            max_size = self.max_file_sizes.get(document_type, self.max_file_sizes['resume'])
            if file_size > max_size:
                result.errors.append(
                    f"File size {file_size} bytes exceeds maximum {max_size} bytes for {document_type}"
                )
                return result
            
            # Detect file type
            file_type, mime_type = self._detect_file_type(file_path)
            result.file_type = file_type
            
            if not file_type:
                result.errors.append(f"Unsupported file type: {file_path.suffix}")
                return result
            
            # Detect encoding for text files
            if file_type == 'txt':
                encoding = self._detect_encoding(file_path)
                result.encoding = encoding
                if not encoding:
                    result.warnings.append("Could not detect file encoding, assuming UTF-8")
                    result.encoding = 'utf-8'
            
            # Generate checksum for duplicate detection
            checksum = self._generate_checksum(file_path)
            result.checksum = checksum
            
            # Additional security checks
            security_issues = self._security_scan(file_path, file_type)
            if security_issues:
                result.errors.extend(security_issues)
                return result
            
            # Check PDF page limits
            if file_type == 'pdf':
                page_count = self._get_pdf_page_count(file_path)
                if page_count > self.max_pages:
                    result.errors.append(
                        f"PDF has {page_count} pages, maximum allowed is {self.max_pages}"
                    )
                    return result
                result.warnings.append(f"PDF has {page_count} pages")
            
            result.is_valid = True
            logger.info(f"File validation successful: {file_path.name}")
            
        except Exception as e:
            result.errors.append(f"Validation error: {str(e)}")
            logger.error(f"File validation failed for {file_path}: {e}")
        
        return result
    
    def _detect_file_type(self, file_path: Path) -> Tuple[str, str]:
        """
        Detect file type using extension and MIME type.
        
        Args:
            file_path: Path to the file
            
        Returns:
            Tuple of (file_type, mime_type)
        """
        extension = file_path.suffix.lower()
        
        # Check by extension first
        for file_type, mime_types in self.SUPPORTED_TYPES.items():
            if extension == f'.{file_type}':
                if self.magic_detector:
                    try:
                        mime_type = self.magic_detector.detect_from_file(str(file_path))
                        if mime_type in mime_types:
                            return file_type, mime_type
                    except Exception:
                        pass
                return file_type, mime_types[0]
        
        # Try MIME type detection if extension fails
        if self.magic_detector:
            try:
                mime_type = self.magic_detector.detect_from_file(str(file_path))
                for file_type, mime_types in self.SUPPORTED_TYPES.items():
                    if mime_type in mime_types:
                        return file_type, mime_type
            except Exception:
                pass
        
        return '', ''
    
    def _detect_encoding(self, file_path: Path) -> Optional[str]:
        """
        Detect file encoding for text files.
        
        Args:
            file_path: Path to the text file
            
        Returns:
            Detected encoding or None
        """
        try:
            import chardet
            with open(file_path, 'rb') as f:
                raw_data = f.read(10000)  # Read first 10KB for detection
                result = chardet.detect(raw_data)
                return result.get('encoding')
        except ImportError:
            logger.warning("chardet not available, using default encoding")
            return 'utf-8'
        except Exception as e:
            logger.error(f"Encoding detection failed: {e}")
            return None
    
    def _generate_checksum(self, file_path: Path) -> str:
        """
        Generate SHA-256 checksum for duplicate detection.
        
        Args:
            file_path: Path to the file
            
        Returns:
            SHA-256 checksum string
        """
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"Checksum generation failed: {e}")
            return ''
    
    def _security_scan(self, file_path: Path, file_type: str) -> List[str]:
        """
        Perform security scans on the file.
        
        Args:
            file_path: Path to the file
            file_type: Type of file being scanned
            
        Returns:
            List of security issues found
        """
        issues = []
        
        try:
            # Scan for malicious content in text files
            if file_type == 'txt':
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read()
                    
                # Check for suspicious patterns
                suspicious_patterns = [
                    '<script', 'javascript:', 'vbscript:', 'onload=', 'onerror=',
                    'eval(', 'exec(', 'system(', 'shell_exec(', 'base64_decode('
                ]
                
                for pattern in suspicious_patterns:
                    if pattern.lower() in content.lower():
                        issues.append(f"Suspicious content detected: {pattern}")
            
            # Check for password protection in PDF
            elif file_type == 'pdf':
                try:
                    import PyPDF2
                    with open(file_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        if reader.is_encrypted:
                            issues.append("Password-protected PDF files are not supported")
                except ImportError:
                    logger.warning("PyPDF2 not available for PDF password check")
                except Exception as e:
                    logger.warning(f"PDF security check failed: {e}")
            
            # Check for macro content in DOCX
            elif file_type == 'docx':
                try:
                    import zipfile
                    with zipfile.ZipFile(file_path, 'r') as docx:
                        if 'word/vbaProject.bin' in docx.namelist():
                            issues.append("DOCX files with macros are not supported")
                except Exception as e:
                    logger.warning(f"DOCX security check failed: {e}")
        
        except Exception as e:
            logger.error(f"Security scan failed: {e}")
            issues.append("Security scan failed")
        
        return issues
    
    def _get_pdf_page_count(self, file_path: Path) -> int:
        """
        Get page count for PDF files.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Number of pages in the PDF
        """
        try:
            import PyPDF2
            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                return len(reader.pages)
        except ImportError:
            logger.warning("PyPDF2 not available for page counting")
            return 1  # Assume 1 page if we can't check
        except Exception as e:
            logger.error(f"PDF page count failed: {e}")
            return 1
    
    def validate_batch_files(self, file_paths: List[Union[str, Path]], 
                           document_type: str = 'resume') -> List[ValidationResult]:
        """
        Validate multiple files in a batch.
        
        Args:
            file_paths: List of file paths to validate
            document_type: Type of documents being validated
            
        Returns:
            List of ValidationResult objects
        """
        results = []
        
        for file_path in file_paths:
            result = self.validate_file(file_path, document_type)
            results.append(result)
        
        # Check total batch size
        total_size = sum(r.file_size for r in results if r.is_valid)
        max_batch_size = self.max_file_sizes.get('batch', self.max_file_sizes['resume'] * 5)
        
        if total_size > max_batch_size:
            for result in results:
                if result.is_valid:
                    result.errors.append("Batch size limit exceeded")
                    result.is_valid = False
        
        return results
