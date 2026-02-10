"""
Metadata Extractor Module for Data Ingestion

Handles extraction, storage, and management of metadata for resumes and job descriptions.
Captures file information, document properties, and processing metadata.
"""

import os
import json
import hashlib
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
from datetime import datetime
import mimetypes

# Database imports
try:
    import sqlite3
    import psycopg2
    from psycopg2.extras import RealDictCursor
    DB_AVAILABLE = True
except ImportError:
    DB_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class DocumentMetadata:
    """Data class for document metadata"""
    document_id: str
    document_type: str  # 'resume' or 'job_description'
    file_name: str
    file_path: str
    file_size: int
    file_format: str
    mime_type: str
    checksum: str
    encoding: Optional[str] = None
    created_at: str = None
    updated_at: str = None
    processed_at: str = None
    processing_status: str = 'pending'  # pending, processing, completed, failed
    processing_errors: List[str] = None
    processing_warnings: List[str] = None
    
    # Document-specific metadata
    page_count: Optional[int] = None
    word_count: Optional[int] = None
    character_count: Optional[int] = None
    has_tables: Optional[bool] = None
    has_images: Optional[bool] = None
    
    # Source information
    source_type: str = 'file'  # file, database, api, text
    source_id: Optional[str] = None
    
    # Additional metadata
    custom_metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now().isoformat()
        if self.updated_at is None:
            self.updated_at = datetime.now().isoformat()
        if self.processing_errors is None:
            self.processing_errors = []
        if self.processing_warnings is None:
            self.processing_warnings = []
        if self.custom_metadata is None:
            self.custom_metadata = {}

@dataclass
class ProcessingMetadata:
    """Data class for processing metadata"""
    processing_id: str
    document_id: str
    processing_stage: str  # validation, parsing, extraction, cleaning
    started_at: str
    completed_at: Optional[str] = None
    status: str = 'running'  # running, completed, failed
    processing_time: Optional[float] = None  # in seconds
    errors: List[str] = None
    warnings: List[str] = None
    metrics: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.errors is None:
            self.errors = []
        if self.warnings is None:
            self.warnings = []
        if self.metrics is None:
            self.metrics = {}

class MetadataExtractor:
    """
    Comprehensive metadata extractor and manager for documents.
    
    Features:
    - File metadata extraction
    - Processing metadata tracking
    - Database storage and retrieval
    - Metadata indexing and search
    - Duplicate detection
    - Custom metadata support
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize metadata extractor with configuration.
        
        Args:
            config: Configuration dictionary for metadata storage
        """
        self.config = config or {}
        self.storage_type = self.config.get('storage_type', 'file')  # file, database
        self.metadata_dir = Path(self.config.get('metadata_dir', 'data/metadata'))
        
        # Create metadata directory if it doesn't exist
        if self.storage_type == 'file':
            self.metadata_dir.mkdir(parents=True, exist_ok=True)
        
        # Database configuration
        self.db_config = self.config.get('database', {})
        
        # Initialize database if needed
        if self.storage_type == 'database':
            self._init_database()
    
    def extract_file_metadata(self, file_path: Union[str, Path], 
                            document_type: str = 'resume',
                            custom_metadata: Optional[Dict] = None) -> DocumentMetadata:
        """
        Extract comprehensive metadata from a file.
        
        Args:
            file_path: Path to the file
            document_type: Type of document ('resume' or 'job_description')
            custom_metadata: Additional custom metadata
            
        Returns:
            DocumentMetadata object with extracted information
        """
        file_path = Path(file_path)
        
        # Generate document ID
        document_id = self._generate_document_id(file_path, document_type)
        
        # Get basic file information
        file_stat = file_path.stat()
        file_size = file_stat.st_size
        file_format = file_path.suffix.lower()
        
        # Detect MIME type
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if not mime_type:
            mime_type = 'application/octet-stream'
        
        # Generate checksum
        checksum = self._generate_checksum(file_path)
        
        # Create metadata object
        metadata = DocumentMetadata(
            document_id=document_id,
            document_type=document_type,
            file_name=file_path.name,
            file_path=str(file_path.absolute()),
            file_size=file_size,
            file_format=file_format,
            mime_type=mime_type,
            checksum=checksum,
            custom_metadata=custom_metadata or {}
        )
        
        # Extract additional metadata based on file type
        additional_metadata = self._extract_format_specific_metadata(file_path, file_format)
        metadata.page_count = additional_metadata.get('page_count')
        metadata.has_tables = additional_metadata.get('has_tables')
        metadata.has_images = additional_metadata.get('has_images')
        
        # Add file timestamps
        metadata.custom_metadata.update({
            'file_created': datetime.fromtimestamp(file_stat.st_ctime).isoformat(),
            'file_modified': datetime.fromtimestamp(file_stat.st_mtime).isoformat(),
            'file_accessed': datetime.fromtimestamp(file_stat.st_atime).isoformat()
        })
        
        return metadata
    
    def extract_processing_metadata(self, document_id: str, 
                                   processing_stage: str,
                                   metrics: Optional[Dict] = None) -> ProcessingMetadata:
        """
        Create processing metadata for a document.
        
        Args:
            document_id: Document ID being processed
            processing_stage: Current processing stage
            metrics: Processing metrics
            
        Returns:
            ProcessingMetadata object
        """
        processing_id = self._generate_processing_id(document_id, processing_stage)
        
        metadata = ProcessingMetadata(
            processing_id=processing_id,
            document_id=document_id,
            processing_stage=processing_stage,
            started_at=datetime.now().isoformat(),
            metrics=metrics or {}
        )
        
        return metadata
    
    def save_metadata(self, metadata: Union[DocumentMetadata, ProcessingMetadata]) -> bool:
        """
        Save metadata to storage.
        
        Args:
            metadata: Metadata object to save
            
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.storage_type == 'file':
                return self._save_to_file(metadata)
            elif self.storage_type == 'database':
                return self._save_to_database(metadata)
            else:
                logger.error(f"Unsupported storage type: {self.storage_type}")
                return False
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")
            return False
    
    def load_metadata(self, document_id: str, 
                     metadata_type: str = 'document') -> Optional[Union[DocumentMetadata, ProcessingMetadata]]:
        """
        Load metadata from storage.
        
        Args:
            document_id: Document ID
            metadata_type: Type of metadata ('document' or 'processing')
            
        Returns:
            Metadata object or None if not found
        """
        try:
            if self.storage_type == 'file':
                return self._load_from_file(document_id, metadata_type)
            elif self.storage_type == 'database':
                return self._load_from_database(document_id, metadata_type)
            else:
                logger.error(f"Unsupported storage type: {self.storage_type}")
                return None
        except Exception as e:
            logger.error(f"Failed to load metadata: {e}")
            return None
    
    def search_metadata(self, criteria: Dict[str, Any], 
                       metadata_type: str = 'document') -> List[Union[DocumentMetadata, ProcessingMetadata]]:
        """
        Search metadata based on criteria.
        
        Args:
            criteria: Search criteria dictionary
            metadata_type: Type of metadata to search
            
        Returns:
            List of matching metadata objects
        """
        try:
            if self.storage_type == 'file':
                return self._search_files(criteria, metadata_type)
            elif self.storage_type == 'database':
                return self._search_database(criteria, metadata_type)
            else:
                logger.error(f"Unsupported storage type: {self.storage_type}")
                return []
        except Exception as e:
            logger.error(f"Failed to search metadata: {e}")
            return []
    
    def check_duplicate(self, checksum: str, 
                       document_type: str = 'resume') -> Optional[DocumentMetadata]:
        """
        Check for duplicate documents by checksum.
        
        Args:
            checksum: Document checksum
            document_type: Type of document
            
        Returns:
            Existing metadata if duplicate found, None otherwise
        """
        criteria = {
            'checksum': checksum,
            'document_type': document_type
        }
        
        results = self.search_metadata(criteria)
        return results[0] if results else None
    
    def update_processing_status(self, document_id: str, 
                                status: str,
                                errors: Optional[List[str]] = None,
                                warnings: Optional[List[str]] = None) -> bool:
        """
        Update processing status of a document.
        
        Args:
            document_id: Document ID
            status: New processing status
            errors: Processing errors to add
            warnings: Processing warnings to add
            
        Returns:
            True if successful, False otherwise
        """
        try:
            metadata = self.load_metadata(document_id, 'document')
            if not metadata:
                logger.error(f"Document metadata not found: {document_id}")
                return False
            
            metadata.processing_status = status
            metadata.updated_at = datetime.now().isoformat()
            
            if errors:
                metadata.processing_errors.extend(errors)
            if warnings:
                metadata.processing_warnings.extend(warnings)
            
            return self.save_metadata(metadata)
        except Exception as e:
            logger.error(f"Failed to update processing status: {e}")
            return False
    
    def _generate_document_id(self, file_path: Path, document_type: str) -> str:
        """Generate unique document ID."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = file_path.stem
        return f"{document_type}_{filename}_{timestamp}"
    
    def _generate_processing_id(self, document_id: str, processing_stage: str) -> str:
        """Generate unique processing ID."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        return f"{document_id}_{processing_stage}_{timestamp}"
    
    def _generate_checksum(self, file_path: Path) -> str:
        """Generate SHA-256 checksum for file."""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, 'rb') as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(chunk)
            return sha256_hash.hexdigest()
        except Exception as e:
            logger.error(f"Checksum generation failed: {e}")
            return ''
    
    def _extract_format_specific_metadata(self, file_path: Path, 
                                        file_format: str) -> Dict[str, Any]:
        """Extract metadata specific to file format."""
        metadata = {}
        
        try:
            if file_format == '.pdf':
                metadata.update(self._extract_pdf_metadata(file_path))
            elif file_format == '.docx':
                metadata.update(self._extract_docx_metadata(file_path))
            elif file_format == '.txt':
                metadata.update(self._extract_txt_metadata(file_path))
        except Exception as e:
            logger.warning(f"Failed to extract format-specific metadata: {e}")
        
        return metadata
    
    def _extract_pdf_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract PDF-specific metadata."""
        metadata = {}
        
        try:
            import PyPDF2
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                metadata['page_count'] = len(reader.pages)
                
                # Extract PDF info
                if reader.metadata:
                    metadata.update({
                        'title': reader.metadata.get('/Title', ''),
                        'author': reader.metadata.get('/Author', ''),
                        'subject': reader.metadata.get('/Subject', ''),
                        'creator': reader.metadata.get('/Creator', ''),
                        'producer': reader.metadata.get('/Producer', ''),
                        'creation_date': reader.metadata.get('/CreationDate', ''),
                        'modification_date': reader.metadata.get('/ModDate', '')
                    })
        except ImportError:
            logger.warning("PyPDF2 not available for PDF metadata extraction")
        except Exception as e:
            logger.warning(f"PDF metadata extraction failed: {e}")
        
        return metadata
    
    def _extract_docx_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract DOCX-specific metadata."""
        metadata = {}
        
        try:
            from docx import Document
            doc = Document(file_path)
            
            # Count paragraphs and tables
            metadata['paragraph_count'] = len(doc.paragraphs)
            metadata['table_count'] = len(doc.tables)
            metadata['has_tables'] = len(doc.tables) > 0
            
            # Extract document properties
            core_props = doc.core_properties
            if core_props:
                metadata.update({
                    'title': core_props.title or '',
                    'author': core_props.author or '',
                    'subject': core_props.subject or '',
                    'keywords': core_props.keywords or '',
                    'comments': core_props.comments or '',
                    'category': core_props.category or '',
                    'created': core_props.created.isoformat() if core_props.created else '',
                    'modified': core_props.modified.isoformat() if core_props.modified else '',
                    'last_modified_by': core_props.last_modified_by or '',
                    'revision': core_props.revision or 0
                })
        except ImportError:
            logger.warning("python-docx not available for DOCX metadata extraction")
        except Exception as e:
            logger.warning(f"DOCX metadata extraction failed: {e}")
        
        return metadata
    
    def _extract_txt_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract text file-specific metadata."""
        metadata = {}
        
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
                content = file.read()
                metadata['character_count'] = len(content)
                metadata['word_count'] = len(content.split())
                metadata['line_count'] = len(content.splitlines())
        except Exception as e:
            logger.warning(f"Text metadata extraction failed: {e}")
        
        return metadata
    
    def _save_to_file(self, metadata: Union[DocumentMetadata, ProcessingMetadata]) -> bool:
        """Save metadata to file storage."""
        try:
            if isinstance(metadata, DocumentMetadata):
                filename = f"{metadata.document_id}_document.json"
            else:
                filename = f"{metadata.document_id}_processing.json"
            
            file_path = self.metadata_dir / filename
            
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(asdict(metadata), f, indent=2, ensure_ascii=False)
            
            return True
        except Exception as e:
            logger.error(f"Failed to save metadata to file: {e}")
            return False
    
    def _load_from_file(self, document_id: str, 
                       metadata_type: str) -> Optional[Union[DocumentMetadata, ProcessingMetadata]]:
        """Load metadata from file storage."""
        try:
            if metadata_type == 'document':
                filename = f"{document_id}_document.json"
                file_path = self.metadata_dir / filename
                
                if not file_path.exists():
                    return None
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                return DocumentMetadata(**data)
            
            elif metadata_type == 'processing':
                # Find the most recent processing metadata
                pattern = f"{document_id}_*_processing.json"
                matching_files = list(self.metadata_dir.glob(pattern))
                
                if not matching_files:
                    return None
                
                # Sort by modification time to get the most recent
                latest_file = max(matching_files, key=lambda f: f.stat().st_mtime)
                
                with open(latest_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                return ProcessingMetadata(**data)
        
        except Exception as e:
            logger.error(f"Failed to load metadata from file: {e}")
            return None
    
    def _search_files(self, criteria: Dict[str, Any], 
                     metadata_type: str) -> List[Union[DocumentMetadata, ProcessingMetadata]]:
        """Search metadata in file storage."""
        results = []
        
        try:
            if metadata_type == 'document':
                pattern = "*_document.json"
            else:
                pattern = "*_processing.json"
            
            for file_path in self.metadata_dir.glob(pattern):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    
                    # Check if metadata matches criteria
                    if self._matches_criteria(data, criteria):
                        if metadata_type == 'document':
                            results.append(DocumentMetadata(**data))
                        else:
                            results.append(ProcessingMetadata(**data))
                
                except Exception as e:
                    logger.warning(f"Failed to process metadata file {file_path}: {e}")
                    continue
        
        except Exception as e:
            logger.error(f"File search failed: {e}")
        
        return results
    
    def _matches_criteria(self, data: Dict[str, Any], criteria: Dict[str, Any]) -> bool:
        """Check if metadata matches search criteria."""
        for key, value in criteria.items():
            if key not in data:
                return False
            
            if isinstance(value, str):
                # Case-insensitive string matching
                if value.lower() not in str(data[key]).lower():
                    return False
            elif data[key] != value:
                return False
        
        return True
    
    def _init_database(self):
        """Initialize database tables for metadata storage."""
        if not DB_AVAILABLE:
            logger.error("Database libraries not available")
            return
        
        # Implementation would depend on specific database requirements
        # This is a placeholder for database initialization
        logger.info("Database initialization not implemented yet")
    
    def _save_to_database(self, metadata: Union[DocumentMetadata, ProcessingMetadata]) -> bool:
        """Save metadata to database storage."""
        # Placeholder for database implementation
        logger.warning("Database storage not implemented yet")
        return False
    
    def _load_from_database(self, document_id: str, 
                           metadata_type: str) -> Optional[Union[DocumentMetadata, ProcessingMetadata]]:
        """Load metadata from database storage."""
        # Placeholder for database implementation
        logger.warning("Database storage not implemented yet")
        return None
    
    def _search_database(self, criteria: Dict[str, Any], 
                        metadata_type: str) -> List[Union[DocumentMetadata, ProcessingMetadata]]:
        """Search metadata in database storage."""
        # Placeholder for database implementation
        logger.warning("Database storage not implemented yet")
        return []
