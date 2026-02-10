"""
Resume Parser Module for Data Ingestion

Handles parsing of resumes from PDF, DOCX, and TXT formats while preserving
logical structure and section boundaries for downstream NLP processing.
"""

import os
import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import logging
from datetime import datetime

# Import parsing libraries
try:
    import PyPDF2
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class ParsedResume:
    """Data class for parsed resume content"""
    raw_text: str
    sections: Dict[str, str]
    metadata: Dict[str, Any]
    file_info: Dict[str, str]
    parsing_info: Dict[str, Any]
    
class ResumeParser:
    """
    Comprehensive resume parser supporting multiple formats with structure preservation.
    
    Features:
    - Multi-format support (PDF, DOCX, TXT)
    - Section detection and extraction
    - Metadata preservation
    - Layout handling (multi-column, multi-page)
    - Text cleaning and normalization
    - Error handling and recovery
    """
    
    # Common resume section patterns
    SECTION_PATTERNS = {
        'contact': [
            r'(?i)(contact|personal information|profile|about me)',
            r'(?i)(email|phone|address|linkedin|github)',
        ],
        'summary': [
            r'(?i)(summary|objective|profile|about|professional summary)',
        ],
        'experience': [
            r'(?i)(experience|work experience|employment|professional experience|career)',
            r'(?i)(work history|job history)',
        ],
        'education': [
            r'(?i)(education|academic|qualification|degree)',
            r'(?i)(university|college|school)',
        ],
        'skills': [
            r'(?i)(skills|technical skills|competencies|expertise)',
            r'(?i)(technologies|tools|programming languages)',
        ],
        'projects': [
            r'(?i)(projects|portfolio|work samples)',
        ],
        'certifications': [
            r'(?i)(certifications|certificates|credentials)',
        ],
        'languages': [
            r'(?i)(languages|language proficiency)',
        ]
    }
    
    # Text cleaning patterns
    CLEANING_PATTERNS = [
        (r'\s+', ' '),  # Multiple whitespace to single space
        (r'\n\s*\n', '\n\n'),  # Multiple newlines to double newline
        (r'[^\w\s\-\.,;:!?@#%&*()\/\+\=\[\]{}"\'`~]', ''),  # Special chars
        (r'Page\s+\d+\s+of\s+\d+', ''),  # Page numbers
        (r'\f', '\n'),  # Form feeds to newlines
    ]
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize resume parser with configuration.
        
        Args:
            config: Configuration dictionary for parsing options
        """
        self.config = config or {}
        self.preserve_layout = self.config.get('preserve_layout', True)
        self.extract_sections = self.config.get('extract_sections', True)
        self.clean_text = self.config.get('clean_text', True)
        
        # Check library availability
        if not PDF_AVAILABLE:
            logger.warning("PDF parsing libraries not available")
        if not DOCX_AVAILABLE:
            logger.warning("DOCX parsing library not available")
    
    def parse_resume(self, file_path: str, encoding: str = 'utf-8') -> ParsedResume:
        """
        Parse resume from file and extract structured content.
        
        Args:
            file_path: Path to the resume file
            encoding: File encoding for text files
            
        Returns:
            ParsedResume object with extracted content
        """
        file_path = Path(file_path)
        file_extension = file_path.suffix.lower()
        
        # Initialize result
        parsed_resume = ParsedResume(
            raw_text='',
            sections={},
            metadata={},
            file_info={
                'filename': file_path.name,
                'extension': file_extension,
                'size': file_path.stat().st_size,
                'parsed_at': datetime.now().isoformat()
            },
            parsing_info={
                'parser_version': '1.0.0',
                'success': False,
                'errors': [],
                'warnings': []
            }
        )
        
        try:
            # Parse based on file type
            if file_extension == '.pdf':
                raw_text, metadata = self._parse_pdf(file_path)
            elif file_extension == '.docx':
                raw_text, metadata = self._parse_docx(file_path)
            elif file_extension == '.txt':
                raw_text, metadata = self._parse_txt(file_path, encoding)
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")
            
            # Clean text if requested
            if self.clean_text and raw_text:
                raw_text = self._clean_text(raw_text)
            
            # Extract sections if requested
            sections = {}
            if self.extract_sections and raw_text:
                sections = self._extract_sections(raw_text)
            
            # Update result
            parsed_resume.raw_text = raw_text
            parsed_resume.sections = sections
            parsed_resume.metadata.update(metadata)
            parsed_resume.parsing_info['success'] = True
            
            logger.info(f"Successfully parsed resume: {file_path.name}")
            
        except Exception as e:
            error_msg = f"Failed to parse resume {file_path.name}: {str(e)}"
            parsed_resume.parsing_info['errors'].append(error_msg)
            logger.error(error_msg)
        
        return parsed_resume
    
    def _parse_pdf(self, file_path: Path) -> Tuple[str, Dict[str, Any]]:
        """
        Parse PDF resume using multiple libraries for best results.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        if not PDF_AVAILABLE:
            raise ImportError("PDF parsing libraries not available")
        
        text = ""
        metadata = {
            'format': 'PDF',
            'pages': 0,
            'has_tables': False,
            'has_images': False,
            'parsing_method': 'pdfplumber'
        }
        
        try:
            # Try pdfplumber first (better for tables and layout)
            with pdfplumber.open(file_path) as pdf:
                metadata['pages'] = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        # Extract text with layout preservation
                        page_text = page.extract_text()
                        if page_text:
                            text += f"\n\n--- Page {page_num} ---\n\n"
                            text += page_text
                        
                        # Check for tables
                        if page.extract_tables():
                            metadata['has_tables'] = True
                            # Extract table content
                            tables = page.extract_tables()
                            for table in tables:
                                table_text = self._format_table(table)
                                text += f"\n\n{table_text}\n"
                        
                        # Check for images
                        if page.images:
                            metadata['has_images'] = True
                            metadata['image_count'] = len(page.images)
                    
                    except Exception as e:
                        logger.warning(f"Error parsing PDF page {page_num}: {e}")
                        continue
        
        except Exception as e:
            logger.warning(f"pdfplumber failed, trying PyPDF2: {e}")
            
            # Fallback to PyPDF2
            try:
                with open(file_path, 'rb') as file:
                    reader = PyPDF2.PdfReader(file)
                    metadata['pages'] = len(reader.pages)
                    metadata['parsing_method'] = 'PyPDF2'
                    
                    for page_num, page in enumerate(reader.pages, 1):
                        try:
                            page_text = page.extract_text()
                            if page_text:
                                text += f"\n\n--- Page {page_num} ---\n\n"
                                text += page_text
                        except Exception as e:
                            logger.warning(f"Error parsing PDF page {page_num} with PyPDF2: {e}")
                            continue
            except Exception as e:
                raise Exception(f"All PDF parsing methods failed: {e}")
        
        return text.strip(), metadata
    
    def _parse_docx(self, file_path: Path) -> Tuple[str, Dict[str, Any]]:
        """
        Parse DOCX resume preserving formatting and structure.
        
        Args:
            file_path: Path to DOCX file
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx library not available")
        
        text = ""
        metadata = {
            'format': 'DOCX',
            'paragraphs': 0,
            'tables': 0,
            'has_tables': False,
            'parsing_method': 'python-docx'
        }
        
        try:
            doc = Document(file_path)
            
            # Process paragraphs
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text += paragraph.text + "\n"
                    metadata['paragraphs'] += 1
            
            # Process tables
            for table in doc.tables:
                metadata['tables'] += 1
                metadata['has_tables'] = True
                table_text = self._format_docx_table(table)
                text += f"\n{table_text}\n"
            
            # Extract document properties
            core_props = doc.core_properties
            if core_props:
                metadata.update({
                    'title': core_props.title or '',
                    'author': core_props.author or '',
                    'created': core_props.created.isoformat() if core_props.created else '',
                    'modified': core_props.modified.isoformat() if core_props.modified else ''
                })
        
        except Exception as e:
            raise Exception(f"DOCX parsing failed: {e}")
        
        return text.strip(), metadata
    
    def _parse_txt(self, file_path: Path, encoding: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse text resume with encoding detection and normalization.
        
        Args:
            file_path: Path to text file
            encoding: File encoding
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        text = ""
        metadata = {
            'format': 'TXT',
            'lines': 0,
            'encoding': encoding,
            'parsing_method': 'text'
        }
        
        try:
            # Try reading with specified encoding first
            try:
                with open(file_path, 'r', encoding=encoding) as file:
                    text = file.read()
            except UnicodeDecodeError:
                # Fallback to common encodings
                encodings_to_try = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
                for enc in encodings_to_try:
                    try:
                        with open(file_path, 'r', encoding=enc) as file:
                            text = file.read()
                        metadata['encoding'] = enc
                        break
                    except UnicodeDecodeError:
                        continue
                else:
                    raise Exception("Could not decode file with any supported encoding")
            
            # Count lines
            metadata['lines'] = len(text.splitlines())
            
        except Exception as e:
            raise Exception(f"Text file parsing failed: {e}")
        
        return text.strip(), metadata
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract and categorize resume sections using pattern matching.
        
        Args:
            text: Full resume text
            
        Returns:
            Dictionary of section_name -> section_content
        """
        sections = {}
        
        # Split text into lines for processing
        lines = text.split('\n')
        current_section = None
        current_content = []
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Check if this line matches any section pattern
            section_found = None
            for section_name, patterns in self.SECTION_PATTERNS.items():
                for pattern in patterns:
                    if re.match(pattern, line):
                        section_found = section_name
                        break
                if section_found:
                    break
            
            if section_found:
                # Save previous section if exists
                if current_section and current_content:
                    sections[current_section] = '\n'.join(current_content).strip()
                
                # Start new section
                current_section = section_found
                current_content = [line]
            elif current_section:
                current_content.append(line)
            else:
                # Content before first section - treat as general info
                if 'general' not in sections:
                    sections['general'] = []
                sections['general'].append(line)
        
        # Save last section
        if current_section and current_content:
            sections[current_section] = '\n'.join(current_content).strip()
        
        # Join general content
        if 'general' in sections:
            sections['general'] = '\n'.join(sections['general']).strip()
        
        return sections
    
    def _clean_text(self, text: str) -> str:
        """
        Clean and normalize extracted text.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        for pattern, replacement in self.CLEANING_PATTERNS:
            text = re.sub(pattern, replacement, text)
        
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
        
        return text.strip()
    
    def _format_table(self, table: List[List[str]]) -> str:
        """
        Format extracted table data into readable text.
        
        Args:
            table: Table data as list of rows
            
        Returns:
            Formatted table text
        """
        if not table:
            return ""
        
        formatted_text = "Table:\n"
        for row_num, row in enumerate(table):
            if row:
                # Clean and join row cells
                clean_row = [str(cell).strip() if cell else '' for cell in row]
                row_text = ' | '.join(clean_row)
                formatted_text += f"{row_text}\n"
        
        return formatted_text
    
    def _format_docx_table(self, table) -> str:
        """
        Format DOCX table into readable text.
        
        Args:
            table: python-docx table object
            
        Returns:
            Formatted table text
        """
        formatted_text = "Table:\n"
        
        for row in table.rows:
            row_cells = []
            for cell in row.cells:
                row_cells.append(cell.text.strip())
            row_text = ' | '.join(row_cells)
            formatted_text += f"{row_text}\n"
        
        return formatted_text
    
    def batch_parse_resumes(self, file_paths: List[str], 
                           encoding: str = 'utf-8') -> List[ParsedResume]:
        """
        Parse multiple resumes in batch.
        
        Args:
            file_paths: List of resume file paths
            encoding: Default encoding for text files
            
        Returns:
            List of ParsedResume objects
        """
        results = []
        
        for file_path in file_paths:
            try:
                parsed_resume = self.parse_resume(file_path, encoding)
                results.append(parsed_resume)
            except Exception as e:
                # Create error result
                error_resume = ParsedResume(
                    raw_text='',
                    sections={},
                    metadata={},
                    file_info={'filename': Path(file_path).name},
                    parsing_info={
                        'success': False,
                        'errors': [str(e)]
                    }
                )
                results.append(error_resume)
                logger.error(f"Failed to parse {file_path}: {e}")
        
        return results
