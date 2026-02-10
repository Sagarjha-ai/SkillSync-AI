"""
Job Description Parser Module for Data Ingestion

Handles parsing of job descriptions from text, PDF files, and database records
with structure preservation and metadata extraction.
"""

import re
import json
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
from pathlib import Path
import logging
from datetime import datetime

# Database imports
try:
    import sqlite3
    import psycopg2
    from psycopg2.extras import RealDictCursor
    DB_AVAILABLE = True
except ImportError:
    DB_AVAILABLE = False

# PDF parsing imports
try:
    import PyPDF2
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class ParsedJobDescription:
    """Data class for parsed job description content"""
    raw_text: str
    sections: Dict[str, str]
    metadata: Dict[str, Any]
    source_info: Dict[str, str]
    parsing_info: Dict[str, Any]

@dataclass
class JDSource:
    """Data class for job description source information"""
    source_type: str  # 'file', 'database', 'api', 'text'
    source_path: str
    source_id: Optional[str] = None
    database_config: Optional[Dict] = None

class JobDescriptionParser:
    """
    Comprehensive job description parser supporting multiple input sources.
    
    Features:
    - Multiple input formats (text, PDF, database)
    - Section detection and extraction
    - Metadata preservation
    - Database connectivity
    - API integration support
    - Text cleaning and normalization
    """
    
    # Common JD section patterns
    SECTION_PATTERNS = {
        'job_title': [
            r'(?i)(job title|position|role)',
            r'(?i)(title:|position:|role:)',
        ],
        'company_info': [
            r'(?i)(company|organization|about us)',
            r'(?i)(company:|organization:)',
        ],
        'job_summary': [
            r'(?i)(summary|overview|introduction)',
            r'(?i)(about the role|position summary)',
        ],
        'responsibilities': [
            r'(?i)(responsibilities|duties|what you\'ll do)',
            r'(?i)(key responsibilities|day-to-day)',
        ],
        'requirements': [
            r'(?i)(requirements|qualifications|what we\'re looking for)',
            r'(?i)(must have|required skills)',
        ],
        'skills': [
            r'(?i)(skills|technical skills|technologies)',
            r'(?i)(required skills|skill requirements)',
        ],
        'experience': [
            r'(?i)(experience|work experience|professional experience)',
            r'(?i)(years of experience|experience level)',
        ],
        'education': [
            r'(?i)(education|educational requirements|degree)',
            r'(?i)(qualification|academic requirements)',
        ],
        'benefits': [
            r'(?i)(benefits|perks|what we offer)',
            r'(?i)(compensation|salary|pay)',
        ],
        'location': [
            r'(?i)(location|work location|where)',
            r'(?i)(remote|onsite|hybrid)',
        ]
    }
    
    # Text cleaning patterns
    CLEANING_PATTERNS = [
        (r'\s+', ' '),  # Multiple whitespace to single space
        (r'\n\s*\n', '\n\n'),  # Multiple newlines to double newline
        (r'[^\w\s\-\.,;:!?@#%&*()\/\+\=\[\]{}"\'`~\$]', ''),  # Special chars
        (r'Page\s+\d+\s+of\s+\d+', ''),  # Page numbers
        (r'\f', '\n'),  # Form feeds to newlines
        (r'https?://[^\s]+', '[URL]'),  # URLs to placeholder
        (r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[EMAIL]'),  # Emails
    ]
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize job description parser with configuration.
        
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
        if not DB_AVAILABLE:
            logger.warning("Database libraries not available")
    
    def parse_job_description(self, source: JDSource, 
                            encoding: str = 'utf-8') -> ParsedJobDescription:
        """
        Parse job description from various sources.
        
        Args:
            source: JDSource object containing source information
            encoding: File encoding for text files
            
        Returns:
            ParsedJobDescription object with extracted content
        """
        # Initialize result
        parsed_jd = ParsedJobDescription(
            raw_text='',
            sections={},
            metadata={},
            source_info={
                'source_type': source.source_type,
                'source_path': source.source_path,
                'source_id': source.source_id,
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
            # Parse based on source type
            if source.source_type == 'file':
                raw_text, metadata = self._parse_from_file(source.source_path, encoding)
            elif source.source_type == 'database':
                raw_text, metadata = self._parse_from_database(
                    source.source_id, source.database_config
                )
            elif source.source_type == 'text':
                raw_text, metadata = self._parse_from_text(source.source_path)
            else:
                raise ValueError(f"Unsupported source type: {source.source_type}")
            
            # Clean text if requested
            if self.clean_text and raw_text:
                raw_text = self._clean_text(raw_text)
            
            # Extract sections if requested
            sections = {}
            if self.extract_sections and raw_text:
                sections = self._extract_sections(raw_text)
            
            # Update result
            parsed_jd.raw_text = raw_text
            parsed_jd.sections = sections
            parsed_jd.metadata.update(metadata)
            parsed_jd.parsing_info['success'] = True
            
            logger.info(f"Successfully parsed job description from {source.source_type}")
            
        except Exception as e:
            error_msg = f"Failed to parse job description: {str(e)}"
            parsed_jd.parsing_info['errors'].append(error_msg)
            logger.error(error_msg)
        
        return parsed_jd
    
    def _parse_from_file(self, file_path: str, encoding: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse job description from file (PDF or TXT).
        
        Args:
            file_path: Path to the job description file
            encoding: File encoding
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        file_path = Path(file_path)
        file_extension = file_path.suffix.lower()
        
        metadata = {
            'format': file_extension.upper(),
            'filename': file_path.name,
            'size': file_path.stat().st_size,
            'parsing_method': 'file'
        }
        
        if file_extension == '.pdf':
            text, pdf_metadata = self._parse_pdf_file(file_path)
            metadata.update(pdf_metadata)
        elif file_extension == '.txt':
            text, txt_metadata = self._parse_txt_file(file_path, encoding)
            metadata.update(txt_metadata)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
        
        return text, metadata
    
    def _parse_pdf_file(self, file_path: Path) -> Tuple[str, Dict[str, Any]]:
        """
        Parse PDF job description.
        
        Args:
            file_path: Path to PDF file
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        if not PDF_AVAILABLE:
            raise ImportError("PDF parsing libraries not available")
        
        text = ""
        metadata = {
            'pages': 0,
            'has_tables': False,
            'parsing_method': 'pdfplumber'
        }
        
        try:
            # Try pdfplumber first
            with pdfplumber.open(file_path) as pdf:
                metadata['pages'] = len(pdf.pages)
                
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text += f"\n\n--- Page {page_num} ---\n\n"
                            text += page_text
                        
                        # Check for tables
                        if page.extract_tables():
                            metadata['has_tables'] = True
                            tables = page.extract_tables()
                            for table in tables:
                                table_text = self._format_table(table)
                                text += f"\n\n{table_text}\n"
                    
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
    
    def _parse_txt_file(self, file_path: Path, encoding: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse text job description.
        
        Args:
            file_path: Path to text file
            encoding: File encoding
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        text = ""
        metadata = {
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
    
    def _parse_from_database(self, jd_id: str, 
                           db_config: Optional[Dict] = None) -> Tuple[str, Dict[str, Any]]:
        """
        Parse job description from database.
        
        Args:
            jd_id: Job description ID in database
            db_config: Database connection configuration
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        if not DB_AVAILABLE:
            raise ImportError("Database libraries not available")
        
        if not db_config:
            raise ValueError("Database configuration required for database parsing")
        
        metadata = {
            'database_type': db_config.get('db_type', 'unknown'),
            'table': db_config.get('table', 'job_descriptions'),
            'jd_id': jd_id,
            'parsing_method': 'database'
        }
        
        try:
            if db_config.get('db_type', '').lower() == 'postgresql':
                text, db_metadata = self._parse_from_postgresql(jd_id, db_config)
            else:
                text, db_metadata = self._parse_from_sqlite(jd_id, db_config)
            
            metadata.update(db_metadata)
        
        except Exception as e:
            raise Exception(f"Database parsing failed: {e}")
        
        return text, metadata
    
    def _parse_from_postgresql(self, jd_id: str, 
                             db_config: Dict) -> Tuple[str, Dict[str, Any]]:
        """
        Parse job description from PostgreSQL database.
        
        Args:
            jd_id: Job description ID
            db_config: PostgreSQL configuration
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        metadata = {
            'database_host': db_config.get('host', 'localhost'),
            'database_name': db_config.get('database', 'unknown')
        }
        
        conn = None
        try:
            conn = psycopg2.connect(
                host=db_config['host'],
                database=db_config['database'],
                user=db_config['user'],
                password=db_config['password'],
                port=db_config.get('port', 5432)
            )
            
            with conn.cursor(cursor_factory=RealDictCursor) as cursor:
                # Query job description
                query = f"""
                SELECT * FROM {db_config['table']} 
                WHERE {db_config.get('id_column', 'id')} = %s
                """
                cursor.execute(query, (jd_id,))
                result = cursor.fetchone()
                
                if not result:
                    raise ValueError(f"Job description with ID {jd_id} not found")
                
                # Combine relevant fields into text
                text_parts = []
                for field in ['title', 'description', 'requirements', 'responsibilities', 'skills']:
                    if field in result and result[field]:
                        text_parts.append(f"{field.upper()}:\n{result[field]}")
                
                text = '\n\n'.join(text_parts)
                
                # Add metadata
                metadata.update({
                    'title': result.get('title', ''),
                    'company': result.get('company', ''),
                    'location': result.get('location', ''),
                    'created_at': result.get('created_at', '').isoformat() if result.get('created_at') else '',
                    'updated_at': result.get('updated_at', '').isoformat() if result.get('updated_at') else ''
                })
        
        finally:
            if conn:
                conn.close()
        
        return text, metadata
    
    def _parse_from_sqlite(self, jd_id: str, 
                         db_config: Dict) -> Tuple[str, Dict[str, Any]]:
        """
        Parse job description from SQLite database.
        
        Args:
            jd_id: Job description ID
            db_config: SQLite configuration
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        metadata = {
            'database_file': db_config.get('database_file', 'unknown')
        }
        
        conn = None
        try:
            conn = sqlite3.connect(db_config['database_file'])
            conn.row_factory = sqlite3.Row
            
            cursor = conn.cursor()
            
            # Query job description
            query = f"""
            SELECT * FROM {db_config['table']} 
            WHERE {db_config.get('id_column', 'id')} = ?
            """
            cursor.execute(query, (jd_id,))
            result = cursor.fetchone()
            
            if not result:
                raise ValueError(f"Job description with ID {jd_id} not found")
            
            # Combine relevant fields into text
            text_parts = []
            for field in ['title', 'description', 'requirements', 'responsibilities', 'skills']:
                if field in result.keys() and result[field]:
                    text_parts.append(f"{field.upper()}:\n{result[field]}")
            
            text = '\n\n'.join(text_parts)
            
            # Add metadata
            metadata.update({
                'title': result.get('title', ''),
                'company': result.get('company', ''),
                'location': result.get('location', ''),
                'created_at': result.get('created_at', ''),
                'updated_at': result.get('updated_at', '')
            })
        
        finally:
            if conn:
                conn.close()
        
        return text, metadata
    
    def _parse_from_text(self, text_content: str) -> Tuple[str, Dict[str, Any]]:
        """
        Parse job description from direct text input.
        
        Args:
            text_content: Raw job description text
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        metadata = {
            'source_type': 'direct_text',
            'character_count': len(text_content),
            'word_count': len(text_content.split()),
            'parsing_method': 'text'
        }
        
        return text_content.strip(), metadata
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """
        Extract and categorize job description sections.
        
        Args:
            text: Full job description text
            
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
        Clean and normalize extracted job description text.
        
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
    
    def batch_parse_job_descriptions(self, sources: List[JDSource], 
                                  encoding: str = 'utf-8') -> List[ParsedJobDescription]:
        """
        Parse multiple job descriptions in batch.
        
        Args:
            sources: List of JDSource objects
            encoding: Default encoding for text files
            
        Returns:
            List of ParsedJobDescription objects
        """
        results = []
        
        for source in sources:
            try:
                parsed_jd = self.parse_job_description(source, encoding)
                results.append(parsed_jd)
            except Exception as e:
                # Create error result
                error_jd = ParsedJobDescription(
                    raw_text='',
                    sections={},
                    metadata={},
                    source_info={
                        'source_type': source.source_type,
                        'source_path': source.source_path,
                        'source_id': source.source_id
                    },
                    parsing_info={
                        'success': False,
                        'errors': [str(e)]
                    }
                )
                results.append(error_jd)
                logger.error(f"Failed to parse JD from {source.source_type}: {e}")
        
        return results
