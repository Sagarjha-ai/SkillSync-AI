"""
Text Cleaner Module for Text Preprocessing

Handles comprehensive text cleaning and normalization for resumes and job descriptions.
Removes artifacts, normalizes formatting, and preserves semantic meaning.
"""

import re
import unicodedata
import html
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class CleaningResult:
    """Data class for text cleaning results"""
    original_text: str
    cleaned_text: str
    cleaning_stats: Dict[str, Any]
    processing_time: float
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class TextCleaner:
    """
    Comprehensive text cleaner for resume and job description preprocessing.
    
    Features:
    - Text normalization and encoding standardization
    - Whitespace and formatting artifact removal
    - Boilerplate content detection and removal
    - Meaningful punctuation preservation
    - Structural cue preservation (bullets, lists)
    - Encoding inconsistency handling
    - Traceability and logging
    """
    
    # Common boilerplate patterns to remove
    BOILERPLATE_PATTERNS = [
        # Header/footer patterns
        r'Page\s+\d+\s+of\s+\d+',
        r'Confidential\s+Resume',
        r'Curriculum\s+Vitae',
        r'Résumé',
        r'Resume\s+of',
        r'CV\s+of',
        
        # Contact information placeholders
        r'Email:\s*[\w\.-]+@[\w\.-]+\.\w+',
        r'Phone:\s*[\d\-\s\(\)]+',
        r'LinkedIn:\s*[\w\.-/]+',
        r'GitHub:\s*[\w\.-/]+',
        
        # Common document artifacts
        r'\x0c',  # Form feed
        r'\f',    # Form feed alternative
        r'\t+',   # Multiple tabs
        r'\s{2,}', # Multiple spaces
        r'\n{3,}', # Multiple newlines
        
        # Table artifacts
        r'\|+\s*\|+',  # Table borders
        r'-+\s*-+',    # Table separators
        r'=+\s*=+',    # Table separators
    ]
    
    # Patterns to preserve (meaningful structural elements)
    PRESERVE_PATTERNS = [
        # Bullet points and lists
        r'^[\s]*[-•*]\s+',  # Bullet points
        r'^[\s]*\d+\.\s+',  # Numbered lists
        r'^[\s]*[a-zA-Z]\.\s+',  # Lettered lists
        r'^[\s]*\(\d+\)\s+',  # Parenthesized lists
        
        # Section headers (preserve for segmentation)
        r'^[A-Z][A-Z\s]+:$',  # ALL CAPS headers
        r'^[A-Z][a-zA-Z\s]+:$',  # Title case headers
    ]
    
    # Meaningful punctuation to preserve
    MEANINGFUL_PUNCTUATION = {
        '.', ',', ';', ':', '!', '?', '(', ')', '[', ']', '{', '}',
        '-', '/', '+', '=', '*', '%', '&', '@', '#', '$', '^'
    }
    
    # Encoding normalization patterns
    ENCODING_FIXES = {
        # Common encoding issues
        'â€™': "'",  # Smart quotes
        'â€œ': '"',  # Smart quotes
        'â€': '"',   # Smart quotes
        'â€¦': '...', # Ellipsis
        'â€"': '-',   # En dash
        'â€"': '—',   # Em dash
        'Â': '',      # Non-breaking space artifacts
        'â€': '',     # Other encoding artifacts
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize text cleaner with configuration.
        
        Args:
            config: Configuration dictionary for cleaning options
        """
        self.config = config or {}
        self.preserve_case = self.config.get('preserve_case', False)
        self.remove_boilerplate = self.config.get('remove_boilerplate', True)
        self.preserve_structure = self.config.get('preserve_structure', True)
        self.normalize_encoding = self.config.get('normalize_encoding', True)
        self.min_text_length = self.config.get('min_text_length', 10)
        
        # Compile regex patterns for performance
        self._compile_patterns()
        
        logger.info("TextCleaner initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for better performance."""
        self.compiled_boilerplate = [
            re.compile(pattern, re.IGNORECASE | re.MULTILINE)
            for pattern in self.BOILERPLATE_PATTERNS
        ]
        
        self.compiled_preserve = [
            re.compile(pattern, re.MULTILINE)
            for pattern in self.PRESERVE_PATTERNS
        ]
    
    def clean_text(self, text: str, document_type: str = 'resume') -> CleaningResult:
        """
        Clean and normalize text document.
        
        Args:
            text: Raw text to clean
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            CleaningResult with cleaned text and statistics
        """
        start_time = datetime.now().timestamp()
        
        if not text or len(text.strip()) < self.min_text_length:
            return CleaningResult(
                original_text=text,
                cleaned_text='',
                cleaning_stats={'error': 'Text too short or empty'},
                processing_time=datetime.now().timestamp() - start_time
            )
        
        # Track cleaning statistics
        stats = {
            'original_length': len(text),
            'original_words': len(text.split()),
            'boilerplate_removed': 0,
            'whitespace_normalized': 0,
            'encoding_fixed': 0,
            'structure_preserved': 0
        }
        
        cleaned_text = text
        
        try:
            # Step 1: Encoding normalization
            if self.normalize_encoding:
                cleaned_text, encoding_fixes = self._normalize_encoding(cleaned_text)
                stats['encoding_fixed'] = encoding_fixes
            
            # Step 2: HTML entity decoding
            cleaned_text = self._decode_html_entities(cleaned_text)
            
            # Step 3: Unicode normalization
            cleaned_text = self._normalize_unicode(cleaned_text)
            
            # Step 4: Case normalization
            if not self.preserve_case:
                cleaned_text = self._normalize_case(cleaned_text)
            
            # Step 5: Boilerplate removal
            if self.remove_boilerplate:
                cleaned_text, boilerplate_count = self._remove_boilerplate(cleaned_text)
                stats['boilerplate_removed'] = boilerplate_count
            
            # Step 6: Whitespace normalization
            cleaned_text, whitespace_count = self._normalize_whitespace(cleaned_text)
            stats['whitespace_normalized'] = whitespace_count
            
            # Step 7: Preserve structural elements
            if self.preserve_structure:
                cleaned_text, structure_count = self._preserve_structure(cleaned_text)
                stats['structure_preserved'] = structure_count
            
            # Step 8: Final cleanup
            cleaned_text = self._final_cleanup(cleaned_text)
            
            # Calculate final statistics
            stats['final_length'] = len(cleaned_text)
            stats['final_words'] = len(cleaned_text.split())
            stats['length_reduction'] = stats['original_length'] - stats['final_length']
            stats['word_reduction'] = stats['original_words'] - stats['final_words']
            stats['length_reduction_percent'] = (
                stats['length_reduction'] / stats['original_length'] * 100
                if stats['original_length'] > 0 else 0
            )
            
            processing_time = datetime.now().timestamp() - start_time
            
            logger.info(f"Text cleaning completed: {stats['length_reduction_percent']:.1f}% reduction")
            
            return CleaningResult(
                original_text=text,
                cleaned_text=cleaned_text,
                cleaning_stats=stats,
                processing_time=processing_time
            )
        
        except Exception as e:
            error_msg = f"Text cleaning failed: {str(e)}"
            logger.error(error_msg)
            stats['error'] = error_msg
            
            return CleaningResult(
                original_text=text,
                cleaned_text=text,  # Return original on error
                cleaning_stats=stats,
                processing_time=datetime.now().timestamp() - start_time
            )
    
    def _normalize_encoding(self, text: str) -> Tuple[str, int]:
        """
        Fix common encoding issues.
        
        Args:
            text: Text with potential encoding issues
            
        Returns:
            Tuple of (fixed_text, number_of_fixes)
        """
        fixed_text = text
        fix_count = 0
        
        for wrong_char, correct_char in self.ENCODING_FIXES.items():
            if wrong_char in fixed_text:
                fixed_text = fixed_text.replace(wrong_char, correct_char)
                fix_count += fixed_text.count(wrong_char)
        
        return fixed_text, fix_count
    
    def _decode_html_entities(self, text: str) -> str:
        """
        Decode HTML entities in text.
        
        Args:
            text: Text with HTML entities
            
        Returns:
            Text with decoded entities
        """
        try:
            return html.unescape(text)
        except Exception as e:
            logger.warning(f"HTML entity decoding failed: {e}")
            return text
    
    def _normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode characters.
        
        Args:
            text: Text to normalize
            
        Returns:
            Normalized text
        """
        try:
            # Normalize to NFC form (canonical decomposition + composition)
            return unicodedata.normalize('NFC', text)
        except Exception as e:
            logger.warning(f"Unicode normalization failed: {e}")
            return text
    
    def _normalize_case(self, text: str) -> str:
        """
        Normalize text case while preserving semantic meaning.
        
        Args:
            text: Text to normalize
            
        Returns:
            Case-normalized text
        """
        # Convert to lowercase but preserve certain patterns
        lines = text.split('\n')
        normalized_lines = []
        
        for line in lines:
            # Check if this is a header or important term
            if self._is_header_or_important(line):
                normalized_lines.append(line)  # Preserve original case
            else:
                normalized_lines.append(line.lower())
        
        return '\n'.join(normalized_lines)
    
    def _is_header_or_important(self, line: str) -> bool:
        """
        Check if a line should preserve its original case.
        
        Args:
            line: Line to check
            
        Returns:
            True if line should preserve case
        """
        line = line.strip()
        
        # Headers (ALL CAPS or Title Case with colon)
        if line.isupper() and len(line) > 3:
            return True
        
        if line.endswith(':') and line[0].isupper():
            return True
        
        # Technical terms and acronyms (2-4 characters, all caps)
        words = line.split()
        for word in words:
            if len(word) >= 2 and len(word) <= 4 and word.isupper():
                return True
        
        # Skill-related terms (common in resumes/JDs)
        skill_indicators = ['python', 'java', 'sql', 'aws', 'api', 'ui', 'ux', 'ai', 'ml']
        if any(indicator in line.lower() for indicator in skill_indicators):
            return True
        
        return False
    
    def _remove_boilerplate(self, text: str) -> Tuple[str, int]:
        """
        Remove boilerplate content and artifacts.
        
        Args:
            text: Text to clean
            
        Returns:
            Tuple of (cleaned_text, number_of_removals)
        """
        cleaned_text = text
        removal_count = 0
        
        for pattern in self.compiled_boilerplate:
            matches = pattern.findall(cleaned_text)
            if matches:
                cleaned_text = pattern.sub('', cleaned_text)
                removal_count += len(matches)
        
        return cleaned_text, removal_count
    
    def _normalize_whitespace(self, text: str) -> Tuple[str, int]:
        """
        Normalize whitespace characters.
        
        Args:
            text: Text to normalize
            
        Returns:
            Tuple of (normalized_text, number_of_normalizations)
        """
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Normalize tabs to spaces
        text = re.sub(r'\t', ' ', text)
        
        # Remove leading/trailing whitespace from lines
        lines = text.split('\n')
        normalized_lines = [line.strip() for line in lines]
        
        # Remove empty lines at start and end
        while normalized_lines and not normalized_lines[0].strip():
            normalized_lines.pop(0)
        while normalized_lines and not normalized_lines[-1].strip():
            normalized_lines.pop()
        
        normalized_text = '\n'.join(normalized_lines)
        
        # Count normalizations
        original_spaces = len(re.findall(r' +', text))
        normalized_spaces = len(re.findall(r' +', normalized_text))
        whitespace_count = original_spaces - normalized_spaces
        
        return normalized_text, whitespace_count
    
    def _preserve_structure(self, text: str) -> Tuple[str, int]:
        """
        Preserve meaningful structural elements.
        
        Args:
            text: Text to process
            
        Returns:
            Tuple of (processed_text, structure_elements_preserved)
        """
        # This is a placeholder for structure preservation
        # In practice, this would identify and mark structural elements
        # for later processing by the segmentation module
        
        structure_count = 0
        
        # Count bullet points
        bullet_points = len(re.findall(r'^[\s]*[-•*]\s+', text, re.MULTILINE))
        structure_count += bullet_points
        
        # Count numbered lists
        numbered_lists = len(re.findall(r'^[\s]*\d+\.\s+', text, re.MULTILINE))
        structure_count += numbered_lists
        
        # Count section headers
        headers = len(re.findall(r'^[A-Z][A-Z\s]+:$', text, re.MULTILINE))
        structure_count += headers
        
        return text, structure_count
    
    def _final_cleanup(self, text: str) -> str:
        """
        Perform final cleanup operations.
        
        Args:
            text: Text to clean
            
        Returns:
            Finally cleaned text
        """
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Ensure single newline at end
        if text and not text.endswith('\n'):
            text += '\n'
        
        # Remove any remaining control characters except newlines and tabs
        text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
        
        return text
    
    def batch_clean_texts(self, texts: List[str], 
                         document_types: List[str] = None) -> List[CleaningResult]:
        """
        Clean multiple texts in batch.
        
        Args:
            texts: List of texts to clean
            document_types: List of document types (optional)
            
        Returns:
            List of CleaningResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.clean_text(text, doc_type)
            results.append(result)
        
        return results
    
    def get_cleaning_summary(self, results: List[CleaningResult]) -> Dict[str, Any]:
        """
        Get summary statistics for batch cleaning results.
        
        Args:
            results: List of CleaningResult objects
            
        Returns:
            Dictionary with summary statistics
        """
        if not results:
            return {}
        
        total_original_length = sum(r.cleaning_stats.get('original_length', 0) for r in results)
        total_final_length = sum(r.cleaning_stats.get('final_length', 0) for r in results)
        total_processing_time = sum(r.processing_time for r in results)
        
        avg_reduction_percent = (
            sum(r.cleaning_stats.get('length_reduction_percent', 0) for r in results) / len(results)
        )
        
        return {
            'total_documents': len(results),
            'total_original_length': total_original_length,
            'total_final_length': total_final_length,
            'total_length_reduction': total_original_length - total_final_length,
            'average_reduction_percent': round(avg_reduction_percent, 2),
            'total_processing_time': round(total_processing_time, 3),
            'average_processing_time': round(total_processing_time / len(results), 3),
            'boilerplate_removed_total': sum(r.cleaning_stats.get('boilerplate_removed', 0) for r in results),
            'encoding_fixed_total': sum(r.cleaning_stats.get('encoding_fixed', 0) for r in results),
            'structure_preserved_total': sum(r.cleaning_stats.get('structure_preserved', 0) for r in results)
        }
