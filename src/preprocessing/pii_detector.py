"""
PII Detector Module for Text Preprocessing

Handles detection and cleaning of personally identifiable information (PII)
in resumes and job descriptions while preserving professional information.
"""

import re
from typing import Dict, List, Optional, Tuple, Any, Set
from dataclasses import dataclass
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class PIIResult:
    """Data class for PII detection results"""
    original_text: str
    cleaned_text: str
    pii_detected: List[Dict[str, Any]]
    cleaning_stats: Dict[str, int]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

@dataclass
class PIIEntity:
    """Data class for PII entity"""
    entity_type: str
    original_value: str
    masked_value: str
    position: Tuple[int, int]
    confidence: float
    context: str

class PIIDetector:
    """
    Advanced PII detector for resume and job description preprocessing.
    
    Features:
    - Email address detection and masking
    - Phone number detection and masking
    - Social security number detection
    - Credit card number detection
    - Address detection
    - Name detection (optional)
    - URL detection
    - Custom PII patterns
    - Context-aware detection
    """
    
    # Email patterns
    EMAIL_PATTERNS = [
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.(?:com|org|net|edu|gov|mil|int|biz|info|mobi|name|aero|jobs|museum)\b'
    ]
    
    # Phone number patterns (US and international)
    PHONE_PATTERNS = [
        # US formats
        r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # 123-456-7890
        r'\b\(\d{3}\)\s*\d{3}[-.\s]?\d{4}\b',  # (123) 456-7890
        r'\b1?\s*\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b',  # 1-123-456-7890
        
        # International formats
        r'\b\+\d{1,3}\s*\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b',  # +1-123-456-7890
        r'\b00\d{1,3}\s*\d{1,4}[-.\s]?\d{1,4}[-.\s]?\d{1,9}\b',  # 001-123-456-7890
    ]
    
    # Social Security Number patterns
    SSN_PATTERNS = [
        r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b',  # 123-45-6789
        r'\b\d{9}\b',  # 123456789 (less strict)
    ]
    
    # Credit card patterns
    CREDIT_CARD_PATTERNS = [
        r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',  # 1234-5678-9012-3456
        r'\b\d{4}[-\s]?\d{6}[-\s]?\d{5}\b',  # 1234-567890-12345
        r'\b\d{13,19}\b',  # 13-19 digits (less strict)
    ]
    
    # Address patterns
    ADDRESS_PATTERNS = [
        # US addresses
        r'\b\d+\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)\b',
        r'\b\d+\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl)[,\s]+[A-Z]{2}\s*\d{5}\b',
        
        # General address indicators
        r'\b\d+\s+[A-Z][a-z]+\s+(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Apartment|Apt|Suite|Ste|Unit|#)\b',
    ]
    
    # URL patterns
    URL_PATTERNS = [
        r'https?://(?:[-\w.])+(?:[:\d]+)?(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:#(?:\w*))?)?',
        r'www\.(?:[-\w.])+(?:[:\d]+)?(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:#(?:\w*))?)?',
        r'(?:[-\w.])+\.(?:com|org|net|edu|gov|mil|int|biz|info|mobi|name|aero|jobs|museum)(?:/(?:[\w/_.])*(?:\?(?:[\w&=%.])*)?(?:#(?:\w*))?)?',
    ]
    
    # Name patterns (optional, less reliable)
    NAME_PATTERNS = [
        # Common name patterns (use with caution)
        r'\b[A-Z][a-z]+\s+[A-Z][a-z]+\b',  # First Last
        r'\b[A-Z]\.\s*[A-Z][a-z]+\b',  # F. Last
        r'\b[A-Z][a-z]+\s+[A-Z]\.\s*[A-Z][a-z]+\b',  # First M. Last
    ]
    
    # LinkedIn and social media patterns
    SOCIAL_MEDIA_PATTERNS = [
        r'linkedin\.com/in/[A-Za-z0-9-]+',
        r'github\.com/[A-Za-z0-9-]+',
        r'twitter\.com/[A-Za-z0-9_]+',
        r'facebook\.com/[A-Za-z0-9.]+',
    ]
    
    # Patterns to preserve (professional information)
    PRESERVE_PATTERNS = [
        # Company names (keep)
        r'\b(?:Inc|LLC|Corp|Ltd|LLP|PLC|GmbH|AG|SA|SAS|Pty|Ltd)\b',
        
        # Professional titles (keep)
        r'\b(?:CEO|CTO|CFO|COO|VP|Director|Manager|Engineer|Developer|Analyst|Consultant)\b',
        
        # Educational institutions (keep)
        r'\b(?:University|College|Institute|School|Academy)\b',
        
        # Professional certifications (keep)
        r'\b(?:PMP|CPA|CFA|MBA|PhD|BS|MS|BA|MA)\b',
    ]
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize PII detector with configuration.
        
        Args:
            config: Configuration dictionary for PII detection options
        """
        self.config = config or {}
        self.detect_emails = self.config.get('detect_emails', True)
        self.detect_phones = self.config.get('detect_phones', True)
        self.detect_ssn = self.config.get('detect_ssn', True)
        self.detect_credit_cards = self.config.get('detect_credit_cards', True)
        self.detect_addresses = self.config.get('detect_addresses', True)
        self.detect_urls = self.config.get('detect_urls', True)
        self.detect_names = self.config.get('detect_names', False)  # Disabled by default
        self.detect_social_media = self.config.get('detect_social_media', True)
        self.masking_strategy = self.config.get('masking_strategy', 'partial')  # 'partial', 'full', 'hash'
        self.preserve_professional = self.config.get('preserve_professional', True)
        
        # Custom PII patterns
        self.custom_patterns = self.config.get('custom_patterns', {})
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info(f"PIIDetector initialized with masking strategy: {self.masking_strategy}")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
        self.compiled_patterns = {}
        
        if self.detect_emails:
            self.compiled_patterns['email'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.EMAIL_PATTERNS
            ]
        
        if self.detect_phones:
            self.compiled_patterns['phone'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.PHONE_PATTERNS
            ]
        
        if self.detect_ssn:
            self.compiled_patterns['ssn'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.SSN_PATTERNS
            ]
        
        if self.detect_credit_cards:
            self.compiled_patterns['credit_card'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.CREDIT_CARD_PATTERNS
            ]
        
        if self.detect_addresses:
            self.compiled_patterns['address'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.ADDRESS_PATTERNS
            ]
        
        if self.detect_urls:
            self.compiled_patterns['url'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.URL_PATTERNS
            ]
        
        if self.detect_names:
            self.compiled_patterns['name'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.NAME_PATTERNS
            ]
        
        if self.detect_social_media:
            self.compiled_patterns['social_media'] = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.SOCIAL_MEDIA_PATTERNS
            ]
        
        # Custom patterns
        for pattern_name, pattern_list in self.custom_patterns.items():
            self.compiled_patterns[pattern_name] = [
                re.compile(pattern, re.IGNORECASE) for pattern in pattern_list
            ]
        
        # Preserve patterns
        if self.preserve_professional:
            self.compiled_preserve = [
                re.compile(pattern, re.IGNORECASE) for pattern in self.PRESERVE_PATTERNS
            ]
        else:
            self.compiled_preserve = []
    
    def detect_and_clean_pii(self, text: str, document_type: str = 'resume') -> PIIResult:
        """
        Detect and clean PII from text.
        
        Args:
            text: Text to process
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            PIIResult with cleaned text and detection statistics
        """
        if not text:
            return PIIResult(
                original_text=text,
                cleaned_text='',
                pii_detected=[],
                cleaning_stats={}
            )
        
        try:
            cleaned_text = text
            pii_detected = []
            
            # Process each PII type
            for pii_type, patterns in self.compiled_patterns.items():
                for pattern in patterns:
                    matches = pattern.finditer(cleaned_text)
                    for match in matches:
                        original_value = match.group()
                        
                        # Check if we should preserve this match
                        if self._should_preserve(original_value, cleaned_text, match.span()):
                            continue
                        
                        # Create masked value
                        masked_value = self._mask_pii(original_value, pii_type)
                        
                        # Create PII entity
                        pii_entity = PIIEntity(
                            entity_type=pii_type,
                            original_value=original_value,
                            masked_value=masked_value,
                            position=match.span(),
                            confidence=self._calculate_confidence(original_value, pii_type),
                            context=self._get_context(cleaned_text, match.span())
                        )
                        
                        pii_detected.append({
                            'type': pii_entity.entity_type,
                            'original': pii_entity.original_value,
                            'masked': pii_entity.masked_value,
                            'position': pii_entity.position,
                            'confidence': pii_entity.confidence,
                            'context': pii_entity.context
                        })
                        
                        # Replace in text
                        cleaned_text = cleaned_text.replace(original_value, masked_value)
            
            # Calculate statistics
            stats = self._calculate_pii_stats(text, cleaned_text, pii_detected)
            
            return PIIResult(
                original_text=text,
                cleaned_text=cleaned_text,
                pii_detected=pii_detected,
                cleaning_stats=stats
            )
        
        except Exception as e:
            logger.error(f"PII detection and cleaning failed: {e}")
            return PIIResult(
                original_text=text,
                cleaned_text=text,  # Return original on error
                pii_detected=[],
                cleaning_stats={'error': str(e)}
            )
    
    def _should_preserve(self, value: str, text: str, position: Tuple[int, int]) -> bool:
        """Check if a value should be preserved based on context."""
        if not self.preserve_professional:
            return False
        
        # Check against preserve patterns
        for pattern in self.compiled_preserve:
            if pattern.search(value):
                return True
        
        # Check context for professional indicators
        context = self._get_context(text, position, window=50)
        professional_indicators = [
            'company', 'corporation', 'inc', 'llc', 'ltd', 'professional',
            'business', 'organization', 'university', 'college', 'institute',
            'certification', 'degree', 'education', 'experience'
        ]
        
        if any(indicator in context.lower() for indicator in professional_indicators):
            return True
        
        return False
    
    def _mask_pii(self, value: str, pii_type: str) -> str:
        """Apply masking strategy to PII value."""
        if self.masking_strategy == 'full':
            return '[REDACTED]'
        
        elif self.masking_strategy == 'partial':
            if pii_type == 'email':
                # Show first 2 characters of username and domain
                parts = value.split('@')
                if len(parts) == 2:
                    username = parts[0]
                    domain = parts[1]
                    masked_username = username[:2] + '*' * (len(username) - 2)
                    masked_domain = domain[:2] + '*' * (len(domain) - 2)
                    return f"{masked_username}@{masked_domain}"
            
            elif pii_type == 'phone':
                # Show first 3 digits
                digits = re.sub(r'\D', '', value)
                if len(digits) >= 6:
                    return digits[:3] + '*' * (len(digits) - 3)
            
            elif pii_type == 'ssn':
                # Show last 4 digits
                digits = re.sub(r'\D', '', value)
                if len(digits) == 9:
                    return '***-**-' + digits[-4:]
            
            elif pii_type == 'credit_card':
                # Show last 4 digits
                digits = re.sub(r'\D', '', value)
                if len(digits) >= 4:
                    return '*' * (len(digits) - 4) + digits[-4:]
            
            elif pii_type == 'address':
                # Show first few characters
                return value[:10] + '*' * (len(value) - 10) if len(value) > 10 else '[REDACTED]'
            
            elif pii_type == 'url':
                # Show domain only
                try:
                    from urllib.parse import urlparse
                    parsed = urlparse(value)
                    if parsed.netloc:
                        return parsed.netloc[:10] + '*' * (len(parsed.netloc) - 10)
                except:
                    pass
                return value[:10] + '*' * (len(value) - 10) if len(value) > 10 else '[REDACTED]'
            
            elif pii_type == 'name':
                # Show first initial
                return value[0] + '*' * (len(value) - 1)
            
            else:
                # Default partial masking
                return value[:3] + '*' * (len(value) - 3) if len(value) > 3 else '[REDACTED]'
        
        elif self.masking_strategy == 'hash':
            import hashlib
            return hashlib.sha256(value.encode()).hexdigest()[:8]
        
        return '[REDACTED]'
    
    def _calculate_confidence(self, value: str, pii_type: str) -> float:
        """Calculate confidence score for PII detection."""
        base_confidence = {
            'email': 0.95,
            'phone': 0.85,
            'ssn': 0.90,
            'credit_card': 0.80,
            'address': 0.70,
            'url': 0.90,
            'name': 0.50,  # Lower confidence for names
            'social_media': 0.85
        }
        
        confidence = base_confidence.get(pii_type, 0.5)
        
        # Adjust based on format quality
        if pii_type == 'email' and '@' in value and '.' in value.split('@')[1]:
            confidence = min(confidence + 0.05, 1.0)
        
        elif pii_type == 'phone':
            digits = re.sub(r'\D', '', value)
            if len(digits) == 10:  # Standard US phone
                confidence = min(confidence + 0.10, 1.0)
        
        elif pii_type == 'ssn':
            digits = re.sub(r'\D', '', value)
            if len(digits) == 9:
                confidence = min(confidence + 0.10, 1.0)
        
        return confidence
    
    def _get_context(self, text: str, position: Tuple[int, int], window: int = 30) -> str:
        """Get context around a PII match."""
        start = max(0, position[0] - window)
        end = min(len(text), position[1] + window)
        return text[start:end].strip()
    
    def _calculate_pii_stats(self, original_text: str, cleaned_text: str, 
                             pii_detected: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate PII detection statistics."""
        stats = {
            'original_length': len(original_text),
            'cleaned_length': len(cleaned_text),
            'total_pii_detected': len(pii_detected),
            'length_reduction': len(original_text) - len(cleaned_text)
        }
        
        # Count by PII type
        pii_types = {}
        for pii in pii_detected:
            pii_type = pii['type']
            pii_types[pii_type] = pii_types.get(pii_type, 0) + 1
        stats['pii_by_type'] = pii_types
        
        # Calculate average confidence
        if pii_detected:
            avg_confidence = sum(pii['confidence'] for pii in pii_detected) / len(pii_detected)
            stats['average_confidence'] = round(avg_confidence, 3)
        
        return stats
    
    def detect_emails(self, text: str) -> List[str]:
        """Detect email addresses in text."""
        emails = []
        if 'email' in self.compiled_patterns:
            for pattern in self.compiled_patterns['email']:
                matches = pattern.findall(text)
                emails.extend(matches)
        return list(set(emails))  # Remove duplicates
    
    def detect_phones(self, text: str) -> List[str]:
        """Detect phone numbers in text."""
        phones = []
        if 'phone' in self.compiled_patterns:
            for pattern in self.compiled_patterns['phone']:
                matches = pattern.findall(text)
                phones.extend(matches)
        return list(set(phones))  # Remove duplicates
    
    def detect_urls(self, text: str) -> List[str]:
        """Detect URLs in text."""
        urls = []
        if 'url' in self.compiled_patterns:
            for pattern in self.compiled_patterns['url']:
                matches = pattern.findall(text)
                urls.extend(matches)
        return list(set(urls))  # Remove duplicates
    
    def add_custom_pattern(self, pattern_name: str, patterns: List[str]):
        """
        Add custom PII detection pattern.
        
        Args:
            pattern_name: Name for the pattern
            patterns: List of regex patterns
        """
        self.custom_patterns[pattern_name] = patterns
        self.compiled_patterns[pattern_name] = [
            re.compile(pattern, re.IGNORECASE) for pattern in patterns
        ]
        logger.info(f"Added custom PII pattern: {pattern_name}")
    
    def set_masking_strategy(self, strategy: str):
        """
        Set the masking strategy for PII.
        
        Args:
            strategy: 'partial', 'full', or 'hash'
        """
        if strategy in ['partial', 'full', 'hash']:
            self.masking_strategy = strategy
            logger.info(f"Masking strategy set to: {strategy}")
        else:
            logger.warning(f"Invalid masking strategy: {strategy}")
    
    def get_pii_summary(self, pii_detected: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get summary statistics for detected PII.
        
        Args:
            pii_detected: List of detected PII entities
            
        Returns:
            Dictionary with PII summary
        """
        if not pii_detected:
            return {'total': 0, 'by_type': {}}
        
        # Count by type
        by_type = {}
        total_confidence = 0
        
        for pii in pii_detected:
            pii_type = pii['type']
            by_type[pii_type] = by_type.get(pii_type, 0) + 1
            total_confidence += pii['confidence']
        
        return {
            'total': len(pii_detected),
            'by_type': by_type,
            'average_confidence': round(total_confidence / len(pii_detected), 3),
            'high_confidence_count': sum(1 for pii in pii_detected if pii['confidence'] > 0.8),
            'medium_confidence_count': sum(1 for pii in pii_detected if 0.5 < pii['confidence'] <= 0.8),
            'low_confidence_count': sum(1 for pii in pii_detected if pii['confidence'] <= 0.5)
        }
    
    def batch_detect_and_clean(self, texts: List[str], 
                              document_types: List[str] = None) -> List[PIIResult]:
        """
        Detect and clean PII from multiple texts in batch.
        
        Args:
            texts: List of texts to process
            document_types: List of document types (optional)
            
        Returns:
            List of PIIResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.detect_and_clean_pii(text, doc_type)
            results.append(result)
        
        return results
