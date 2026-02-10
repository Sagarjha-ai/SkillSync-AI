"""
Text Normalizer Module for Text Preprocessing

Handles numerical expression normalization, abbreviation expansion, and
standardization of various text elements for resumes and job descriptions.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class NormalizationResult:
    """Data class for normalization results"""
    original_text: str
    normalized_text: str
    numerical_expressions: List[Dict[str, Any]]
    abbreviations_expanded: List[Dict[str, Any]]
    normalization_stats: Dict[str, int]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class TextNormalizer:
    """
    Advanced text normalizer for resume and job description preprocessing.
    
    Features:
    - Numerical expression normalization
    - Experience duration standardization
    - Abbreviation and acronym expansion
    - Date format normalization
    - Currency and number standardization
    - Technical term normalization
    - Custom normalization rules
    """
    
    # Experience duration patterns
    EXPERIENCE_PATTERNS = [
        # "X years experience"
        (r'(\d+)\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)', lambda m: f"{m.group(1)} years experience"),
        
        # "X+ years"
        (r'(\d+)\+?\s*(?:years?|yrs?)', lambda m: f"{m.group(1)}+ years"),
        
        # "X to Y years"
        (r'(\d+)\s*(?:to|-|–|—)\s*(\d+)\s*(?:years?|yrs?)', lambda m: f"{m.group(1)}-{m.group(2)} years"),
        
        # "X months"
        (r'(\d+)\s*(?:months?|mos?)', lambda m: f"{m.group(1)} months"),
        
        # "X years Y months"
        (r'(\d+)\s*(?:years?|yrs?)\s*(\d+)\s*(?:months?|mos?)', lambda m: f"{m.group(1)} years {m.group(2)} months"),
    ]
    
    # Common abbreviations and expansions
    COMMON_ABBREVIATIONS = {
        # General business abbreviations
        'mgr': 'manager',
        'mgr.': 'manager',
        'sr': 'senior',
        'sr.': 'senior',
        'jr': 'junior',
        'jr.': 'junior',
        'vp': 'vice president',
        'cfo': 'chief financial officer',
        'ceo': 'chief executive officer',
        'cto': 'chief technology officer',
        'coo': 'chief operating officer',
        'hr': 'human resources',
        'pr': 'public relations',
        'qa': 'quality assurance',
        'rd': 'research and development',
        'r&d': 'research and development',
        
        # Technical abbreviations
        'ui': 'user interface',
        'ux': 'user experience',
        'api': 'application programming interface',
        'sdk': 'software development kit',
        'ide': 'integrated development environment',
        'cli': 'command line interface',
        'gui': 'graphical user interface',
        'db': 'database',
        'sql': 'structured query language',
        'nosql': 'not only sql',
        
        # Education abbreviations
        'bachelor': 'bachelor degree',
        'bachelors': 'bachelor degree',
        "bachelor's": 'bachelor degree',
        'master': 'master degree',
        'masters': 'master degree',
        "master's": 'master degree',
        'phd': 'doctor of philosophy',
        'ph.d': 'doctor of philosophy',
        'gpa': 'grade point average',
        
        # Common Latin abbreviations
        'etc.': 'et cetera',
        'ie': 'that is',
        'i.e.': 'that is',
        'eg': 'for example',
        'e.g.': 'for example',
        'vs': 'versus',
        'v.s.': 'versus',
        
        # Time abbreviations
        'mo': 'month',
        'mos': 'months',
        'yr': 'year',
        'yrs': 'years',
        'wk': 'week',
        'wks': 'weeks',
        'dy': 'day',
        'dys': 'days',
        'hr': 'hour',
        'hrs': 'hours',
        'min': 'minute',
        'mins': 'minutes',
        'sec': 'second',
        'secs': 'seconds',
    }
    
    # Technical acronyms to expand
    TECHNICAL_ACRONYMS = {
        'ai': 'artificial intelligence',
        'ml': 'machine learning',
        'nlp': 'natural language processing',
        'cv': 'computer vision',
        'iot': 'internet of things',
        'ar': 'augmented reality',
        'vr': 'virtual reality',
        'devops': 'development operations',
        'mlops': 'machine learning operations',
        'devsecops': 'development security operations',
        'saas': 'software as a service',
        'paas': 'platform as a service',
        'iaas': 'infrastructure as a service',
        'ci': 'continuous integration',
        'cd': 'continuous deployment',
        'cicd': 'continuous integration continuous deployment',
        'tdd': 'test driven development',
        'bdd': 'behavior driven development',
        'oop': 'object oriented programming',
        'rest': 'representational state transfer',
        'json': 'javascript object notation',
        'xml': 'extensible markup language',
        'html': 'hypertext markup language',
        'css': 'cascading style sheets',
        'http': 'hypertext transfer protocol',
        'https': 'hypertext transfer protocol secure',
        'ssl': 'secure sockets layer',
        'tls': 'transport layer security',
        'dns': 'domain name system',
        'ip': 'internet protocol',
        'tcp': 'transmission control protocol',
        'udp': 'user datagram protocol',
        'lan': 'local area network',
        'wan': 'wide area network',
        'vpn': 'virtual private network',
        'cpu': 'central processing unit',
        'gpu': 'graphics processing unit',
        'ram': 'random access memory',
        'ssd': 'solid state drive',
        'hdd': 'hard disk drive',
        'os': 'operating system',
        'gui': 'graphical user interface',
        'cli': 'command line interface',
    }
    
    # Number and currency patterns
    NUMBER_PATTERNS = [
        # Currency patterns
        (r'\$(\d+(?:,\d{3})*(?:\.\d{2})?)', lambda m: f"${m.group(1)}"),
        (r'(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:usd|dollars?)', lambda m: f"${m.group(1)}"),
        
        # Large numbers with K, M, B
        (r'(\d+(?:\.\d+)?)\s*[kK]', lambda m: f"{int(float(m.group(1)) * 1000)}"),
        (r'(\d+(?:\.\d+)?)\s*[mM]', lambda m: f"{int(float(m.group(1)) * 1000000)}"),
        (r'(\d+(?:\.\d+)?)\s*[bB]', lambda m: f"{int(float(m.group(1)) * 1000000000)}"),
        
        # Number formatting
        (r'(\d{1,3})(?=(\d{3})+(?!\d))', lambda m: f"{m.group(1)},"),
    ]
    
    # Date patterns
    DATE_PATTERNS = [
        # MM/YYYY -> YYYY-MM
        (r'(\d{1,2})/(\d{4})', lambda m: f"{m.group(2)}-{m.group(1).zfill(2)}"),
        
        # MM/DD/YYYY -> YYYY-MM-DD
        (r'(\d{1,2})/(\d{1,2})/(\d{4})', lambda m: f"{m.group(3)}-{m.group(1).zfill(2)}-{m.group(2).zfill(2)}"),
        
        # Month YYYY -> YYYY-MM
        (r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{4})', 
         lambda m: f"{m.group(2)}-{self._month_to_number(m.group(1))}"),
        
        # Month DD, YYYY -> YYYY-MM-DD
        (r'(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2}),?\s+(\d{4})', 
         lambda m: f"{m.group(3)}-{self._month_to_number(m.group(1))}-{m.group(2).zfill(2)}"),
    ]
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize text normalizer with configuration.
        
        Args:
            config: Configuration dictionary for normalization options
        """
        self.config = config or {}
        self.normalize_numbers = self.config.get('normalize_numbers', True)
        self.normalize_dates = self.config.get('normalize_dates', True)
        self.expand_abbreviations = self.config.get('expand_abbreviations', True)
        self.normalize_experience = self.config.get('normalize_experience', True)
        self.preserve_technical_acronyms = self.config.get('preserve_technical_acronyms', False)
        self.custom_rules = self.config.get('custom_rules', {})
        
        # Merge custom rules
        self.COMMON_ABBREVIATIONS.update(self.custom_rules.get('abbreviations', {}))
        self.TECHNICAL_ACRONYMS.update(self.custom_rules.get('technical_acronyms', {}))
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info("TextNormalizer initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
        self.compiled_experience = [
            (re.compile(pattern, re.IGNORECASE), replacement)
            for pattern, replacement in self.EXPERIENCE_PATTERNS
        ]
        
        self.compiled_abbreviations = {
            re.compile(r'\b' + re.escape(abbr) + r'\b', re.IGNORECASE): expansion
            for abbr, expansion in self.COMMON_ABBREVIATIONS.items()
        }
        
        if not self.preserve_technical_acronyms:
            self.compiled_technical = {
                re.compile(r'\b' + re.escape(acronym) + r'\b', re.IGNORECASE): expansion
                for acronym, expansion in self.TECHNICAL_ACRONYMS.items()
            }
        else:
            self.compiled_technical = {}
        
        self.compiled_numbers = [
            (re.compile(pattern, re.IGNORECASE), replacement)
            for pattern, replacement in self.NUMBER_PATTERNS
        ]
        
        self.compiled_dates = [
            (re.compile(pattern, re.IGNORECASE), replacement)
            for pattern, replacement in self.DATE_PATTERNS
        ]
    
    def normalize_text(self, text: str, document_type: str = 'resume') -> NormalizationResult:
        """
        Normalize text by applying various normalization rules.
        
        Args:
            text: Text to normalize
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            NormalizationResult with processed text and statistics
        """
        if not text:
            return NormalizationResult(
                original_text=text,
                normalized_text='',
                numerical_expressions=[],
                abbreviations_expanded=[],
                normalization_stats={}
            )
        
        try:
            normalized_text = text
            numerical_expressions = []
            abbreviations_expanded = []
            
            # Step 1: Normalize experience expressions
            if self.normalize_experience:
                normalized_text, exp_found = self._normalize_experience_expressions(normalized_text)
                numerical_expressions.extend(exp_found)
            
            # Step 2: Normalize numbers and currency
            if self.normalize_numbers:
                normalized_text, num_found = self._normalize_numbers(normalized_text)
                numerical_expressions.extend(num_found)
            
            # Step 3: Normalize dates
            if self.normalize_dates:
                normalized_text, date_found = self._normalize_dates(normalized_text)
                numerical_expressions.extend(date_found)
            
            # Step 4: Expand abbreviations
            if self.expand_abbreviations:
                normalized_text, abbrev_found = self._expand_abbreviations(normalized_text)
                abbreviations_expanded.extend(abbrev_found)
            
            # Step 5: Expand technical acronyms
            if not self.preserve_technical_acronyms:
                normalized_text, tech_found = self._expand_technical_acronyms(normalized_text)
                abbreviations_expanded.extend(tech_found)
            
            # Calculate statistics
            stats = self._calculate_normalization_stats(
                text, normalized_text, numerical_expressions, abbreviations_expanded
            )
            
            return NormalizationResult(
                original_text=text,
                normalized_text=normalized_text,
                numerical_expressions=numerical_expressions,
                abbreviations_expanded=abbreviations_expanded,
                normalization_stats=stats
            )
        
        except Exception as e:
            logger.error(f"Text normalization failed: {e}")
            return NormalizationResult(
                original_text=text,
                normalized_text=text,  # Return original on error
                numerical_expressions=[],
                abbreviations_expanded=[],
                normalization_stats={'error': str(e)}
            )
    
    def _normalize_experience_expressions(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Normalize experience duration expressions."""
        normalized_text = text
        expressions_found = []
        
        for pattern, replacement in self.compiled_experience:
            matches = pattern.finditer(normalized_text)
            for match in matches:
                original = match.group()
                normalized = replacement(match)
                
                expressions_found.append({
                    'type': 'experience',
                    'original': original,
                    'normalized': normalized,
                    'position': match.span()
                })
                
                normalized_text = normalized_text.replace(original, normalized)
        
        return normalized_text, expressions_found
    
    def _normalize_numbers(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Normalize numbers and currency expressions."""
        normalized_text = text
        expressions_found = []
        
        for pattern, replacement in self.compiled_numbers:
            matches = pattern.finditer(normalized_text)
            for match in matches:
                original = match.group()
                normalized = replacement(match)
                
                expressions_found.append({
                    'type': 'number',
                    'original': original,
                    'normalized': normalized,
                    'position': match.span()
                })
                
                normalized_text = normalized_text.replace(original, normalized)
        
        return normalized_text, expressions_found
    
    def _normalize_dates(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Normalize date expressions."""
        normalized_text = text
        expressions_found = []
        
        for pattern, replacement in self.compiled_dates:
            matches = pattern.finditer(normalized_text)
            for match in matches:
                original = match.group()
                normalized = replacement(match)
                
                expressions_found.append({
                    'type': 'date',
                    'original': original,
                    'normalized': normalized,
                    'position': match.span()
                })
                
                normalized_text = normalized_text.replace(original, normalized)
        
        return normalized_text, expressions_found
    
    def _expand_abbreviations(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Expand common abbreviations."""
        normalized_text = text
        abbreviations_found = []
        
        for pattern, expansion in self.compiled_abbreviations.items():
            matches = pattern.finditer(normalized_text)
            for match in matches:
                original = match.group()
                
                # Only expand if it's not part of a larger word
                if self._is_standalone_abbreviation(normalized_text, match.span()):
                    abbreviations_found.append({
                        'type': 'abbreviation',
                        'original': original,
                        'expanded': expansion,
                        'position': match.span()
                    })
                    
                    normalized_text = normalized_text.replace(original, expansion)
        
        return normalized_text, abbreviations_found
    
    def _expand_technical_acronyms(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Expand technical acronyms."""
        normalized_text = text
        acronyms_found = []
        
        for pattern, expansion in self.compiled_technical.items():
            matches = pattern.finditer(normalized_text)
            for match in matches:
                original = match.group()
                
                # Only expand if it's not part of a larger word
                if self._is_standalone_abbreviation(normalized_text, match.span()):
                    acronyms_found.append({
                        'type': 'technical_acronym',
                        'original': original,
                        'expanded': expansion,
                        'position': match.span()
                    })
                    
                    normalized_text = normalized_text.replace(original, expansion)
        
        return normalized_text, acronyms_found
    
    def _is_standalone_abbreviation(self, text: str, span: Tuple[int, int]) -> bool:
        """Check if abbreviation is standalone (not part of larger word)."""
        start, end = span
        
        # Check character before
        if start > 0:
            char_before = text[start - 1]
            if char_before.isalpha():
                return False
        
        # Check character after
        if end < len(text):
            char_after = text[end]
            if char_after.isalpha():
                return False
        
        return True
    
    def _month_to_number(self, month: str) -> str:
        """Convert month name to number."""
        month_map = {
            'jan': '01', 'feb': '02', 'mar': '03', 'apr': '04',
            'may': '05', 'jun': '06', 'jul': '07', 'aug': '08',
            'sep': '09', 'oct': '10', 'nov': '11', 'dec': '12'
        }
        return month_map.get(month.lower()[:3], '01')
    
    def _calculate_normalization_stats(self, original_text: str, normalized_text: str,
                                     numerical_expressions: List[Dict[str, Any]],
                                     abbreviations_expanded: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate normalization statistics."""
        stats = {
            'original_length': len(original_text),
            'normalized_length': len(normalized_text),
            'numerical_expressions_found': len(numerical_expressions),
            'abbreviations_expanded': len(abbreviations_expanded),
            'length_change': len(normalized_text) - len(original_text),
        }
        
        # Categorize numerical expressions
        expression_types = {}
        for expr in numerical_expressions:
            expr_type = expr['type']
            expression_types[expr_type] = expression_types.get(expr_type, 0) + 1
        stats['numerical_expression_types'] = expression_types
        
        # Categorize abbreviations
        abbreviation_types = {}
        for abbrev in abbreviations_expanded:
            abbrev_type = abbrev['type']
            abbreviation_types[abbrev_type] = abbreviation_types.get(abbrev_type, 0) + 1
        stats['abbreviation_types'] = abbreviation_types
        
        return stats
    
    def add_custom_abbreviation(self, abbreviation: str, expansion: str):
        """
        Add a custom abbreviation rule.
        
        Args:
            abbreviation: Abbreviation to expand
            expansion: Full expansion
        """
        self.COMMON_ABBREVIATIONS[abbreviation.lower()] = expansion.lower()
        # Recompile patterns
        self._compile_patterns()
        logger.info(f"Added custom abbreviation: {abbreviation} -> {expansion}")
    
    def add_custom_technical_acronym(self, acronym: str, expansion: str):
        """
        Add a custom technical acronym rule.
        
        Args:
            acronym: Acronym to expand
            expansion: Full expansion
        """
        self.TECHNICAL_ACRONYMS[acronym.lower()] = expansion.lower()
        # Recompile patterns
        self._compile_patterns()
        logger.info(f"Added custom technical acronym: {acronym} -> {expansion}")
    
    def extract_experience_durations(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract experience duration expressions from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of experience duration information
        """
        durations = []
        
        for pattern, replacement in self.compiled_experience:
            matches = pattern.finditer(text)
            for match in matches:
                original = match.group()
                normalized = replacement(match)
                
                # Parse the normalized expression
                years = 0
                months = 0
                
                if 'years' in normalized:
                    year_match = re.search(r'(\d+)', normalized)
                    if year_match:
                        years = int(year_match.group(1))
                
                if 'months' in normalized:
                    month_match = re.search(r'(\d+)', normalized)
                    if month_match:
                        months = int(month_match.group(1))
                
                total_months = years * 12 + months
                
                durations.append({
                    'original': original,
                    'normalized': normalized,
                    'years': years,
                    'months': months,
                    'total_months': total_months,
                    'position': match.span()
                })
        
        return durations
    
    def extract_currency_amounts(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract currency amounts from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of currency amount information
        """
        amounts = []
        
        # Find currency patterns
        currency_pattern = r'\$?(\d+(?:,\d{3})*(?:\.\d{2})?)\s*(?:usd|dollars?)?'
        matches = re.finditer(currency_pattern, text, re.IGNORECASE)
        
        for match in matches:
            amount_str = match.group(1)
            # Remove commas and convert to float
            amount = float(amount_str.replace(',', ''))
            
            amounts.append({
                'original': match.group(),
                'amount': amount,
                'formatted': f"${amount:,.2f}",
                'position': match.span()
            })
        
        return amounts
    
    def batch_normalize(self, texts: List[str], 
                       document_types: List[str] = None) -> List[NormalizationResult]:
        """
        Normalize multiple texts in batch.
        
        Args:
            texts: List of texts to normalize
            document_types: List of document types (optional)
            
        Returns:
            List of NormalizationResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.normalize_text(text, doc_type)
            results.append(result)
        
        return results
