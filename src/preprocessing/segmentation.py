"""
Text Segmentation Module for Text Preprocessing

Handles sentence and section segmentation for resumes and job descriptions.
Preserves structural cues and maintains semantic coherence.
"""

import re
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import logging
from datetime import datetime

# spaCy imports
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class SegmentationResult:
    """Data class for text segmentation results"""
    original_text: str
    sentences: List[str]
    sections: Dict[str, List[str]]
    structural_elements: List[Dict[str, Any]]
    segmentation_stats: Dict[str, int]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

@dataclass
class StructuralElement:
    """Data class for structural elements"""
    element_type: str  # 'header', 'bullet', 'list', 'paragraph'
    content: str
    level: int  # hierarchy level
    position: int  # position in document
    metadata: Dict[str, Any] = None

class TextSegmenter:
    """
    Advanced text segmenter for resume and job description preprocessing.
    
    Features:
    - Sentence boundary detection
    - Section identification and segmentation
    - Structural element preservation
    - Bullet point and list handling
    - Header detection and hierarchy
    - Context-aware segmentation
    - spaCy and rule-based approaches
    """
    
    # Resume section patterns
    RESUME_SECTION_PATTERNS = {
        'contact': [
            r'(?i)^(contact|personal information|profile|about me)\s*[:\-]?$',
            r'(?i)^(email|phone|address|linkedin|github)\s*[:\-]?$',
        ],
        'summary': [
            r'(?i)^(summary|objective|profile|about|professional summary|executive summary)\s*[:\-]?$',
            r'(?i)^(career summary|professional overview)\s*[:\-]?$',
        ],
        'experience': [
            r'(?i)^(experience|work experience|employment|professional experience|career)\s*[:\-]?$',
            r'(?i)^(work history|job history|employment history)\s*[:\-]?$',
            r'(?i)^(professional background|career overview)\s*[:\-]?$',
        ],
        'education': [
            r'(?i)^(education|academic|qualification|degree|educational background)\s*[:\-]?$',
            r'(?i)^(university|college|school|academic qualification)\s*[:\-]?$',
        ],
        'skills': [
            r'(?i)^(skills|technical skills|competencies|expertise|technical expertise)\s*[:\-]?$',
            r'(?i)^(technologies|tools|programming languages|core competencies)\s*[:\-]?$',
        ],
        'projects': [
            r'(?i)^(projects|portfolio|work samples|project experience)\s*[:\-]?$',
            r'(?i)^(personal projects|academic projects)\s*[:\-]?$',
        ],
        'certifications': [
            r'(?i)^(certifications|certificates|credentials|professional certifications)\s*[:\-]?$',
        ],
        'languages': [
            r'(?i)^(languages|language proficiency|spoken languages)\s*[:\-]?$',
        ],
        'interests': [
            r'(?i)^(interests|hobbies|activities|personal interests)\s*[:\-]?$',
        ],
    }
    
    # Job description section patterns
    JD_SECTION_PATTERNS = {
        'job_title': [
            r'(?i)^(job title|position|role|job title:|position:|role:)\s*',
        ],
        'company_info': [
            r'(?i)^(company|organization|about us|company overview)\s*[:\-]?$',
            r'(?i)^(about the company|company profile)\s*[:\-]?$',
        ],
        'job_summary': [
            r'(?i)^(summary|overview|introduction|position summary)\s*[:\-]?$',
            r'(?i)^(about the role|role overview|job overview)\s*[:\-]?$',
        ],
        'responsibilities': [
            r'(?i)^(responsibilities|duties|what you\'ll do|key responsibilities)\s*[:\-]?$',
            r'(?i)^(day-to-day responsibilities|role responsibilities)\s*[:\-]?$',
        ],
        'requirements': [
            r'(?i)^(requirements|qualifications|what we\'re looking for)\s*[:\-]?$',
            r'(?i)^(must have|required skills|essential requirements)\s*[:\-]?$',
        ],
        'skills': [
            r'(?i)^(skills|technical skills|technologies|required skills)\s*[:\-]?$',
            r'(?i)^(skill requirements|technical requirements)\s*[:\-]?$',
        ],
        'experience': [
            r'(?i)^(experience|work experience|professional experience)\s*[:\-]?$',
            r'(?i)^(years of experience|experience level|required experience)\s*[:\-]?$',
        ],
        'education': [
            r'(?i)^(education|educational requirements|degree|qualification)\s*[:\-]?$',
            r'(?i)^(academic requirements|educational background)\s*[:\-]?$',
        ],
        'benefits': [
            r'(?i)^(benefits|perks|what we offer|compensation and benefits)\s*[:\-]?$',
            r'(?i)^(salary|compensation|pay|remuneration)\s*[:\-]?$',
        ],
        'location': [
            r'(?i)^(location|work location|where|work arrangement)\s*[:\-]?$',
            r'(?i)^(remote|onsite|hybrid|work from home)\s*[:\-]?$',
        ],
    }
    
    # Structural element patterns
    BULLET_PATTERNS = [
        r'^[\s]*[-•*]\s+',  # Bullet points
        r'^[\s]*[▪▫◦‣⁃]\s+',  # Various bullet characters
        r'^[\s]*[→➔➤➨]\s+',  # Arrow bullets
    ]
    
    LIST_PATTERNS = [
        r'^[\s]*\d+[\.\)]\s+',  # Numbered lists (1. or 1))
        r'^[\s]*[a-zA-Z][\.\)]\s+',  # Lettered lists (a. or a))
        r'^[\s]*\([a-zA-Z\d]\)[\s]*',  # Parenthesized lists ((a) or (1))
        r'^[\s]*[ivxlcdm]+[\.\)]\s+',  # Roman numerals
    ]
    
    # Header patterns (different levels)
    HEADER_PATTERNS = {
        1: [  # Main headers
            r'^[A-Z][A-Z\s]+:$',  # ALL CAPS with colon
            r'^[A-Z][A-Z\s]{3,}$',  # ALL CAPS, 3+ chars
        ],
        2: [  # Sub-headers
            r'^[A-Z][a-zA-Z\s]+:$',  # Title case with colon
            r'^[A-Z][a-zA-Z\s]{3,}:$',  # Title case, 3+ chars with colon
        ],
        3: [  # Minor headers
            r'^[A-Z][a-z]+\s*[-–—]\s*[A-Z][a-z]+',  # Title case with dash
        ]
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize text segmenter with configuration.
        
        Args:
            config: Configuration dictionary for segmentation options
        """
        self.config = config or {}
        self.use_spacy = self.config.get('use_spacy', True)
        self.spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
        self.preserve_structure = self.config.get('preserve_structure', True)
        self.min_sentence_length = self.config.get('min_sentence_length', 5)
        self.max_sentence_length = self.config.get('max_sentence_length', 500)
        
        # Initialize NLP model
        self.nlp = None
        if self.use_spacy and SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(self.spacy_model)
                logger.info(f"Loaded spaCy model: {self.spacy_model}")
            except OSError:
                logger.warning(f"spaCy model {self.spacy_model} not found, using rule-based segmentation")
                self.nlp = None
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info(f"TextSegmenter initialized with {'spaCy' if self.nlp else 'rule-based'} segmentation")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
        # Compile section patterns
        self.compiled_resume_sections = {}
        for section, patterns in self.RESUME_SECTION_PATTERNS.items():
            self.compiled_resume_sections[section] = [
                re.compile(pattern, re.MULTILINE) for pattern in patterns
            ]
        
        self.compiled_jd_sections = {}
        for section, patterns in self.JD_SECTION_PATTERNS.items():
            self.compiled_jd_sections[section] = [
                re.compile(pattern, re.MULTILINE) for pattern in patterns
            ]
        
        # Compile structural patterns
        self.compiled_bullets = [
            re.compile(pattern, re.MULTILINE) for pattern in self.BULLET_PATTERNS
        ]
        
        self.compiled_lists = [
            re.compile(pattern, re.MULTILINE) for pattern in self.LIST_PATTERNS
        ]
        
        self.compiled_headers = {}
        for level, patterns in self.HEADER_PATTERNS.items():
            self.compiled_headers[level] = [
                re.compile(pattern, re.MULTILINE) for pattern in patterns
            ]
    
    def segment_text(self, text: str, document_type: str = 'resume') -> SegmentationResult:
        """
        Segment text into sentences and sections.
        
        Args:
            text: Text to segment
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            SegmentationResult with sentences, sections, and structural elements
        """
        if not text:
            return SegmentationResult(
                original_text=text,
                sentences=[],
                sections={},
                structural_elements=[],
                segmentation_stats={}
            )
        
        try:
            # Step 1: Identify structural elements
            structural_elements = self._identify_structural_elements(text)
            
            # Step 2: Segment into sections
            sections = self._segment_into_sections(text, document_type)
            
            # Step 3: Segment into sentences
            sentences = self._segment_into_sentences(text)
            
            # Step 4: Calculate statistics
            stats = self._calculate_segmentation_stats(text, sentences, sections, structural_elements)
            
            return SegmentationResult(
                original_text=text,
                sentences=sentences,
                sections=sections,
                structural_elements=structural_elements,
                segmentation_stats=stats
            )
        
        except Exception as e:
            logger.error(f"Text segmentation failed: {e}")
            return SegmentationResult(
                original_text=text,
                sentences=text.split('. '),  # Fallback segmentation
                sections={'general': text.split('\n\n')},
                structural_elements=[],
                segmentation_stats={'error': str(e)}
            )
    
    def _identify_structural_elements(self, text: str) -> List[Dict[str, Any]]:
        """Identify structural elements in text."""
        elements = []
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            element = self._classify_line(line, i)
            if element:
                elements.append(element)
        
        return elements
    
    def _classify_line(self, line: str, position: int) -> Optional[Dict[str, Any]]:
        """Classify a line as a structural element."""
        # Check for headers
        for level, patterns in self.compiled_headers.items():
            for pattern in patterns:
                if pattern.match(line):
                    return {
                        'element_type': 'header',
                        'content': line,
                        'level': level,
                        'position': position,
                        'metadata': {'pattern_matched': pattern.pattern}
                    }
        
        # Check for bullet points
        for pattern in self.compiled_bullets:
            if pattern.match(line):
                return {
                    'element_type': 'bullet',
                    'content': line,
                    'level': 1,
                    'position': position,
                    'metadata': {'pattern_matched': pattern.pattern}
                }
        
        # Check for list items
        for pattern in self.compiled_lists:
            if pattern.match(line):
                return {
                    'element_type': 'list',
                    'content': line,
                    'level': 1,
                    'position': position,
                    'metadata': {'pattern_matched': pattern.pattern}
                }
        
        # Check if it's a regular paragraph
        if len(line) > 10:  # Minimum length for paragraph
            return {
                'element_type': 'paragraph',
                'content': line,
                'level': 0,
                'position': position,
                'metadata': {}
            }
        
        return None
    
    def _segment_into_sections(self, text: str, document_type: str) -> Dict[str, List[str]]:
        """Segment text into logical sections."""
        if document_type == 'resume':
            section_patterns = self.compiled_resume_sections
        else:
            section_patterns = self.compiled_jd_sections
        
        sections = {}
        lines = text.split('\n')
        current_section = 'general'
        current_content = []
        
        for line in lines:
            line_stripped = line.strip()
            
            # Check if this line matches any section pattern
            section_found = None
            for section_name, patterns in section_patterns.items():
                for pattern in patterns:
                    if pattern.match(line_stripped):
                        section_found = section_name
                        break
                if section_found:
                    break
            
            if section_found:
                # Save previous section if it has content
                if current_content:
                    sections[current_section] = current_content
                    current_content = []
                
                # Start new section
                current_section = section_found
                current_content.append(line_stripped)
            elif line_stripped:
                current_content.append(line_stripped)
        
        # Save last section
        if current_content:
            sections[current_section] = current_content
        
        return sections
    
    def _segment_into_sentences(self, text: str) -> List[str]:
        """Segment text into sentences."""
        if self.nlp:
            return self._segment_with_spacy(text)
        else:
            return self._segment_with_rules(text)
    
    def _segment_with_spacy(self, text: str) -> List[str]:
        """Segment sentences using spaCy."""
        doc = self.nlp(text)
        sentences = []
        
        for sent in doc.sents:
            sentence = sent.text.strip()
            
            # Filter by length
            if (self.min_sentence_length <= len(sentence) <= self.max_sentence_length and
                len(sentence.split()) >= 2):  # Minimum 2 words
                sentences.append(sentence)
        
        return sentences
    
    def _segment_with_rules(self, text: str) -> List[str]:
        """Segment sentences using rule-based approach."""
        # Split on common sentence endings
        sentence_endings = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_endings, text)
        
        filtered_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            
            # Filter by length and content
            if (self.min_sentence_length <= len(sentence) <= self.max_sentence_length and
                len(sentence.split()) >= 2 and
                not re.match(r'^[\d\W\s]+$', sentence)):  # Not just numbers/symbols
                filtered_sentences.append(sentence)
        
        return filtered_sentences
    
    def _calculate_segmentation_stats(self, text: str, sentences: List[str], 
                                    sections: Dict[str, List[str]], 
                                    structural_elements: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate segmentation statistics."""
        stats = {
            'total_characters': len(text),
            'total_words': len(text.split()),
            'total_sentences': len(sentences),
            'total_sections': len(sections),
            'total_structural_elements': len(structural_elements),
        }
        
        # Sentence statistics
        if sentences:
            sentence_lengths = [len(s.split()) for s in sentences]
            stats.update({
                'avg_sentence_length': sum(sentence_lengths) / len(sentence_lengths),
                'min_sentence_length': min(sentence_lengths),
                'max_sentence_length': max(sentence_lengths),
            })
        
        # Section statistics
        section_counts = {}
        for section_name, content in sections.items():
            section_counts[section_name] = len(content)
        stats['section_counts'] = section_counts
        
        # Structural element statistics
        element_counts = {}
        for element in structural_elements:
            element_type = element['element_type']
            element_counts[element_type] = element_counts.get(element_type, 0) + 1
        stats['structural_element_counts'] = element_counts
        
        return stats
    
    def get_section_hierarchy(self, sections: Dict[str, List[str]]) -> List[Dict[str, Any]]:
        """
        Get hierarchical structure of sections.
        
        Args:
            sections: Dictionary of sections
            
        Returns:
            List of sections with hierarchy information
        """
        hierarchy = []
        
        # Define section order for resumes
        resume_order = [
            'contact', 'summary', 'experience', 'education', 'skills',
            'projects', 'certifications', 'languages', 'interests'
        ]
        
        # Define section order for job descriptions
        jd_order = [
            'job_title', 'company_info', 'job_summary', 'responsibilities',
            'requirements', 'skills', 'experience', 'education', 'benefits', 'location'
        ]
        
        # Determine order based on available sections
        available_sections = list(sections.keys())
        
        if 'experience' in available_sections:
            order = resume_order
        else:
            order = jd_order
        
        # Create hierarchy
        for section_name in order:
            if section_name in sections:
                hierarchy.append({
                    'name': section_name,
                    'content': sections[section_name],
                    'level': order.index(section_name) + 1,
                    'size': len(sections[section_name])
                })
        
        # Add any remaining sections
        for section_name in available_sections:
            if section_name not in [h['name'] for h in hierarchy]:
                hierarchy.append({
                    'name': section_name,
                    'content': sections[section_name],
                    'level': len(hierarchy) + 1,
                    'size': len(sections[section_name])
                })
        
        return hierarchy
    
    def extract_bullet_points(self, text: str) -> List[str]:
        """
        Extract bullet points from text.
        
        Args:
            text: Text to extract bullets from
            
        Returns:
            List of bullet point contents
        """
        bullets = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Check if line is a bullet point
            for pattern in self.compiled_bullets:
                if pattern.match(line):
                    # Remove bullet marker
                    bullet_content = pattern.sub('', line).strip()
                    if bullet_content:
                        bullets.append(bullet_content)
                    break
        
        return bullets
    
    def extract_numbered_lists(self, text: str) -> List[List[str]]:
        """
        Extract numbered lists from text.
        
        Args:
            text: Text to extract lists from
            
        Returns:
            List of lists, each representing a numbered list
        """
        lists = []
        current_list = []
        lines = text.split('\n')
        
        for line in lines:
            line = line.strip()
            
            # Check if line is a list item
            is_list_item = False
            for pattern in self.compiled_lists:
                if pattern.match(line):
                    is_list_item = True
                    # Remove list marker
                    list_content = pattern.sub('', line).strip()
                    if list_content:
                        current_list.append(list_content)
                    break
            
            if not is_list_item and current_list:
                # End of current list
                if len(current_list) > 1:  # Only keep lists with multiple items
                    lists.append(current_list)
                current_list = []
        
        # Add final list if exists
        if len(current_list) > 1:
            lists.append(current_list)
        
        return lists
    
    def get_sentence_boundaries(self, text: str) -> List[Tuple[int, int]]:
        """
        Get sentence boundaries as character positions.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of (start, end) tuples for each sentence
        """
        if self.nlp:
            doc = self.nlp(text)
            boundaries = [(sent.start_char, sent.end_char) for sent in doc.sents]
        else:
            # Rule-based approach
            boundaries = []
            sentences = self._segment_with_rules(text)
            current_pos = 0
            
            for sentence in sentences:
                start = text.find(sentence, current_pos)
                if start != -1:
                    end = start + len(sentence)
                    boundaries.append((start, end))
                    current_pos = end
        
        return boundaries
    
    def batch_segment(self, texts: List[str], 
                     document_types: List[str] = None) -> List[SegmentationResult]:
        """
        Segment multiple texts in batch.
        
        Args:
            texts: List of texts to segment
            document_types: List of document types (optional)
            
        Returns:
            List of SegmentationResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.segment_text(text, doc_type)
            results.append(result)
        
        return results
