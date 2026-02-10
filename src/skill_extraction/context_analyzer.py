"""
Skill Context Analyzer Module for Skill Extraction

Analyzes the context of extracted skills to determine relevance, importance,
and appropriate categorization within the document structure.
"""

import re
from typing import Dict, List, Optional, Tuple, Set, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
import logging
from collections import defaultdict, Counter

# spaCy imports
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

from .taxonomy import SkillTaxonomy, SkillEntry, SkillCategory

logger = logging.getLogger(__name__)

@dataclass
class ContextAnalysis:
    """Represents context analysis for a skill"""
    skill_name: str
    context_type: str  # 'experience', 'education', 'skills_section', 'requirements', etc.
    relevance_score: float
    importance_level: str  # 'high', 'medium', 'low'
    context_keywords: List[str]
    surrounding_skills: List[str]
    section_position: int
    sentence_position: int
    document_section: str
    confidence_boost: float
    contextual_evidence: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class ContextResult:
    """Result of context analysis for multiple skills"""
    original_text: str
    document_type: str
    context_analyses: List[ContextAnalysis]
    section_mapping: Dict[str, List[str]]
    processing_stats: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class SkillContextAnalyzer:
    """
    Advanced skill context analyzer for determining relevance and importance.
    
    Features:
    - Document section identification
    - Context type classification
    - Relevance scoring
    - Importance level determination
    - Surrounding skill analysis
    - Section-based confidence boosting
    - Contextual evidence extraction
    - Document type-specific analysis
    """
    
    # Document section patterns for resumes
    RESUME_SECTION_PATTERNS = {
        'experience': [
            r'(?i)^(?:experience|work experience|employment|professional experience|career)\s*[:\-]?$',
            r'(?i)^(?:work history|job history|employment history)\s*[:\-]?$',
        ],
        'education': [
            r'(?i)^(?:education|academic|qualification|degree|educational background)\s*[:\-]?$',
            r'(?i)^(?:university|college|school|academic qualification)\s*[:\-]?$',
        ],
        'skills': [
            r'(?i)^(?:skills|technical skills|competencies|expertise|technical expertise)\s*[:\-]?$',
            r'(?i)^(?:technologies|tools|programming languages|core competencies)\s*[:\-]?$',
        ],
        'projects': [
            r'(?i)^(?:projects|portfolio|work samples|project experience)\s*[:\-]?$',
            r'(?i)^(?:personal projects|academic projects)\s*[:\-]?$',
        ],
        'certifications': [
            r'(?i)^(?:certifications|certificates|credentials|professional certifications)\s*[:\-]?$',
        ],
        'summary': [
            r'(?i)^(?:summary|objective|profile|about|professional summary)\s*[:\-]?$',
            r'(?i)^(?:career summary|professional overview)\s*[:\-]?$',
        ],
    }
    
    # Document section patterns for job descriptions
    JD_SECTION_PATTERNS = {
        'requirements': [
            r'(?i)^(?:requirements|qualifications|what we\'re looking for)\s*[:\-]?$',
            r'(?i)^(?:must have|required skills|essential requirements)\s*[:\-]?$',
        ],
        'responsibilities': [
            r'(?i)^(?:responsibilities|duties|what you\'ll do|key responsibilities)\s*[:\-]?$',
            r'(?i)^(?:day-to-day responsibilities|role responsibilities)\s*[:\-]?$',
        ],
        'skills': [
            r'(?i)^(?:skills|technical skills|technologies|required skills)\s*[:\-]?$',
            r'(?i)^(?:skill requirements|technical requirements)\s*[:\-]?$',
        ],
        'experience': [
            r'(?i)^(?:experience|work experience|professional experience)\s*[:\-]?$',
            r'(?i)^(?:years of experience|experience level|required experience)\s*[:\-]?$',
        ],
        'education': [
            r'(?i)^(?:education|educational requirements|degree|qualification)\s*[:\-]?$',
            r'(?i)^(?:academic requirements|educational background)\s*[:\-]?$',
        ],
        'benefits': [
            r'(?i)^(?:benefits|perks|what we offer|compensation and benefits)\s*[:\-]?$',
        ],
        'company_info': [
            r'(?i)^(?:company|organization|about us|company overview)\s*[:\-]?$',
        ],
    }
    
    # Context indicators for different context types
    CONTEXT_INDICATORS = {
        'experience': [
            'years of experience', 'worked with', 'developed', 'implemented', 'managed',
            'led', 'created', 'built', 'designed', 'architected', 'maintained',
            'responsible for', 'handled', 'oversaw', 'coordinated'
        ],
        'education': [
            'degree in', 'studied', 'learned', 'coursework', 'academic', 'university',
            'college', 'education', 'certified', 'training', 'bootcamp'
        ],
        'skills_section': [
            'skills:', 'technologies:', 'tools:', 'proficient in', 'expert in',
            'knowledge of', 'familiar with', 'experience with'
        ],
        'requirements': [
            'required', 'must have', 'need', 'essential', 'mandatory',
            'qualifications', 'prerequisites', 'background in'
        ],
        'projects': [
            'project', 'developed', 'built', 'created', 'implemented',
            'prototype', 'demo', 'application', 'system'
        ],
    }
    
    # Importance indicators
    HIGH_IMPORTANCE_INDICATORS = [
        'expert', 'advanced', 'senior', 'lead', 'principal', 'architect',
        'specialized', 'deep', 'extensive', 'strong', 'excellent', 'master'
    ]
    
    MEDIUM_IMPORTANCE_INDICATORS = [
        'intermediate', 'proficient', 'experienced', 'skilled', 'competent',
        'good', 'solid', 'adequate', 'comfortable'
    ]
    
    LOW_IMPORTANCE_INDICATORS = [
        'basic', 'beginner', 'junior', 'entry', 'familiar', 'some',
        'limited', 'introductory', 'learning'
    ]
    
    def __init__(self, taxonomy: SkillTaxonomy, config: Optional[Dict] = None):
        """
        Initialize skill context analyzer.
        
        Args:
            taxonomy: SkillTaxonomy instance
            config: Configuration dictionary
        """
        self.taxonomy = taxonomy
        self.config = config or {}
        
        # Configuration options
        self.enable_section_analysis = self.config.get('enable_section_analysis', True)
        self.enable_context_classification = self.config.get('enable_context_classification', True)
        self.enable_importance_detection = self.config.get('enable_importance_detection', True)
        self.enable_surrounding_analysis = self.config.get('enable_surrounding_analysis', True)
        self.context_window_size = self.config.get('context_window_size', 100)
        self.min_relevance_threshold = self.config.get('min_relevance_threshold', 0.3)
        self.spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
        
        # Initialize NLP components
        self.nlp = None
        if SPACY_AVAILABLE and self.enable_context_classification:
            try:
                self.nlp = spacy.load(self.spacy_model)
                logger.info(f"Loaded spaCy model: {self.spacy_model}")
            except OSError:
                logger.warning(f"spaCy model {self.spacy_model} not found, using rule-based analysis")
                self.enable_context_classification = False
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info("SkillContextAnalyzer initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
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
    
    def analyze_context(self, text: str, skills: List[str], document_type: str = 'resume') -> ContextResult:
        """
        Analyze context for extracted skills.
        
        Args:
            text: Original document text
            skills: List of extracted skills
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            ContextResult with context analyses
        """
        if not text or not skills:
            return ContextResult(
                original_text=text,
                document_type=document_type,
                context_analyses=[],
                section_mapping={},
                processing_stats={'error': 'Empty text or skills provided'}
            )
        
        try:
            # Step 1: Identify document sections
            section_mapping = self._identify_sections(text, document_type)
            
            # Step 2: Analyze context for each skill
            context_analyses = []
            
            for skill in skills:
                analysis = self._analyze_skill_context(skill, text, section_mapping, document_type)
                if analysis:
                    context_analyses.append(analysis)
            
            # Step 3: Calculate statistics
            stats = self._calculate_analysis_stats(context_analyses, section_mapping)
            
            return ContextResult(
                original_text=text,
                document_type=document_type,
                context_analyses=context_analyses,
                section_mapping=section_mapping,
                processing_stats=stats
            )
        
        except Exception as e:
            logger.error(f"Context analysis failed: {e}")
            return ContextResult(
                original_text=text,
                document_type=document_type,
                context_analyses=[],
                section_mapping={},
                processing_stats={'error': str(e)}
            )
    
    def _identify_sections(self, text: str, document_type: str) -> Dict[str, List[str]]:
        """Identify document sections and their content."""
        if document_type == 'resume':
            section_patterns = self.compiled_resume_sections
        else:
            section_patterns = self.compiled_jd_sections
        
        sections = defaultdict(list)
        lines = text.split('\n')
        current_section = 'general'
        current_content = []
        
        for i, line in enumerate(lines):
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
                    sections[current_section].extend(current_content)
                    current_content = []
                
                # Start new section
                current_section = section_found
                current_content.append(line_stripped)
            elif line_stripped:
                current_content.append(line_stripped)
        
        # Save last section
        if current_content:
            sections[current_section].extend(current_content)
        
        return dict(sections)
    
    def _analyze_skill_context(self, skill: str, text: str, section_mapping: Dict[str, List[str]], 
                              document_type: str) -> Optional[ContextAnalysis]:
        """Analyze context for a specific skill."""
        # Find all occurrences of the skill in text
        skill_positions = self._find_skill_positions(skill, text)
        
        if not skill_positions:
            return None
        
        # Analyze each occurrence and combine results
        best_analysis = None
        best_relevance = 0.0
        
        for position in skill_positions:
            analysis = self._analyze_skill_at_position(skill, position, text, section_mapping, document_type)
            if analysis and analysis.relevance_score > best_relevance:
                best_analysis = analysis
                best_relevance = analysis.relevance_score
        
        return best_analysis
    
    def _find_skill_positions(self, skill: str, text: str) -> List[Tuple[int, int]]:
        """Find all positions of a skill in text."""
        positions = []
        
        # Exact match
        pattern = re.compile(r'\b' + re.escape(skill) + r'\b', re.IGNORECASE)
        for match in pattern.finditer(text):
            positions.append((match.start(), match.end()))
        
        # Check for variations using taxonomy
        if self.taxonomy:
            skill_entry = self.taxonomy.get_skill(skill)
            if skill_entry:
                # Check synonyms
                for synonym in skill_entry.synonyms:
                    synonym_pattern = re.compile(r'\b' + re.escape(synonym) + r'\b', re.IGNORECASE)
                    for match in synonym_pattern.finditer(text):
                        positions.append((match.start(), match.end()))
        
        return positions
    
    def _analyze_skill_at_position(self, skill: str, position: Tuple[int, int], text: str,
                                  section_mapping: Dict[str, List[str]], document_type: str) -> ContextAnalysis:
        """Analyze skill context at a specific position."""
        start, end = position
        
        # Get context window
        context_start = max(0, start - self.context_window_size)
        context_end = min(len(text), end + self.context_window_size)
        context_text = text[context_start:context_end]
        
        # Determine document section
        document_section = self._determine_document_section(position, section_mapping)
        
        # Classify context type
        context_type = self._classify_context_type(context_text, document_section, document_type)
        
        # Calculate relevance score
        relevance_score = self._calculate_relevance_score(skill, context_text, context_type, document_section)
        
        # Determine importance level
        importance_level = self._determine_importance_level(context_text)
        
        # Extract context keywords
        context_keywords = self._extract_context_keywords(context_text)
        
        # Find surrounding skills
        surrounding_skills = self._find_surrounding_skills(skill, context_text)
        
        # Calculate position metrics
        section_position = self._calculate_section_position(position, section_mapping)
        sentence_position = self._calculate_sentence_position(position, text)
        
        # Calculate confidence boost
        confidence_boost = self._calculate_confidence_boost(context_type, importance_level, document_section)
        
        # Extract contextual evidence
        contextual_evidence = self._extract_contextual_evidence(context_text, skill)
        
        return ContextAnalysis(
            skill_name=skill,
            context_type=context_type,
            relevance_score=relevance_score,
            importance_level=importance_level,
            context_keywords=context_keywords,
            surrounding_skills=surrounding_skills,
            section_position=section_position,
            sentence_position=sentence_position,
            document_section=document_section,
            confidence_boost=confidence_boost,
            contextual_evidence=contextual_evidence
        )
    
    def _determine_document_section(self, position: Tuple[int, int], section_mapping: Dict[str, List[str]]) -> str:
        """Determine which document section a position falls in."""
        char_position = position[0]
        
        # Calculate cumulative character positions for each section
        cumulative_position = 0
        for section_name, content_lines in section_mapping.items():
            section_length = sum(len(line) + 1 for line in content_lines)  # +1 for newline
            
            if cumulative_position <= char_position < cumulative_position + section_length:
                return section_name
            
            cumulative_position += section_length
        
        return 'general'
    
    def _classify_context_type(self, context_text: str, document_section: str, document_type: str) -> str:
        """Classify the type of context."""
        context_lower = context_text.lower()
        
        # Check for context indicators
        for context_type, indicators in self.CONTEXT_INDICATORS.items():
            for indicator in indicators:
                if indicator in context_lower:
                    return context_type
        
        # Use document section as fallback
        section_context_mapping = {
            'experience': 'experience',
            'education': 'education',
            'skills': 'skills_section',
            'requirements': 'requirements',
            'projects': 'projects',
            'certifications': 'education',
            'summary': 'experience'
        }
        
        return section_context_mapping.get(document_section, 'general')
    
    def _calculate_relevance_score(self, skill: str, context_text: str, context_type: str, 
                                  document_section: str) -> float:
        """Calculate relevance score for skill in context."""
        score = 0.5  # Base score
        
        # Boost based on context type
        context_type_boosts = {
            'skills_section': 0.4,
            'requirements': 0.4,
            'experience': 0.3,
            'projects': 0.3,
            'education': 0.2,
            'general': 0.1
        }
        score += context_type_boosts.get(context_type, 0.1)
        
        # Boost based on document section
        section_boosts = {
            'skills': 0.3,
            'requirements': 0.3,
            'experience': 0.2,
            'projects': 0.2,
            'education': 0.1,
            'summary': 0.1
        }
        score += section_boosts.get(document_section, 0.0)
        
        # Boost for context keywords
        context_lower = context_text.lower()
        if any(keyword in context_lower for keyword in ['proficient', 'expert', 'skilled', 'experienced']):
            score += 0.2
        
        # Boost for specific skill mentions
        if self.taxonomy:
            skill_entry = self.taxonomy.get_skill(skill)
            if skill_entry:
                # Check if context keywords are present
                keyword_matches = sum(1 for keyword in skill_entry.context_keywords 
                                     if keyword.lower() in context_lower)
                score += min(keyword_matches * 0.1, 0.3)
        
        return min(score, 1.0)
    
    def _determine_importance_level(self, context_text: str) -> str:
        """Determine importance level from context."""
        context_lower = context_text.lower()
        
        # Check for high importance indicators
        if any(indicator in context_lower for indicator in self.HIGH_IMPORTANCE_INDICATORS):
            return 'high'
        
        # Check for medium importance indicators
        if any(indicator in context_lower for indicator in self.MEDIUM_IMPORTANCE_INDICATORS):
            return 'medium'
        
        # Check for low importance indicators
        if any(indicator in context_lower for indicator in self.LOW_IMPORTANCE_INDICATORS):
            return 'low'
        
        # Default to medium
        return 'medium'
    
    def _extract_context_keywords(self, context_text: str) -> List[str]:
        """Extract relevant keywords from context."""
        keywords = []
        context_lower = context_text.lower()
        
        # Extract from all context indicators
        all_indicators = []
        for indicators in self.CONTEXT_INDICATORS.values():
            all_indicators.extend(indicators)
        
        for indicator in all_indicators:
            if indicator in context_lower:
                keywords.append(indicator)
        
        # Add importance indicators
        all_importance = (self.HIGH_IMPORTANCE_INDICATORS + 
                         self.MEDIUM_IMPORTANCE_INDICATORS + 
                         self.LOW_IMPORTANCE_INDICATORS)
        
        for indicator in all_importance:
            if indicator in context_lower:
                keywords.append(indicator)
        
        return list(set(keywords))
    
    def _find_surrounding_skills(self, skill: str, context_text: str) -> List[str]:
        """Find other skills mentioned in the context."""
        surrounding_skills = []
        
        if self.taxonomy:
            # Look for other known skills in context
            for skill_name in self.taxonomy.skills.keys():
                if skill_name.lower() != skill.lower():
                    pattern = re.compile(r'\b' + re.escape(skill_name) + r'\b', re.IGNORECASE)
                    if pattern.search(context_text):
                        surrounding_skills.append(skill_name)
        
        return surrounding_skills[:5]  # Limit to top 5
    
    def _calculate_section_position(self, position: Tuple[int, int], section_mapping: Dict[str, List[str]]) -> int:
        """Calculate relative position within section (0-1)."""
        char_position = position[0]
        cumulative_position = 0
        section_start = 0
        section_end = 0
        
        for section_name, content_lines in section_mapping.items():
            section_length = sum(len(line) + 1 for line in content_lines)
            section_end = cumulative_position + section_length
            
            if section_start <= char_position < section_end:
                if section_length > 0:
                    return (char_position - section_start) / section_length
                break
            
            section_start = cumulative_position
            cumulative_position = section_end
        
        return 0.5  # Default to middle
    
    def _calculate_sentence_position(self, position: Tuple[int, int], text: str) -> int:
        """Calculate position within sentence (word index)."""
        if not self.nlp:
            return 0
        
        # Find the sentence containing the position
        doc = self.nlp(text)
        for sent in doc.sents:
            if sent.start_char <= position[0] <= sent.end_char:
                # Count words before the skill in this sentence
                skill_char_start = position[0]
                words_before = 0
                
                for token in sent:
                    if token.idx < skill_char_start:
                        words_before += 1
                    else:
                        break
                
                return words_before
        
        return 0
    
    def _calculate_confidence_boost(self, context_type: str, importance_level: str, 
                                   document_section: str) -> float:
        """Calculate confidence boost based on context analysis."""
        boost = 0.0
        
        # Boost based on context type
        context_boosts = {
            'skills_section': 0.2,
            'requirements': 0.2,
            'experience': 0.15,
            'projects': 0.15,
            'education': 0.1,
            'general': 0.05
        }
        boost += context_boosts.get(context_type, 0.05)
        
        # Boost based on importance level
        importance_boosts = {
            'high': 0.2,
            'medium': 0.1,
            'low': 0.05
        }
        boost += importance_boosts.get(importance_level, 0.1)
        
        # Boost based on document section
        section_boosts = {
            'skills': 0.15,
            'requirements': 0.15,
            'experience': 0.1,
            'projects': 0.1,
            'education': 0.05
        }
        boost += section_boosts.get(document_section, 0.05)
        
        return boost
    
    def _extract_contextual_evidence(self, context_text: str, skill: str) -> List[str]:
        """Extract specific evidence phrases from context."""
        evidence = []
        
        # Look for evidence patterns
        evidence_patterns = [
            r'(?:proficient|expert|skilled|experienced)\s+in\s+' + re.escape(skill),
            r'(?:developed|implemented|used|worked\s+with)\s+' + re.escape(skill),
            re.escape(skill) + r'\s+(?:experience|knowledge|skills?)',
            r'(?:years?\s+of\s+)?(?:experience\s+with|knowledge\s+of)\s+' + re.escape(skill),
        ]
        
        for pattern in evidence_patterns:
            matches = re.findall(pattern, context_text, re.IGNORECASE)
            evidence.extend(matches)
        
        return evidence[:3]  # Limit to top 3 pieces of evidence
    
    def _calculate_analysis_stats(self, analyses: List[ContextAnalysis], 
                                 section_mapping: Dict[str, List[str]]) -> Dict[str, Any]:
        """Calculate analysis statistics."""
        if not analyses:
            return {}
        
        stats = {
            'total_skills_analyzed': len(analyses),
            'sections_identified': len(section_mapping),
            'context_types': {},
            'importance_levels': {},
            'average_relevance_score': 0.0,
            'average_confidence_boost': 0.0,
            'skills_per_section': {}
        }
        
        # Count context types
        for analysis in analyses:
            context_type = analysis.context_type
            stats['context_types'][context_type] = stats['context_types'].get(context_type, 0) + 1
        
        # Count importance levels
        for analysis in analyses:
            importance = analysis.importance_level
            stats['importance_levels'][importance] = stats['importance_levels'].get(importance, 0) + 1
        
        # Calculate averages
        stats['average_relevance_score'] = sum(a.relevance_score for a in analyses) / len(analyses)
        stats['average_confidence_boost'] = sum(a.confidence_boost for a in analyses) / len(analyses)
        
        # Count skills per section
        for analysis in analyses:
            section = analysis.document_section
            stats['skills_per_section'][section] = stats['skills_per_section'].get(section, 0) + 1
        
        return stats
    
    def get_high_relevance_skills(self, analyses: List[ContextAnalysis], 
                                 threshold: float = 0.7) -> List[ContextAnalysis]:
        """
        Get skills with high relevance scores.
        
        Args:
            analyses: List of context analyses
            threshold: Relevance threshold
            
        Returns:
            List of high-relevance context analyses
        """
        return [analysis for analysis in analyses if analysis.relevance_score >= threshold]
    
    def get_skills_by_section(self, analyses: List[ContextAnalysis]) -> Dict[str, List[ContextAnalysis]]:
        """
        Group skills by document section.
        
        Args:
            analyses: List of context analyses
            
        Returns:
            Dictionary mapping sections to skill analyses
        """
        section_skills = defaultdict(list)
        
        for analysis in analyses:
            section = analysis.document_section
            section_skills[section].append(analysis)
        
        return dict(section_skills)
    
    def get_context_summary(self, analyses: List[ContextAnalysis]) -> Dict[str, Any]:
        """
        Get summary of context analysis.
        
        Args:
            analyses: List of context analyses
            
        Returns:
            Dictionary with context summary
        """
        if not analyses:
            return {}
        
        # Most common context types
        context_types = Counter(a.context_type for a in analyses)
        
        # Most common sections
        sections = Counter(a.document_section for a in analyses)
        
        # Importance distribution
        importance_levels = Counter(a.importance_level for a in analyses)
        
        # Top skills by relevance
        top_skills = sorted(analyses, key=lambda x: x.relevance_score, reverse=True)[:10]
        
        return {
            'total_skills': len(analyses),
            'most_common_context_type': context_types.most_common(1)[0][0] if context_types else None,
            'most_common_section': sections.most_common(1)[0][0] if sections else None,
            'importance_distribution': dict(importance_levels),
            'top_skills_by_relevance': [
                {'skill': a.skill_name, 'relevance': a.relevance_score, 'section': a.document_section}
                for a in top_skills
            ],
            'average_relevance': sum(a.relevance_score for a in analyses) / len(analyses)
        }
