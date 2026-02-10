"""
Skill Extraction Engine Module

Implements hybrid rule-based and ML-based skill extraction from preprocessed text.
Handles various linguistic forms, multi-word expressions, and context-aware extraction.
"""

import re
from typing import Dict, List, Optional, Tuple, Set, Any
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

# ML imports (optional)
try:
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

from .taxonomy import SkillTaxonomy, SkillEntry, SkillCategory
from .normalizer import SkillNormalizer

logger = logging.getLogger(__name__)

@dataclass
class ExtractedSkill:
    """Represents an extracted skill with metadata"""
    name: str
    canonical_name: str
    category: SkillCategory
    confidence: float
    context: str
    position: Tuple[int, int]  # (start, end) in original text
    frequency: int = 1
    extraction_method: str = "rule_based"
    context_keywords: List[str] = field(default_factory=list)
    related_skills: List[str] = field(default_factory=list)
    is_multi_word: bool = False
    word_count: int = 1
    skill_level: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class ExtractionResult:
    """Result of skill extraction process"""
    original_text: str
    extracted_skills: List[ExtractedSkill]
    extraction_stats: Dict[str, Any]
    processing_time: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class SkillExtractor:
    """
    Hybrid skill extraction engine combining rule-based and ML-based approaches.
    
    Features:
    - Rule-based pattern matching for known skills
    - ML-based similarity matching for unknown skills
    - Multi-word skill expression detection
    - Context-aware extraction
    - Frequency counting and deduplication
    - Confidence scoring
    - Support for various linguistic forms
    - Scalable for large document volumes
    """
    
    def __init__(self, taxonomy: SkillTaxonomy, config: Optional[Dict] = None):
        """
        Initialize skill extractor.
        
        Args:
            taxonomy: SkillTaxonomy instance
            config: Configuration dictionary
        """
        self.taxonomy = taxonomy
        self.config = config or {}
        
        # Configuration options
        self.use_ml_approach = self.config.get('use_ml_approach', True)
        self.use_rule_based = self.config.get('use_rule_based', True)
        self.min_confidence_threshold = self.config.get('min_confidence_threshold', 0.5)
        self.max_skills_per_document = self.config.get('max_skills_per_document', 100)
        self.enable_context_analysis = self.config.get('enable_context_analysis', True)
        self.enable_frequency_counting = self.config.get('enable_frequency_counting', True)
        self.spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
        
        # Initialize components
        self.normalizer = SkillNormalizer()
        self.nlp = None
        
        if SPACY_AVAILABLE and self.enable_context_analysis:
            try:
                self.nlp = spacy.load(self.spacy_model)
                logger.info(f"Loaded spaCy model: {self.spacy_model}")
            except OSError:
                logger.warning(f"spaCy model {self.spacy_model} not found, context analysis disabled")
                self.enable_context_analysis = False
        
        # Initialize ML components
        self.tfidf_vectorizer = None
        self.skill_vectors = None
        self._initialize_ml_components()
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info(f"SkillExtractor initialized with {len(taxonomy.skills)} skills")
    
    def _initialize_ml_components(self):
        """Initialize ML components for similarity-based extraction."""
        if not self.use_ml_approach or not SKLEARN_AVAILABLE:
            return
        
        try:
            # Prepare skill descriptions for vectorization
            skill_descriptions = []
            skill_names = []
            
            for skill in self.taxonomy.skills.values():
                # Combine skill name, synonyms, and context keywords
                description_parts = [skill.name]
                description_parts.extend(skill.synonyms)
                description_parts.extend(skill.context_keywords)
                if skill.description:
                    description_parts.append(skill.description)
                
                skill_descriptions.append(' '.join(description_parts))
                skill_names.append(skill.canonical_name)
            
            # Initialize TF-IDF vectorizer
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 3),
                lowercase=True,
                min_df=1,
                max_df=0.95
            )
            
            # Fit and transform skill descriptions
            self.skill_vectors = self.tfidf_vectorizer.fit_transform(skill_descriptions)
            self.skill_names = skill_names
            
            logger.info("ML components initialized for skill extraction")
        
        except Exception as e:
            logger.error(f"Failed to initialize ML components: {e}")
            self.use_ml_approach = False
    
    def _compile_patterns(self):
        """Compile regex patterns for efficient matching."""
        # Build skill patterns
        self.skill_patterns = {}
        
        for skill in self.taxonomy.skills.values():
            patterns = []
            
            # Add skill name pattern
            name_pattern = r'\b' + re.escape(skill.name) + r'\b'
            patterns.append(name_pattern)
            
            # Add synonym patterns
            for synonym in skill.synonyms:
                synonym_pattern = r'\b' + re.escape(synonym) + r'\b'
                patterns.append(synonym_pattern)
            
            # Add abbreviation patterns
            for abbreviation in skill.abbreviations:
                abbrev_pattern = r'\b' + re.escape(abbreviation) + r'\b'
                patterns.append(abbrev_pattern)
            
            # Compile all patterns for this skill
            self.skill_patterns[skill.canonical_name] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
        
        # Build multi-word patterns for longer matching
        self.multi_word_patterns = {}
        for skill in self.taxonomy.skills.values():
            if skill.is_multi_word:
                # Create pattern for multi-word expressions
                words = skill.name.split()
                if len(words) >= 2:
                    # Allow for variations in word order and additional words
                    pattern_parts = [r'\b' + re.escape(word) + r'\b' for word in words]
                    pattern = r'\s+'.join(pattern_parts)
                    self.multi_word_patterns[skill.canonical_name] = re.compile(pattern, re.IGNORECASE)
    
    def extract_skills(self, text: str, document_type: str = 'resume') -> ExtractionResult:
        """
        Extract skills from preprocessed text.
        
        Args:
            text: Preprocessed text
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            ExtractionResult with extracted skills and statistics
        """
        import time
        start_time = time.time()
        
        if not text:
            return ExtractionResult(
                original_text=text,
                extracted_skills=[],
                extraction_stats={'error': 'Empty text provided'},
                processing_time=0.0
            )
        
        try:
            # Extract skills using different methods
            all_extracted_skills = []
            
            # Rule-based extraction
            if self.use_rule_based:
                rule_based_skills = self._extract_skills_rule_based(text, document_type)
                all_extracted_skills.extend(rule_based_skills)
            
            # ML-based extraction
            if self.use_ml_approach:
                ml_skills = self._extract_skills_ml_based(text, document_type)
                all_extracted_skills.extend(ml_skills)
            
            # Context analysis
            if self.enable_context_analysis and self.nlp:
                all_extracted_skills = self._analyze_skill_context(all_extracted_skills, text)
            
            # Deduplicate and merge skills
            merged_skills = self._merge_duplicate_skills(all_extracted_skills)
            
            # Frequency counting
            if self.enable_frequency_counting:
                merged_skills = self._count_skill_frequencies(merged_skills, text)
            
            # Filter by confidence threshold
            filtered_skills = [
                skill for skill in merged_skills 
                if skill.confidence >= self.min_confidence_threshold
            ]
            
            # Sort by confidence and frequency
            filtered_skills.sort(key=lambda x: (x.confidence, x.frequency), reverse=True)
            
            # Limit number of skills
            if len(filtered_skills) > self.max_skills_per_document:
                filtered_skills = filtered_skills[:self.max_skills_per_document]
            
            # Calculate statistics
            stats = self._calculate_extraction_stats(text, filtered_skills)
            
            processing_time = time.time() - start_time
            
            logger.info(f"Extracted {len(filtered_skills)} skills from {len(text)} characters in {processing_time:.3f}s")
            
            return ExtractionResult(
                original_text=text,
                extracted_skills=filtered_skills,
                extraction_stats=stats,
                processing_time=processing_time
            )
        
        except Exception as e:
            logger.error(f"Skill extraction failed: {e}")
            return ExtractionResult(
                original_text=text,
                extracted_skills=[],
                extraction_stats={'error': str(e)},
                processing_time=time.time() - start_time
            )
    
    def _extract_skills_rule_based(self, text: str, document_type: str) -> List[ExtractedSkill]:
        """Extract skills using rule-based pattern matching."""
        extracted_skills = []
        
        for skill_name, patterns in self.skill_patterns.items():
            skill_entry = self.taxonomy.get_skill(skill_name)
            if not skill_entry:
                continue
            
            for pattern in patterns:
                matches = pattern.finditer(text)
                for match in matches:
                    # Get context around the match
                    start, end = match.span()
                    context = self._get_context(text, start, end, window=50)
                    
                    # Calculate confidence based on pattern match
                    confidence = self._calculate_rule_based_confidence(
                        match.group(), skill_entry, context, document_type
                    )
                    
                    extracted_skill = ExtractedSkill(
                        name=match.group(),
                        canonical_name=skill_entry.canonical_name,
                        category=skill_entry.category,
                        confidence=confidence,
                        context=context,
                        position=(start, end),
                        extraction_method="rule_based",
                        context_keywords=skill_entry.context_keywords,
                        related_skills=skill_entry.related_skills,
                        is_multi_word=skill_entry.is_multi_word,
                        word_count=skill_entry.word_count
                    )
                    
                    extracted_skills.append(extracted_skill)
        
        return extracted_skills
    
    def _extract_skills_ml_based(self, text: str, document_type: str) -> List[ExtractedSkill]:
        """Extract skills using ML-based similarity matching."""
        if not self.use_ml_approach or self.tfidf_vectorizer is None:
            return []
        
        extracted_skills = []
        
        try:
            # Split text into sentences or chunks
            text_chunks = self._split_text_into_chunks(text)
            
            for chunk in text_chunks:
                # Vectorize the text chunk
                chunk_vector = self.tfidf_vectorizer.transform([chunk])
                
                # Calculate similarity with all skills
                similarities = cosine_similarity(chunk_vector, self.skill_vectors)[0]
                
                # Find high-similarity skills
                for i, similarity in enumerate(similarities):
                    if similarity >= self.min_confidence_threshold:
                        skill_name = self.skill_names[i]
                        skill_entry = self.taxonomy.get_skill(skill_name)
                        
                        if skill_entry:
                            # Find the skill in the chunk
                            skill_matches = self._find_skill_in_text(skill_entry, chunk)
                            
                            for match_start, match_end in skill_matches:
                                context = self._get_context(text, match_start, match_end, window=50)
                                
                                extracted_skill = ExtractedSkill(
                                    name=chunk[match_start:match_end],
                                    canonical_name=skill_entry.canonical_name,
                                    category=skill_entry.category,
                                    confidence=float(similarity),
                                    context=context,
                                    position=(match_start, match_end),
                                    extraction_method="ml_based",
                                    context_keywords=skill_entry.context_keywords,
                                    related_skills=skill_entry.related_skills,
                                    is_multi_word=skill_entry.is_multi_word,
                                    word_count=skill_entry.word_count
                                )
                                
                                extracted_skills.append(extracted_skill)
        
        except Exception as e:
            logger.error(f"ML-based extraction failed: {e}")
        
        return extracted_skills
    
    def _split_text_into_chunks(self, text: str, chunk_size: int = 200) -> List[str]:
        """Split text into chunks for ML processing."""
        chunks = []
        
        # Split by sentences first
        if self.nlp:
            doc = self.nlp(text)
            sentences = [sent.text for sent in doc.sents]
        else:
            # Simple sentence splitting
            sentences = re.split(r'[.!?]+', text)
        
        # Combine sentences into chunks
        current_chunk = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= chunk_size:
                current_chunk += sentence + " "
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = sentence + " "
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _find_skill_in_text(self, skill_entry: SkillEntry, text: str) -> List[Tuple[int, int]]:
        """Find skill occurrences in text."""
        matches = []
        
        # Check skill name
        for match in re.finditer(r'\b' + re.escape(skill_entry.name) + r'\b', text, re.IGNORECASE):
            matches.append((match.start(), match.end()))
        
        # Check synonyms
        for synonym in skill_entry.synonyms:
            for match in re.finditer(r'\b' + re.escape(synonym) + r'\b', text, re.IGNORECASE):
                matches.append((match.start(), match.end()))
        
        # Check abbreviations
        for abbreviation in skill_entry.abbreviations:
            for match in re.finditer(r'\b' + re.escape(abbreviation) + r'\b', text, re.IGNORECASE):
                matches.append((match.start(), match.end()))
        
        return matches
    
    def _analyze_skill_context(self, skills: List[ExtractedSkill], text: str) -> List[ExtractedSkill]:
        """Analyze context of extracted skills to improve confidence."""
        if not self.nlp:
            return skills
        
        # Process the entire text
        doc = self.nlp(text)
        
        for skill in skills:
            # Find the sentence containing the skill
            skill_span = doc.char_span(skill.position[0], skill.position[1])
            
            if skill_span and skill_span.sent:
                sentence = skill_span.sent
                
                # Check for context keywords
                context_boost = 0.0
                for keyword in skill.context_keywords:
                    if keyword.lower() in sentence.text.lower():
                        context_boost += 0.1
                
                # Check part-of-speech patterns
                if skill_span.pos_ in ['NOUN', 'PROPN']:
                    context_boost += 0.05
                
                # Check for skill-related verbs
                skill_verbs = ['experience', 'skilled', 'proficient', 'expert', 'knowledge', 'familiar']
                for verb in skill_verbs:
                    if verb in sentence.text.lower():
                        context_boost += 0.1
                
                # Update confidence
                skill.confidence = min(skill.confidence + context_boost, 1.0)
                
                # Update context with full sentence
                skill.context = sentence.text.strip()
        
        return skills
    
    def _merge_duplicate_skills(self, skills: List[ExtractedSkill]) -> List[ExtractedSkill]:
        """Merge duplicate skills with same canonical name."""
        merged_skills = {}
        
        for skill in skills:
            canonical_name = skill.canonical_name
            
            if canonical_name not in merged_skills:
                merged_skills[canonical_name] = skill
            else:
                # Merge with existing skill
                existing = merged_skills[canonical_name]
                
                # Update confidence (take maximum)
                existing.confidence = max(existing.confidence, skill.confidence)
                
                # Update frequency
                existing.frequency += skill.frequency
                
                # Merge context keywords
                existing.context_keywords = list(set(existing.context_keywords + skill.context_keywords))
                
                # Merge related skills
                existing.related_skills = list(set(existing.related_skills + skill.related_skills))
                
                # Update extraction method if ML-based has higher confidence
                if skill.extraction_method == "ml_based" and skill.confidence > existing.confidence:
                    existing.extraction_method = skill.extraction_method
        
        return list(merged_skills.values())
    
    def _count_skill_frequencies(self, skills: List[ExtractedSkill], text: str) -> List[ExtractedSkill]:
        """Count actual frequencies of skills in text."""
        for skill in skills:
            # Count occurrences of skill name and synonyms
            count = 0
            
            # Count skill name
            count += len(re.findall(r'\b' + re.escape(skill.name) + r'\b', text, re.IGNORECASE))
            
            # Count synonyms
            skill_entry = self.taxonomy.get_skill(skill.canonical_name)
            if skill_entry:
                for synonym in skill_entry.synonyms:
                    count += len(re.findall(r'\b' + re.escape(synonym) + r'\b', text, re.IGNORECASE))
            
            skill.frequency = max(count, 1)  # At least 1 if found
        
        return skills
    
    def _get_context(self, text: str, start: int, end: int, window: int = 50) -> str:
        """Get context around a text span."""
        context_start = max(0, start - window)
        context_end = min(len(text), end + window)
        return text[context_start:context_end].strip()
    
    def _calculate_rule_based_confidence(self, match_text: str, skill_entry: SkillEntry, 
                                       context: str, document_type: str) -> float:
        """Calculate confidence score for rule-based extraction."""
        confidence = 0.5  # Base confidence
        
        # Boost for exact name match
        if match_text.lower() == skill_entry.name.lower():
            confidence += 0.2
        
        # Boost for context keywords
        context_lower = context.lower()
        keyword_matches = sum(1 for keyword in skill_entry.context_keywords 
                             if keyword.lower() in context_lower)
        if keyword_matches > 0:
            confidence += min(keyword_matches * 0.1, 0.3)
        
        # Boost for multi-word skills (more specific)
        if skill_entry.is_multi_word:
            confidence += 0.1
        
        # Document type adjustments
        if document_type == 'job_description':
            # Higher confidence for JDs (skills are usually explicitly listed)
            confidence += 0.1
        elif document_type == 'resume':
            # Slightly lower for resumes (skills might be embedded in descriptions)
            confidence += 0.05
        
        return min(confidence, 1.0)
    
    def _calculate_extraction_stats(self, text: str, skills: List[ExtractedSkill]) -> Dict[str, Any]:
        """Calculate extraction statistics."""
        stats = {
            'total_skills_extracted': len(skills),
            'text_length': len(text),
            'text_words': len(text.split()),
            'skills_per_word': len(skills) / len(text.split()) if text.split() else 0,
            'extraction_methods': {},
            'skill_categories': {},
            'confidence_distribution': {'high': 0, 'medium': 0, 'low': 0},
            'multi_word_skills': 0,
            'average_confidence': 0.0,
            'frequency_stats': {}
        }
        
        if not skills:
            return stats
        
        # Extraction methods
        for skill in skills:
            method = skill.extraction_method
            stats['extraction_methods'][method] = stats['extraction_methods'].get(method, 0) + 1
        
        # Skill categories
        for skill in skills:
            category = skill.category.value
            stats['skill_categories'][category] = stats['skill_categories'].get(category, 0) + 1
        
        # Confidence distribution
        for skill in skills:
            if skill.confidence >= 0.8:
                stats['confidence_distribution']['high'] += 1
            elif skill.confidence >= 0.6:
                stats['confidence_distribution']['medium'] += 1
            else:
                stats['confidence_distribution']['low'] += 1
        
        # Multi-word skills
        stats['multi_word_skills'] = sum(1 for skill in skills if skill.is_multi_word)
        
        # Average confidence
        stats['average_confidence'] = sum(skill.confidence for skill in skills) / len(skills)
        
        # Frequency statistics
        frequencies = [skill.frequency for skill in skills]
        stats['frequency_stats'] = {
            'mean': sum(frequencies) / len(frequencies),
            'max': max(frequencies),
            'min': min(frequencies)
        }
        
        return stats
    
    def extract_skills_batch(self, texts: List[str], 
                            document_types: List[str] = None) -> List[ExtractionResult]:
        """
        Extract skills from multiple texts in batch.
        
        Args:
            texts: List of texts to process
            document_types: List of document types (optional)
            
        Returns:
            List of ExtractionResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.extract_skills(text, doc_type)
            results.append(result)
        
        return results
    
    def get_skill_co_occurrence(self, skills: List[ExtractedSkill], 
                               window_size: int = 50) -> Dict[str, List[str]]:
        """
        Find skill co-occurrence patterns.
        
        Args:
            skills: List of extracted skills
            window_size: Window size for co-occurrence detection
            
        Returns:
            Dictionary mapping skill names to co-occurring skills
        """
        co_occurrence = defaultdict(list)
        
        # Sort skills by position
        sorted_skills = sorted(skills, key=lambda x: x.position[0])
        
        for i, skill in enumerate(sorted_skills):
            # Find skills within window
            for j, other_skill in enumerate(sorted_skills):
                if i != j:
                    # Check if skills are within window
                    distance = abs(skill.position[0] - other_skill.position[0])
                    if distance <= window_size:
                        co_occurrence[skill.canonical_name].append(other_skill.canonical_name)
        
        # Remove duplicates and return as regular dict
        return {k: list(set(v)) for k, v in co_occurrence.items()}
    
    def update_taxonomy(self, new_skills: List[SkillEntry]):
        """
        Update the taxonomy with new skills.
        
        Args:
            new_skills: List of new SkillEntry objects
        """
        for skill in new_skills:
            self.taxonomy.add_skill(skill)
        
        # Rebuild patterns and ML components
        self._compile_patterns()
        self._initialize_ml_components()
        
        logger.info(f"Updated taxonomy with {len(new_skills)} new skills")
