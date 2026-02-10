"""
Text Lemmatizer Module for Text Preprocessing

Handles lemmatization and linguistic processing for resumes and job descriptions.
Normalizes word forms while preserving technical meanings and skill names.
"""

import re
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass
import logging
from datetime import datetime

# spaCy imports
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

# NLTK imports (fallback)
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.tokenize import word_tokenize
    from nltk.corpus import wordnet
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

logger = logging.getLogger(__name__)

@dataclass
class LemmatizationResult:
    """Data class for lemmatization results"""
    original_text: str
    lemmatized_text: str
    tokens: List[str]
    lemmas: List[str]
    pos_tags: List[Tuple[str, str]]
    processing_stats: Dict[str, int]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class TextLemmatizer:
    """
    Advanced text lemmatizer for resume and job description preprocessing.
    
    Features:
    - spaCy-based lemmatization with POS tagging
    - Technical term preservation
    - Skill name protection
    - Acronym handling
    - Fallback to NLTK if spaCy unavailable
    - Custom lemmatization rules
    - Performance optimization
    """
    
    # Technical terms that should not be lemmatized
    TECHNICAL_TERMS = {
        # Programming languages
        'python', 'java', 'javascript', 'typescript', 'c++', 'csharp', 'ruby', 'php',
        'swift', 'kotlin', 'scala', 'go', 'rust', 'perl', 'r', 'matlab', 'sql',
        
        # Technologies and frameworks
        'react', 'angular', 'vue', 'node', 'express', 'django', 'flask', 'spring',
        'laravel', 'rails', 'tensorflow', 'pytorch', 'keras', 'pandas', 'numpy',
        'spark', 'hadoop', 'aws', 'azure', 'gcp', 'docker', 'kubernetes',
        
        # Tools and platforms
        'jira', 'confluence', 'slack', 'trello', 'asana', 'salesforce', 'sap',
        'oracle', 'mysql', 'postgresql', 'mongodb', 'redis', 'git', 'github',
        
        # Technical acronyms
        'api', 'rest', 'graphql', 'sql', 'nosql', 'json', 'xml', 'html', 'css',
        'ui', 'ux', 'ai', 'ml', 'nlp', 'cv', 'iot', 'ar', 'vr', 'devops',
        'mlops', 'devsecops', 'saas', 'paas', 'iaas', 'ci', 'cd',
        
        # Business and management terms
        'agile', 'scrum', 'kanban', 'lean', 'waterfall', 'pmp', 'mba', 'ceo',
        'cto', 'cfo', 'coo', 'vp', 'hr', 'pr', 'qa', 'rd',
    }
    
    # Custom lemmatization rules for domain-specific terms
    CUSTOM_LEMMATIZATION_RULES = {
        # Common variations
        'developing': 'develop',
        'developed': 'develop',
        'development': 'develop',
        'managing': 'manage',
        'managed': 'manage',
        'management': 'manage',
        'designing': 'design',
        'designed': 'design',
        'implementation': 'implement',
        'implementing': 'implement',
        'implemented': 'implement',
        'optimization': 'optimize',
        'optimizing': 'optimize',
        'optimized': 'optimize',
        'analysis': 'analyze',
        'analyzing': 'analyze',
        'analyzed': 'analyze',
        'leadership': 'lead',
        'leaders': 'lead',
        'coordination': 'coordinate',
        'coordinating': 'coordinate',
        'coordinated': 'coordinate',
        
        # Technical variations
        'programming': 'program',
        'programmed': 'program',
        'coding': 'code',
        'coded': 'code',
        'testing': 'test',
        'tested': 'test',
        'deployment': 'deploy',
        'deploying': 'deploy',
        'deployed': 'deploy',
        'integration': 'integrate',
        'integrating': 'integrate',
        'integrated': 'integrate',
        'configuration': 'configure',
        'configuring': 'configure',
        'configured': 'configure',
        'maintenance': 'maintain',
        'maintaining': 'maintain',
        'maintained': 'maintain',
        
        # Business variations
        'consulting': 'consult',
        'consulted': 'consult',
        'advising': 'advise',
        'advised': 'advise',
        'mentoring': 'mentor',
        'mentored': 'mentor',
        'training': 'train',
        'trained': 'train',
        'supporting': 'support',
        'supported': 'support',
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize text lemmatizer with configuration.
        
        Args:
            config: Configuration dictionary for lemmatization options
        """
        self.config = config or {}
        self.use_spacy = self.config.get('use_spacy', True)
        self.spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
        self.preserve_technical_terms = self.config.get('preserve_technical_terms', True)
        self.custom_rules = self.config.get('custom_rules', {})
        self.batch_size = self.config.get('batch_size', 1000)
        
        # Initialize NLP models
        self.nlp = None
        self.lemmatizer = None
        
        if self.use_spacy and SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(self.spacy_model)
                logger.info(f"Loaded spaCy model: {self.spacy_model}")
            except OSError:
                logger.warning(f"spaCy model {self.spacy_model} not found, falling back to NLTK")
                self._init_nltk()
        else:
            if SPACY_AVAILABLE:
                logger.info("spaCy available but disabled in config")
            self._init_nltk()
        
        # Merge custom rules
        self.CUSTOM_LEMMATIZATION_RULES.update(self.custom_rules)
        
        # Compile patterns
        self._compile_patterns()
        
        logger.info(f"TextLemmatizer initialized with {'spaCy' if self.nlp else 'NLTK'}")
    
    def _init_nltk(self):
        """Initialize NLTK components."""
        if NLTK_AVAILABLE:
            try:
                self.lemmatizer = WordNetLemmatizer()
                # Download required NLTK data if not available
                try:
                    nltk.data.find('tokenizers/punkt')
                except LookupError:
                    nltk.download('punkt')
                
                try:
                    nltk.data.find('corpora/wordnet')
                except LookupError:
                    nltk.download('wordnet')
                
                try:
                    nltk.data.find('taggers/averaged_perceptron_tagger')
                except LookupError:
                    nltk.download('averaged_perceptron_tagger')
                
                logger.info("NLTK components initialized")
            except Exception as e:
                logger.error(f"Failed to initialize NLTK: {e}")
                self.lemmatizer = None
        else:
            logger.warning("NLTK not available")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
        # Pattern to identify technical terms
        self.technical_pattern = re.compile(
            r'\b(?:' + '|'.join(re.escape(term) for term in self.TECHNICAL_TERMS) + r')\b',
            re.IGNORECASE
        )
        
        # Pattern for word boundaries
        self.word_pattern = re.compile(r'\b\w+\b')
    
    def lemmatize_text(self, text: str, document_type: str = 'resume') -> LemmatizationResult:
        """
        Lemmatize text while preserving technical terms.
        
        Args:
            text: Text to lemmatize
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            LemmatizationResult with processed text and statistics
        """
        if not text:
            return LemmatizationResult(
                original_text=text,
                lemmatized_text='',
                tokens=[],
                lemmas=[],
                pos_tags=[],
                processing_stats={}
            )
        
        try:
            if self.nlp:
                return self._lemmatize_with_spacy(text)
            elif self.lemmatizer:
                return self._lemmatize_with_nltk(text)
            else:
                # Fallback to basic processing
                return self._basic_lemmatization(text)
        
        except Exception as e:
            logger.error(f"Lemmatization failed: {e}")
            return LemmatizationResult(
                original_text=text,
                lemmatized_text=text,  # Return original on error
                tokens=text.split(),
                lemmas=text.split(),
                pos_tags=[],
                processing_stats={'error': str(e)}
            )
    
    def _lemmatize_with_spacy(self, text: str) -> LemmatizationResult:
        """Lemmatize using spaCy."""
        doc = self.nlp(text)
        
        tokens = []
        lemmas = []
        pos_tags = []
        
        for token in doc:
            original_token = token.text
            lemma = token.lemma_
            
            # Preserve technical terms
            if self.preserve_technical_terms and self._is_technical_term(original_token):
                lemma = original_token.lower()
            
            # Apply custom rules
            lemma_lower = lemma.lower()
            if lemma_lower in self.CUSTOM_LEMMATIZATION_RULES:
                lemma = self.CUSTOM_LEMMATIZATION_RULES[lemma_lower]
            
            tokens.append(original_token)
            lemmas.append(lemma)
            pos_tags.append((original_token, token.pos_))
        
        # Reconstruct lemmatized text
        lemmatized_text = self._reconstruct_text(doc, lemmas)
        
        # Calculate statistics
        stats = {
            'original_tokens': len(tokens),
            'lemmatized_tokens': len(lemmas),
            'technical_terms_preserved': sum(1 for t in tokens if self._is_technical_term(t)),
            'custom_rules_applied': sum(1 for orig, lem in zip(tokens, lemmas) if orig.lower() != lem),
            'pos_tag_accuracy': len([tag for _, tag in pos_tags if tag != ''])
        }
        
        return LemmatizationResult(
            original_text=text,
            lemmatized_text=lemmatized_text,
            tokens=tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
            processing_stats=stats
        )
    
    def _lemmatize_with_nltk(self, text: str) -> LemmatizationResult:
        """Lemmatize using NLTK."""
        tokens = word_tokenize(text)
        pos_tags = nltk.pos_tag(tokens)
        
        lemmas = []
        
        for token, pos_tag in pos_tags:
            # Preserve technical terms
            if self.preserve_technical_terms and self._is_technical_term(token):
                lemmas.append(token.lower())
                continue
            
            # Apply custom rules first
            token_lower = token.lower()
            if token_lower in self.CUSTOM_LEMMATIZATION_RULES:
                lemmas.append(self.CUSTOM_LEMMATIZATION_RULES[token_lower])
                continue
            
            # Convert NLTK POS to WordNet POS
            wordnet_pos = self._get_wordnet_pos(pos_tag)
            
            # Lemmatize
            if wordnet_pos:
                lemma = self.lemmatizer.lemmatize(token, pos=wordnet_pos)
            else:
                lemma = self.lemmatizer.lemmatize(token)
            
            lemmas.append(lemma)
        
        # Reconstruct lemmatized text
        lemmatized_text = ' '.join(lemmas)
        
        # Calculate statistics
        stats = {
            'original_tokens': len(tokens),
            'lemmatized_tokens': len(lemmas),
            'technical_terms_preserved': sum(1 for t in tokens if self._is_technical_term(t)),
            'custom_rules_applied': sum(1 for orig, lem in zip(tokens, lemmas) if orig.lower() != lem),
            'pos_tag_accuracy': len([tag for _, tag in pos_tags if tag != ''])
        }
        
        return LemmatizationResult(
            original_text=text,
            lemmatized_text=lemmatized_text,
            tokens=tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
            processing_stats=stats
        )
    
    def _basic_lemmatization(self, text: str) -> LemmatizationResult:
        """Basic lemmatization without NLP libraries."""
        tokens = self.word_pattern.findall(text)
        lemmas = []
        
        for token in tokens:
            # Preserve technical terms
            if self.preserve_technical_terms and self._is_technical_term(token):
                lemmas.append(token.lower())
                continue
            
            # Apply custom rules
            token_lower = token.lower()
            if token_lower in self.CUSTOM_LEMMATIZATION_RULES:
                lemmas.append(self.CUSTOM_LEMMATIZATION_RULES[token_lower])
            else:
                # Basic plural removal
                if token_lower.endswith('s') and len(token_lower) > 3:
                    lemmas.append(token_lower[:-1])
                else:
                    lemmas.append(token_lower)
        
        # Reconstruct lemmatized text
        lemmatized_text = ' '.join(lemmas)
        
        # Calculate statistics
        stats = {
            'original_tokens': len(tokens),
            'lemmatized_tokens': len(lemmas),
            'technical_terms_preserved': sum(1 for t in tokens if self._is_technical_term(t)),
            'custom_rules_applied': sum(1 for orig, lem in zip(tokens, lemmas) if orig.lower() != lem),
            'pos_tag_accuracy': 0
        }
        
        return LemmatizationResult(
            original_text=text,
            lemmatized_text=lemmatized_text,
            tokens=tokens,
            lemmas=lemmas,
            pos_tags=[],
            processing_stats=stats
        )
    
    def _is_technical_term(self, word: str) -> bool:
        """Check if a word is a technical term."""
        return word.lower() in self.TECHNICAL_TERMS
    
    def _get_wordnet_pos(self, treebank_tag: str) -> Optional[str]:
        """Convert Treebank POS tags to WordNet POS tags."""
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return None
    
    def _reconstruct_text(self, doc, lemmas: List[str]) -> str:
        """Reconstruct text from lemmas preserving spacing and punctuation."""
        reconstructed_tokens = []
        
        for i, token in enumerate(doc):
            if i < len(lemmas):
                # Preserve original spacing and punctuation
                if token.whitespace_:
                    reconstructed_tokens.append(lemmas[i] + token.whitespace_)
                else:
                    reconstructed_tokens.append(lemmas[i])
        
        return ''.join(reconstructed_tokens)
    
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize a list of tokens.
        
        Args:
            tokens: List of tokens to lemmatize
            
        Returns:
            List of lemmatized tokens
        """
        lemmas = []
        
        for token in tokens:
            # Preserve technical terms
            if self.preserve_technical_terms and self._is_technical_term(token):
                lemmas.append(token.lower())
                continue
            
            # Apply custom rules
            token_lower = token.lower()
            if token_lower in self.CUSTOM_LEMMATIZATION_RULES:
                lemmas.append(self.CUSTOM_LEMMATIZATION_RULES[token_lower])
                continue
            
            # Use available lemmatizer
            if self.nlp:
                doc = self.nlp(token)
                lemmas.append(doc[0].lemma_)
            elif self.lemmatizer:
                lemmas.append(self.lemmatizer.lemmatize(token))
            else:
                # Basic processing
                if token_lower.endswith('s') and len(token_lower) > 3:
                    lemmas.append(token_lower[:-1])
                else:
                    lemmas.append(token_lower)
        
        return lemmas
    
    def add_custom_rule(self, word: str, lemma: str):
        """
        Add a custom lemmatization rule.
        
        Args:
            word: Word to lemmatize
            lemma: Target lemma
        """
        self.CUSTOM_LEMMATIZATION_RULES[word.lower()] = lemma
        logger.info(f"Added custom lemmatization rule: {word} -> {lemma}")
    
    def add_technical_term(self, term: str):
        """
        Add a technical term to preserve.
        
        Args:
            term: Technical term to preserve
        """
        self.TECHNICAL_TERMS.add(term.lower())
        self._compile_patterns()
        logger.info(f"Added technical term: {term}")
    
    def get_lemma_statistics(self, text: str) -> Dict[str, int]:
        """
        Get statistics about lemmatization in text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with lemmatization statistics
        """
        if not text:
            return {}
        
        result = self.lemmatize_text(text)
        stats = result.processing_stats
        
        # Additional analysis
        unique_lemmas = set(result.lemmas)
        unique_tokens = set(result.tokens)
        
        stats.update({
            'unique_tokens': len(unique_tokens),
            'unique_lemmas': len(unique_lemmas),
            'reduction_ratio': (len(unique_tokens) - len(unique_lemmas)) / len(unique_tokens) if unique_tokens else 0,
            'technical_term_ratio': stats.get('technical_terms_preserved', 0) / len(result.tokens) if result.tokens else 0
        })
        
        return stats
    
    def batch_lemmatize(self, texts: List[str], 
                       document_types: List[str] = None) -> List[LemmatizationResult]:
        """
        Lemmatize multiple texts in batch.
        
        Args:
            texts: List of texts to lemmatize
            document_types: List of document types (optional)
            
        Returns:
            List of LemmatizationResult objects
        """
        if document_types is None:
            document_types = ['resume'] * len(texts)
        
        results = []
        
        for i, text in enumerate(texts):
            doc_type = document_types[i] if i < len(document_types) else 'resume'
            result = self.lemmatize_text(text, doc_type)
            results.append(result)
        
        return results
    
    def get_pos_distribution(self, text: str) -> Dict[str, int]:
        """
        Get POS tag distribution for text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with POS tag counts
        """
        if not text:
            return {}
        
        result = self.lemmatize_text(text)
        pos_counts = {}
        
        for _, pos_tag in result.pos_tags:
            pos_counts[pos_tag] = pos_counts.get(pos_tag, 0) + 1
        
        return pos_counts
