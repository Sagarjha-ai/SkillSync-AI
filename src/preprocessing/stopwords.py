"""
Stopword Handler Module for Text Preprocessing

Handles domain-aware stopword removal for resumes and job descriptions.
Preserves technical terms and skill-related keywords while removing common noise.
"""

import re
from typing import Dict, List, Set, Optional, Tuple
from dataclasses import dataclass
import logging
from pathlib import Path
import json
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class StopwordResult:
    """Data class for stopword processing results"""
    original_text: str
    processed_text: str
    stopwords_removed: List[str]
    domain_terms_preserved: List[str]
    removal_stats: Dict[str, int]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class StopwordHandler:
    """
    Domain-aware stopword handler for resume and job description preprocessing.
    
    Features:
    - Standard English stopword removal
    - Domain-specific term preservation
    - Technical skill protection
    - Industry acronym handling
    - Custom stopword lists
    - Context-aware removal
    - Traceability of removed terms
    """
    
    # Standard English stopwords
    STANDARD_STOPWORDS = {
        # Articles
        'a', 'an', 'the',
        
        # Conjunctions
        'and', 'or', 'but', 'nor', 'for', 'so', 'yet',
        
        # Prepositions
        'in', 'on', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 
        'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from',
        'up', 'down', 'out', 'off', 'over', 'under', 'again', 'further', 'then',
        
        # Pronouns
        'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your',
        'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she',
        'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them', 'their',
        'theirs', 'themselves',
        
        # Common verbs
        'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
        'had', 'having', 'do', 'does', 'did', 'doing', 'will', 'would', 'shall',
        'should', 'can', 'could', 'may', 'might', 'must',
        
        # Common adjectives and adverbs
        'this', 'that', 'these', 'those', 'what', 'which', 'who', 'whom', 'whose',
        'where', 'when', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more',
        'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same',
        'so', 'than', 'too', 'very', 'just', 'now', 'here', 'there',
        
        # Additional common words
        'also', 'always', 'because', 'been', 'being', 'did', 'else', 'ever', 'every',
        'everyone', 'everything', 'everyone', 'everything', 'few', 'first', 'found',
        'get', 'give', 'go', 'good', 'great', 'had', 'has', 'have', 'he', 'her',
        'here', 'him', 'his', 'how', 'however', 'if', 'in', 'into', 'is', 'it',
        'its', 'just', 'know', 'like', 'long', 'made', 'many', 'may', 'me', 'more',
        'most', 'much', 'must', 'my', 'never', 'new', 'no', 'not', 'now', 'of', 'on',
        'only', 'or', 'other', 'our', 'out', 'over', 'said', 'same', 'see', 'she',
        'should', 'since', 'so', 'some', 'still', 'such', 'take', 'tell', 'than',
        'that', 'the', 'their', 'them', 'then', 'there', 'these', 'they', 'thing',
        'think', 'this', 'those', 'though', 'through', 'time', 'to', 'too', 'under',
        'up', 'us', 'use', 'used', 'very', 'want', 'was', 'way', 'we', 'well',
        'went', 'were', 'what', 'when', 'where', 'which', 'while', 'who', 'will',
        'with', 'would', 'year', 'you', 'your'
    }
    
    # Resume-specific domain terms to preserve
    RESUME_DOMAIN_TERMS = {
        # Programming languages
        'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php', 'swift', 'kotlin',
        'scala', 'go', 'rust', 'typescript', 'perl', 'r', 'matlab', 'sql', 'nosql',
        
        # Technologies and frameworks
        'react', 'angular', 'vue', 'node', 'express', 'django', 'flask', 'spring',
        'laravel', 'rails', 'tensorflow', 'pytorch', 'keras', 'scikit-learn', 'pandas',
        'numpy', 'spark', 'hadoop', 'aws', 'azure', 'gcp', 'docker', 'kubernetes',
        'jenkins', 'git', 'github', 'gitlab', 'ci/cd', 'devops',
        
        # Tools and platforms
        'jira', 'confluence', 'slack', 'trello', 'asana', 'salesforce', 'sap',
        'oracle', 'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch',
        
        # Design and UX
        'figma', 'sketch', 'adobe', 'photoshop', 'illustrator', 'xd', 'ui', 'ux',
        
        # Business and management
        'agile', 'scrum', 'kanban', 'waterfall', 'lean', 'six-sigma', 'pmp',
        'mba', 'ceo', 'cto', 'cfo', 'coo', 'vp', 'director', 'manager',
        
        # Common technical terms
        'api', 'rest', 'graphql', 'microservices', 'serverless', 'cloud', 'saas',
        'paas', 'iaas', 'ml', 'ai', 'nlp', 'cv', 'iot', 'ar', 'vr', 'blockchain',
        'cybersecurity', 'devsecops', 'mlops', 'data-science', 'analytics',
        
        # Experience and education terms
        'bachelor', 'master', 'phd', 'degree', 'certification', 'certified',
        'internship', 'fellowship', 'apprenticeship', 'training', 'workshop',
        
        # Industry-specific terms
        'fintech', 'healthcare', 'e-commerce', 'retail', 'manufacturing',
        'automotive', 'telecom', 'media', 'entertainment', 'education',
    }
    
    # Job description specific terms
    JD_DOMAIN_TERMS = {
        # Common job titles and roles
        'developer', 'engineer', 'manager', 'analyst', 'designer', 'consultant',
        'architect', 'specialist', 'coordinator', 'administrator', 'technician',
        'researcher', 'scientist', 'director', 'vp', 'lead', 'senior', 'junior',
        
        # Skills and qualifications
        'bachelor\'s', 'master\'s', 'phd', 'degree', 'certified', 'certification',
        'experience', 'skills', 'qualifications', 'requirements', 'responsibilities',
        
        # Company and organization types
        'startup', 'enterprise', 'fortune-500', 'smb', 'non-profit', 'government',
        'agency', 'consultancy', 'vendor', 'partner',
        
        # Work arrangements
        'remote', 'onsite', 'hybrid', 'full-time', 'part-time', 'contract', 'freelance',
        'temporary', 'permanent', 'internship',
        
        # Benefits and compensation
        'salary', 'compensation', 'benefits', 'insurance', '401k', 'bonus', 'stock',
        'equity', 'pto', 'vacation', 'healthcare', 'dental', 'vision',
    }
    
    # Technical acronyms to preserve
    TECH_ACRONYMS = {
        'ai', 'ml', 'nlp', 'cv', 'iot', 'ar', 'vr', 'ui', 'ux', 'qa', 'ci', 'cd',
        'devops', 'mlops', 'devsecops', 'saas', 'paas', 'iaas', 'api', 'sdk',
        'ide', 'gui', 'cli', 'sql', 'nosql', 'json', 'xml', 'html', 'css', 'js',
        'ts', 'rb', 'py', 'php', 'cpp', 'csharp', 'go', 'rs', 'kt', 'swift',
        'aws', 'azure', 'gcp', 'vm', 'cpu', 'gpu', 'ram', 'ssd', 'hdd', 'lan',
        'wan', 'vpn', 'dns', 'http', 'https', 'ftp', 'ssh', 'ssl', 'tls',
        'tcp', 'udp', 'ip', 'ipv4', 'ipv6', 'mac', 'os', 'windows', 'linux',
        'macos', 'ubuntu', 'centos', 'debian', 'rhel', 'ios', 'android',
        'oop', 'tdd', 'bdd', 'agile', 'scrum', 'kanban', 'lean', 'itil',
        'cobit', 'iso', 'gdpr', 'hipaa', 'sox', 'pci', 'dss',
    }
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize stopword handler with configuration.
        
        Args:
            config: Configuration dictionary for stopword handling
        """
        self.config = config or {}
        self.preserve_case = self.config.get('preserve_case', False)
        self.use_domain_terms = self.config.get('use_domain_terms', True)
        self.custom_stopwords = set(self.config.get('custom_stopwords', []))
        self.custom_domain_terms = set(self.config.get('custom_domain_terms', []))
        
        # Build comprehensive stopword set
        self.stopwords = self.STANDARD_STOPWORDS.union(self.custom_stopwords)
        
        # Build domain terms set
        self.domain_terms = self.RESUME_DOMAIN_TERMS.union(self.JD_DOMAIN_TERMS)
        self.domain_terms = self.domain_terms.union(self.TECH_ACRONYMS)
        self.domain_terms = self.domain_terms.union(self.custom_domain_terms)
        
        # Compile regex patterns
        self._compile_patterns()
        
        logger.info(f"StopwordHandler initialized: {len(self.stopwords)} stopwords, {len(self.domain_terms)} domain terms")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
        # Pattern to identify potential domain terms (tech terms, acronyms)
        self.domain_pattern = re.compile(
            r'\b(?:' + '|'.join(re.escape(term) for term in self.domain_terms) + r')\b',
            re.IGNORECASE
        )
        
        # Pattern for word boundaries
        self.word_pattern = re.compile(r'\b\w+\b')
    
    def remove_stopwords(self, text: str, document_type: str = 'resume') -> StopwordResult:
        """
        Remove stopwords while preserving domain-specific terms.
        
        Args:
            text: Text to process
            document_type: Type of document ('resume' or 'job_description')
            
        Returns:
            StopwordResult with processed text and statistics
        """
        if not text:
            return StopwordResult(
                original_text=text,
                processed_text='',
                stopwords_removed=[],
                domain_terms_preserved=[],
                removal_stats={}
            )
        
        # Identify domain terms first
        domain_terms_found = set()
        for match in self.domain_pattern.finditer(text):
            domain_terms_found.add(match.group().lower())
        
        # Process text word by word
        words = self.word_pattern.findall(text)
        processed_words = []
        stopwords_removed = []
        
        for word in words:
            word_lower = word.lower()
            
            # Check if it's a domain term
            if word_lower in self.domain_terms:
                processed_words.append(word)
                continue
            
            # Check if it's a stopword
            if word_lower in self.stopwords:
                stopwords_removed.append(word)
                continue
            
            # Keep the word
            processed_words.append(word)
        
        # Reconstruct text
        processed_text = ' '.join(processed_words)
        
        # Calculate statistics
        removal_stats = {
            'original_words': len(words),
            'processed_words': len(processed_words),
            'stopwords_removed': len(stopwords_removed),
            'domain_terms_preserved': len(domain_terms_found),
            'removal_percentage': (len(stopwords_removed) / len(words) * 100) if words else 0
        }
        
        return StopwordResult(
            original_text=text,
            processed_text=processed_text,
            stopwords_removed=stopwords_removed,
            domain_terms_preserved=list(domain_terms_found),
            removal_stats=removal_stats
        )
    
    def add_custom_stopwords(self, stopwords: List[str]):
        """
        Add custom stopwords to the existing set.
        
        Args:
            stopwords: List of stopwords to add
        """
        for stopword in stopwords:
            self.stopwords.add(stopword.lower())
        
        logger.info(f"Added {len(stopwords)} custom stopwords")
    
    def add_custom_domain_terms(self, terms: List[str]):
        """
        Add custom domain terms to preserve.
        
        Args:
            terms: List of domain terms to preserve
        """
        for term in terms:
            self.domain_terms.add(term.lower())
        
        # Recompile domain pattern
        self._compile_patterns()
        
        logger.info(f"Added {len(terms)} custom domain terms")
    
    def remove_stopwords_from_tokens(self, tokens: List[str], 
                                   document_type: str = 'resume') -> List[str]:
        """
        Remove stopwords from a list of tokens.
        
        Args:
            tokens: List of tokens to process
            document_type: Type of document
            
        Returns:
            List of tokens without stopwords
        """
        processed_tokens = []
        
        for token in tokens:
            token_lower = token.lower()
            
            # Check if it's a domain term
            if token_lower in self.domain_terms:
                processed_tokens.append(token)
                continue
            
            # Check if it's a stopword
            if token_lower in self.stopwords:
                continue
            
            # Keep the token
            processed_tokens.append(token)
        
        return processed_tokens
    
    def is_stopword(self, word: str) -> bool:
        """
        Check if a word is a stopword.
        
        Args:
            word: Word to check
            
        Returns:
            True if word is a stopword
        """
        return word.lower() in self.stopwords
    
    def is_domain_term(self, word: str) -> bool:
        """
        Check if a word is a domain term.
        
        Args:
            word: Word to check
            
        Returns:
            True if word is a domain term
        """
        return word.lower() in self.domain_terms
    
    def get_stopword_stats(self, text: str) -> Dict[str, int]:
        """
        Get statistics about stopwords in text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary with stopword statistics
        """
        words = self.word_pattern.findall(text)
        stopword_count = sum(1 for word in words if word.lower() in self.stopwords)
        domain_term_count = sum(1 for word in words if word.lower() in self.domain_terms)
        
        return {
            'total_words': len(words),
            'stopwords': stopword_count,
            'domain_terms': domain_term_count,
            'content_words': len(words) - stopword_count - domain_term_count,
            'stopword_percentage': (stopword_count / len(words) * 100) if words else 0,
            'domain_term_percentage': (domain_term_count / len(words) * 100) if words else 0
        }
    
    def load_stopwords_from_file(self, file_path: str):
        """
        Load custom stopwords from file.
        
        Args:
            file_path: Path to stopwords file (one word per line)
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                custom_words = [line.strip() for line in f if line.strip()]
            
            self.add_custom_stopwords(custom_words)
            logger.info(f"Loaded {len(custom_words)} stopwords from {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to load stopwords from {file_path}: {e}")
    
    def load_domain_terms_from_file(self, file_path: str):
        """
        Load custom domain terms from file.
        
        Args:
            file_path: Path to domain terms file (one term per line)
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                custom_terms = [line.strip() for line in f if line.strip()]
            
            self.add_custom_domain_terms(custom_terms)
            logger.info(f"Loaded {len(custom_terms)} domain terms from {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to load domain terms from {file_path}: {e}")
    
    def save_configuration(self, file_path: str):
        """
        Save current configuration to file.
        
        Args:
            file_path: Path to save configuration
        """
        config_data = {
            'stopwords': list(self.stopwords),
            'domain_terms': list(self.domain_terms),
            'config': self.config
        }
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config_data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Configuration saved to {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
    
    def load_configuration(self, file_path: str):
        """
        Load configuration from file.
        
        Args:
            file_path: Path to configuration file
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            self.stopwords = set(config_data.get('stopwords', []))
            self.domain_terms = set(config_data.get('domain_terms', []))
            
            if 'config' in config_data:
                self.config.update(config_data['config'])
            
            # Recompile patterns
            self._compile_patterns()
            
            logger.info(f"Configuration loaded from {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
    
    def get_domain_terms_by_category(self) -> Dict[str, List[str]]:
        """
        Get domain terms categorized by type.
        
        Returns:
            Dictionary with categorized domain terms
        """
        return {
            'programming_languages': list(self.RESUME_DOMAIN_TERMS.intersection({
                'python', 'java', 'javascript', 'c++', 'c#', 'ruby', 'php', 'swift',
                'kotlin', 'scala', 'go', 'rust', 'typescript', 'perl', 'r', 'matlab'
            })),
            'technologies': list(self.RESUME_DOMAIN_TERMS.intersection({
                'react', 'angular', 'vue', 'node', 'express', 'django', 'flask',
                'spring', 'laravel', 'rails', 'tensorflow', 'pytorch', 'keras'
            })),
            'cloud_platforms': list(self.RESUME_DOMAIN_TERMS.intersection({
                'aws', 'azure', 'gcp', 'docker', 'kubernetes'
            })),
            'databases': list(self.RESUME_DOMAIN_TERMS.intersection({
                'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch'
            })),
            'acronyms': list(self.TECH_ACRONYMS),
            'business_terms': list(self.RESUME_DOMAIN_TERMS.intersection({
                'agile', 'scrum', 'kanban', 'waterfall', 'lean', 'six-sigma', 'pmp'
            }))
        }
