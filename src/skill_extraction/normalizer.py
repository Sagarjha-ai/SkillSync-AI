"""
Skill Normalization Module for Skill Extraction

Handles normalization and canonicalization of extracted skills to ensure consistency
across different linguistic forms, variations, and expressions.
"""

import re
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass
from datetime import datetime
import logging
from collections import defaultdict

from .taxonomy import SkillTaxonomy, SkillEntry, SkillCategory

logger = logging.getLogger(__name__)

@dataclass
class NormalizationResult:
    """Result of skill normalization process"""
    original_skill: str
    normalized_skill: str
    canonical_name: str
    category: SkillCategory
    confidence: float
    normalization_method: str
    transformations_applied: List[str]
    timestamp: str = None
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

class SkillNormalizer:
    """
    Advanced skill normalizer for canonicalizing extracted skills.
    
    Features:
    - Skill name canonicalization
    - Synonym resolution
    - Abbreviation expansion
    - Case normalization
    - Whitespace normalization
    - Special character handling
    - Multi-word skill normalization
    - Domain-specific normalization rules
    - Custom normalization patterns
    """
    
    # Common normalization patterns
    NORMALIZATION_PATTERNS = {
        # Remove common prefixes/suffixes
        r'^(?:experience with|knowledge of|skilled in|proficient in|expert in)\s+(.+)$': r'\1',
        r'^(?:using|with|in|on)\s+(.+)$': r'\1',
        
        # Remove common qualifiers
        r'\b(?:strong|advanced|expert|senior|junior|basic|intermediate)\s+(.+)$': r'\1',
        
        # Normalize programming language versions
        r'(.+)\s+(?:version|ver|v)\s*(\d+(?:\.\d+)*)': r'\1',
        r'(.+)\s+(\d+(?:\.\d+)*)': r'\1',
        
        # Remove common punctuation
        r'[,\.;:]+': '',
        r'\s*\(\s*(?:version|ver|v)\s*\d+(?:\.\d+)?\s*\)': '',
        
        # Normalize whitespace
        r'\s+': ' ',
        r'^\s+|\s+$': '',
    }
    
    # Common skill variations
    SKILL_VARIATIONS = {
        # Programming languages
        'python3': 'python',
        'python 3': 'python',
        'python programming': 'python',
        'py': 'python',
        
        'javascript': 'javascript',
        'js': 'javascript',
        'javascript programming': 'javascript',
        'ecmascript': 'javascript',
        'es6': 'javascript',
        'es2015': 'javascript',
        
        'typescript': 'typescript',
        'ts': 'typescript',
        'typescript programming': 'typescript',
        
        'java': 'java',
        'java programming': 'java',
        'j2ee': 'java',
        'jse': 'java',
        
        'c++': 'c++',
        'c plus plus': 'c++',
        'cpp': 'c++',
        
        'c#': 'csharp',
        'c sharp': 'csharp',
        'csharp': 'csharp',
        
        'golang': 'go',
        'go programming': 'go',
        
        'nodejs': 'nodejs',
        'node.js': 'nodejs',
        'node': 'nodejs',
        
        # Web technologies
        'html5': 'html',
        'html programming': 'html',
        
        'css3': 'css',
        'css programming': 'css',
        'sass': 'css',
        'less': 'css',
        
        'reactjs': 'react',
        'react.js': 'react',
        'react native': 'react',
        
        'angularjs': 'angular',
        'angular.js': 'angular',
        
        'vuejs': 'vue',
        'vue.js': 'vue',
        
        # Cloud technologies
        'amazon web services': 'aws',
        'amazon cloud': 'aws',
        'aws cloud': 'aws',
        
        'microsoft azure': 'azure',
        'azure cloud': 'azure',
        
        'google cloud platform': 'gcp',
        'gcp': 'gcp',
        
        # Databases
        'mysql database': 'mysql',
        'postgresql database': 'postgresql',
        'postgres': 'postgresql',
        'mongodb database': 'mongodb',
        'mongo': 'mongodb',
        
        # Tools and platforms
        'docker containers': 'docker',
        'containerization': 'docker',
        
        'kubernetes': 'kubernetes',
        'k8s': 'kubernetes',
        'k8s cluster': 'kubernetes',
        
        # Soft skills
        'communication skills': 'communication',
        'verbal communication': 'communication',
        'written communication': 'communication',
        'business communication': 'communication',
        
        'leadership skills': 'leadership',
        'team leadership': 'leadership',
        
        'problem solving skills': 'problem_solving',
        'analytical skills': 'problem_solving',
        'critical thinking': 'problem_solving',
        
        'teamwork skills': 'teamwork',
        'team collaboration': 'teamwork',
        'collaboration skills': 'teamwork',
        
        'time management skills': 'time_management',
        'productivity': 'time_management',
        
        # Methodologies
        'agile methodology': 'agile',
        'agile development': 'agile',
        'agile framework': 'agile',
        
        'scrum framework': 'scrum',
        'scrum methodology': 'scrum',
        
        'devops practices': 'devops',
        'devops methodology': 'devops',
        'devops culture': 'devops',
    }
    
    # Abbreviation expansions
    ABBREVIATION_EXPANSIONS = {
        # Programming
        'py': 'python',
        'js': 'javascript',
        'ts': 'typescript',
        'cpp': 'c++',
        'rb': 'ruby',
        'kt': 'kotlin',
        'rs': 'rust',
        
        # Web
        'html': 'html',
        'css': 'css',
        'dom': 'dom',
        'api': 'api',
        
        # Cloud/DevOps
        'aws': 'aws',
        'gcp': 'gcp',
        'iaas': 'iaas',
        'paas': 'paas',
        'saas': 'saas',
        'ci': 'ci',
        'cd': 'cd',
        'cicd': 'cicd',
        
        # Databases
        'sql': 'sql',
        'nosql': 'nosql',
        
        # General
        'ui': 'ui',
        'ux': 'ux',
        'ai': 'ai',
        'ml': 'ml',
        'nlp': 'nlp',
        'hr': 'hr',
        'qa': 'qa',
        'rd': 'rd',
        'k8s': 'kubernetes',
    }
    
    def __init__(self, taxonomy: Optional[SkillTaxonomy] = None, config: Optional[Dict] = None):
        """
        Initialize skill normalizer.
        
        Args:
            taxonomy: SkillTaxonomy instance for reference
            config: Configuration dictionary
        """
        self.taxonomy = taxonomy
        self.config = config or {}
        
        # Configuration options
        self.enable_case_normalization = self.config.get('enable_case_normalization', True)
        self.enable_whitespace_normalization = self.config.get('enable_whitespace_normalization', True)
        self.enable_abbreviation_expansion = self.config.get('enable_abbreviation_expansion', True)
        self.enable_variation_normalization = self.config.get('enable_variation_normalization', True)
        self.enable_pattern_normalization = self.config.get('enable_pattern_normalization', True)
        self.preserve_multi_word_skills = self.config.get('preserve_multi_word_skills', True)
        
        # Compile regex patterns
        self._compile_patterns()
        
        # Build lookup maps
        self._build_lookup_maps()
        
        logger.info("SkillNormalizer initialized")
    
    def _compile_patterns(self):
        """Compile regex patterns for performance."""
        self.compiled_patterns = {}
        for pattern, replacement in self.NORMALIZATION_PATTERNS.items():
            self.compiled_patterns[re.compile(pattern, re.IGNORECASE)] = replacement
    
    def _build_lookup_maps(self):
        """Build lookup maps for efficient normalization."""
        self.variation_map = {}
        self.abbreviation_map = {}
        
        # Build variation map
        for variation, canonical in self.SKILL_VARIATIONS.items():
            self.variation_map[variation.lower()] = canonical
        
        # Build abbreviation map
        for abbreviation, expansion in self.ABBREVIATION_EXPANSIONS.items():
            self.abbreviation_map[abbreviation.lower()] = expansion
        
        # Add taxonomy-based variations if available
        if self.taxonomy:
            for skill in self.taxonomy.skills.values():
                # Add skill name itself
                self.variation_map[skill.name.lower()] = skill.canonical_name
                
                # Add synonyms
                for synonym in skill.synonyms:
                    self.variation_map[synonym.lower()] = skill.canonical_name
                
                # Add abbreviations
                for abbreviation in skill.abbreviations:
                    self.abbreviation_map[abbreviation.lower()] = skill.canonical_name
    
    def normalize_skill(self, skill_text: str) -> NormalizationResult:
        """
        Normalize a skill text to its canonical form.
        
        Args:
            skill_text: Raw skill text to normalize
            
        Returns:
            NormalizationResult with normalized skill and metadata
        """
        if not skill_text:
            return NormalizationResult(
                original_skill=skill_text,
                normalized_skill='',
                canonical_name='',
                category=SkillCategory.TECHNICAL,
                confidence=0.0,
                normalization_method='failed',
                transformations_applied=[]
            )
        
        original_text = skill_text
        normalized_text = skill_text
        transformations_applied = []
        confidence = 0.5
        method = 'rule_based'
        
        try:
            # Step 1: Basic text normalization
            if self.enable_whitespace_normalization:
                normalized_text = self._normalize_whitespace(normalized_text)
                if normalized_text != skill_text:
                    transformations_applied.append('whitespace_normalization')
            
            if self.enable_case_normalization:
                normalized_text = self._normalize_case(normalized_text)
                if normalized_text != skill_text:
                    transformations_applied.append('case_normalization')
            
            # Step 2: Pattern-based normalization
            if self.enable_pattern_normalization:
                pattern_result = self._apply_patterns(normalized_text)
                if pattern_result != normalized_text:
                    normalized_text = pattern_result
                    transformations_applied.append('pattern_normalization')
            
            # Step 3: Abbreviation expansion
            if self.enable_abbreviation_expansion:
                abbrev_result = self._expand_abbreviations(normalized_text)
                if abbrev_result != normalized_text:
                    normalized_text = abbrev_result
                    transformations_applied.append('abbreviation_expansion')
            
            # Step 4: Variation normalization
            if self.enable_variation_normalization:
                variation_result = self._normalize_variations(normalized_text)
                if variation_result != normalized_text:
                    normalized_text = variation_result
                    transformations_applied.append('variation_normalization')
            
            # Step 5: Taxonomy-based normalization
            if self.taxonomy:
                taxonomy_result = self._normalize_with_taxonomy(normalized_text)
                if taxonomy_result != normalized_text:
                    normalized_text = taxonomy_result
                    transformations_applied.append('taxonomy_normalization')
                    method = 'taxonomy_based'
                    confidence = 0.9
                else:
                    # Check if normalized text matches taxonomy
                    skill_entry = self.taxonomy.get_skill(normalized_text)
                    if skill_entry:
                        normalized_text = skill_entry.canonical_name
                        transformations_applied.append('taxonomy_canonicalization')
                        method = 'taxonomy_based'
                        confidence = 0.95
            
            # Final cleanup
            normalized_text = self._final_cleanup(normalized_text)
            
            # Determine category
            category = self._determine_category(normalized_text)
            
            # Calculate final confidence
            confidence = self._calculate_confidence(original_text, normalized_text, transformations_applied)
            
            return NormalizationResult(
                original_skill=original_text,
                normalized_skill=normalized_text,
                canonical_name=normalized_text,
                category=category,
                confidence=confidence,
                normalization_method=method,
                transformations_applied=transformations_applied
            )
        
        except Exception as e:
            logger.error(f"Skill normalization failed for '{skill_text}': {e}")
            return NormalizationResult(
                original_skill=original_text,
                normalized_skill=skill_text,
                canonical_name=skill_text,
                category=SkillCategory.TECHNICAL,
                confidence=0.0,
                normalization_method='failed',
                transformations_applied=[]
            )
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text."""
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove leading/trailing whitespace
        text = text.strip()
        return text
    
    def _normalize_case(self, text: str) -> str:
        """Normalize case in text."""
        # Convert to lowercase for consistency
        return text.lower()
    
    def _apply_patterns(self, text: str) -> str:
        """Apply normalization patterns."""
        result = text
        for pattern, replacement in self.compiled_patterns.items():
            result = pattern.sub(replacement, result)
        return result
    
    def _expand_abbreviations(self, text: str) -> str:
        """Expand common abbreviations."""
        words = text.split()
        expanded_words = []
        
        for word in words:
            word_lower = word.lower()
            if word_lower in self.abbreviation_map:
                expanded_words.append(self.abbreviation_map[word_lower])
            else:
                expanded_words.append(word)
        
        return ' '.join(expanded_words)
    
    def _normalize_variations(self, text: str) -> str:
        """Normalize common skill variations."""
        text_lower = text.lower()
        
        # Check for exact variations
        if text_lower in self.variation_map:
            return self.variation_map[text_lower]
        
        # Check for partial matches
        for variation, canonical in self.variation_map.items():
            if variation in text_lower or text_lower in variation:
                return canonical
        
        return text
    
    def _normalize_with_taxonomy(self, text: str) -> str:
        """Normalize using taxonomy information."""
        if not self.taxonomy:
            return text
        
        # Try exact match first
        skill_entry = self.taxonomy.get_skill(text)
        if skill_entry:
            return skill_entry.canonical_name
        
        # Try fuzzy matching
        search_results = self.taxonomy.search_skills(text, max_results=1)
        if search_results and search_results[0][1] > 0.8:  # High similarity threshold
            return search_results[0][0].canonical_name
        
        return text
    
    def _final_cleanup(self, text: str) -> str:
        """Final cleanup of normalized text."""
        # Remove any remaining special characters
        text = re.sub(r'[^\w\s]', ' ', text)
        # Normalize whitespace again
        text = self._normalize_whitespace(text)
        return text
    
    def _determine_category(self, skill_name: str) -> SkillCategory:
        """Determine skill category from normalized name."""
        if self.taxonomy:
            skill_entry = self.taxonomy.get_skill(skill_name)
            if skill_entry:
                return skill_entry.category
        
        # Fallback category determination based on keywords
        skill_lower = skill_name.lower()
        
        # Technical indicators
        technical_keywords = ['python', 'java', 'javascript', 'react', 'aws', 'docker', 'sql', 'database']
        if any(keyword in skill_lower for keyword in technical_keywords):
            return SkillCategory.TECHNICAL
        
        # Soft skill indicators
        soft_skill_keywords = ['communication', 'leadership', 'teamwork', 'problem solving', 'time management']
        if any(keyword in skill_lower for keyword in soft_skill_keywords):
            return SkillCategory.SOFT_SKILLS
        
        # Methodology indicators
        methodology_keywords = ['agile', 'scrum', 'devops', 'waterfall']
        if any(keyword in skill_lower for keyword in methodology_keywords):
            return SkillCategory.METHODOLOGIES
        
        # Default to technical
        return SkillCategory.TECHNICAL
    
    def _calculate_confidence(self, original: str, normalized: str, transformations: List[str]) -> float:
        """Calculate confidence score for normalization."""
        confidence = 0.5  # Base confidence
        
        # Boost for successful transformations
        confidence += len(transformations) * 0.1
        
        # Boost for exact match with taxonomy
        if self.taxonomy and self.taxonomy.get_skill(normalized):
            confidence += 0.3
        
        # Boost for minimal changes
        if len(transformations) <= 2:
            confidence += 0.1
        
        # Reduce confidence for many transformations
        if len(transformations) > 4:
            confidence -= 0.2
        
        # Boost for maintaining word count (for multi-word skills)
        original_words = len(original.split())
        normalized_words = len(normalized.split())
        if original_words == normalized_words:
            confidence += 0.1
        
        return min(max(confidence, 0.0), 1.0)
    
    def normalize_skills_batch(self, skills: List[str]) -> List[NormalizationResult]:
        """
        Normalize multiple skills in batch.
        
        Args:
            skills: List of skill strings to normalize
            
        Returns:
            List of NormalizationResult objects
        """
        results = []
        
        for skill in skills:
            result = self.normalize_skill(skill)
            results.append(result)
        
        return results
    
    def get_normalization_statistics(self, results: List[NormalizationResult]) -> Dict[str, Any]:
        """
        Get statistics for normalization results.
        
        Args:
            results: List of NormalizationResult objects
            
        Returns:
            Dictionary with normalization statistics
        """
        if not results:
            return {}
        
        stats = {
            'total_skills': len(results),
            'successful_normalizations': sum(1 for r in results if r.confidence > 0.5),
            'average_confidence': sum(r.confidence for r in results) / len(results),
            'transformation_counts': {},
            'normalization_methods': {},
            'category_distribution': {}
        }
        
        # Count transformations
        for result in results:
            for transformation in result.transformations_applied:
                stats['transformation_counts'][transformation] = stats['transformation_counts'].get(transformation, 0) + 1
        
        # Count methods
        for result in results:
            method = result.normalization_method
            stats['normalization_methods'][method] = stats['normalization_methods'].get(method, 0) + 1
        
        # Count categories
        for result in results:
            category = result.category.value
            stats['category_distribution'][category] = stats['category_distribution'].get(category, 0) + 1
        
        return stats
    
    def add_custom_variation(self, variation: str, canonical: str):
        """
        Add a custom skill variation.
        
        Args:
            variation: Variation to normalize
            canonical: Canonical form
        """
        self.SKILL_VARIATIONS[variation.lower()] = canonical.lower()
        self.variation_map[variation.lower()] = canonical.lower()
        logger.info(f"Added custom variation: {variation} -> {canonical}")
    
    def add_custom_abbreviation(self, abbreviation: str, expansion: str):
        """
        Add a custom abbreviation expansion.
        
        Args:
            abbreviation: Abbreviation to expand
            expansion: Full expansion
        """
        self.ABBREVIATION_EXPANSIONS[abbreviation.lower()] = expansion.lower()
        self.abbreviation_map[abbreviation.lower()] = expansion.lower()
        logger.info(f"Added custom abbreviation: {abbreviation} -> {expansion}")
    
    def add_custom_pattern(self, pattern: str, replacement: str):
        """
        Add a custom normalization pattern.
        
        Args:
            pattern: Regex pattern
            replacement: Replacement string
        """
        self.NORMALIZATION_PATTERNS[pattern] = replacement
        self._compile_patterns()
        logger.info(f"Added custom pattern: {pattern} -> {replacement}")
    
    def is_valid_skill(self, skill_text: str) -> bool:
        """
        Check if a skill text is valid for normalization.
        
        Args:
            skill_text: Skill text to validate
            
        Returns:
            True if valid, False otherwise
        """
        if not skill_text or len(skill_text.strip()) < 2:
            return False
        
        # Check for minimum word requirements
        words = skill_text.split()
        if len(words) > 5:  # Too many words for a skill
            return False
        
        # Check for invalid characters
        if re.search(r'[^\w\s\-\.]', skill_text):
            return False
        
        return True
    
    def export_normalization_rules(self, file_path: str):
        """
        Export normalization rules to file.
        
        Args:
            file_path: Path to export file
        """
        import json
        
        rules = {
            'variations': self.SKILL_VARIATIONS,
            'abbreviations': self.ABBREVIATION_EXPANSIONS,
            'patterns': self.NORMALIZATION_PATTERNS
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(rules, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Normalization rules exported to {file_path}")
    
    def import_normalization_rules(self, file_path: str):
        """
        Import normalization rules from file.
        
        Args:
            file_path: Path to import file
        """
        import json
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                rules = json.load(f)
            
            if 'variations' in rules:
                self.SKILL_VARIATIONS.update(rules['variations'])
            
            if 'abbreviations' in rules:
                self.ABBREVIATION_EXPANSIONS.update(rules['abbreviations'])
            
            if 'patterns' in rules:
                self.NORMALIZATION_PATTERNS.update(rules['patterns'])
            
            # Rebuild lookup maps and patterns
            self._build_lookup_maps()
            self._compile_patterns()
            
            logger.info(f"Normalization rules imported from {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to import normalization rules: {e}")
