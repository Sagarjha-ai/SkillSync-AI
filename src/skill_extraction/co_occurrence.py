"""
Skill Co-occurrence and Pattern Detection Module

Detects skill co-occurrence patterns, relationships, and clusters within documents
to provide insights into skill combinations and dependencies.
"""

import re
from typing import Dict, List, Optional, Tuple, Set, Any
from dataclasses import dataclass, field
from datetime import datetime
import logging
from collections import defaultdict, Counter
import itertools

# spaCy imports
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

# Network analysis imports (optional)
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

from .taxonomy import SkillTaxonomy, SkillEntry, SkillCategory

logger = logging.getLogger(__name__)

@dataclass
class SkillCoOccurrence:
    """Represents a co-occurrence relationship between skills"""
    skill1: str
    skill2: str
    co_occurrence_count: int
    co_occurrence_frequency: float
    context_windows: List[str]
    document_sections: List[str]
    relationship_strength: float
    pattern_type: str  # 'direct', 'indirect', 'section_based', 'sentence_based'
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class SkillCluster:
    """Represents a cluster of related skills"""
    cluster_id: str
    skills: List[str]
    cluster_strength: float
    dominant_category: SkillCategory
    context_patterns: List[str]
    common_sections: List[str]
    size: int = field(default_factory=lambda: len(lambda x: x.skills))
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class PatternAnalysis:
    """Result of pattern analysis"""
    total_skills: int
    co_occurrences: List[SkillCoOccurrence]
    skill_clusters: List[SkillCluster]
    network_metrics: Dict[str, Any]
    pattern_statistics: Dict[str, Any]
    processing_stats: Dict[str, Any]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class SkillCoOccurrenceAnalyzer:
    """
    Advanced skill co-occurrence and pattern detection analyzer.
    
    Features:
    - Multi-window co-occurrence detection
    - Sentence-level and section-level analysis
    - Skill clustering and community detection
    - Network analysis and metrics
    - Pattern frequency analysis
    - Context window analysis
    - Relationship strength calculation
    - Visualizable network generation
    """
    
    def __init__(self, taxonomy: SkillTaxonomy, config: Optional[Dict] = None):
        """
        Initialize skill co-occurrence analyzer.
        
        Args:
            taxonomy: SkillTaxonomy instance
            config: Configuration dictionary
        """
        self.taxonomy = taxonomy
        self.config = config or {}
        
        # Configuration options
        self.enable_sentence_analysis = self.config.get('enable_sentence_analysis', True)
        self.enable_section_analysis = self.config.get('enable_section_analysis', True)
        self.enable_network_analysis = self.config.get('enable_network_analysis', True)
        self.enable_clustering = self.config.get('enable_clustering', True)
        self.context_window_sizes = self.config.get('context_window_sizes', [50, 100, 200])
        self.min_co_occurrence_threshold = self.config.get('min_co_occurrence_threshold', 2)
        self.relationship_strength_threshold = self.config.get('relationship_strength_threshold', 0.1)
        self.max_co_occurrences_per_skill = self.config.get('max_co_occurrences_per_skill', 50)
        self.spacy_model = self.config.get('spacy_model', 'en_core_web_sm')
        
        # Initialize NLP components
        self.nlp = None
        if SPACY_AVAILABLE and self.enable_sentence_analysis:
            try:
                self.nlp = spacy.load(self.spacy_model)
                logger.info(f"Loaded spaCy model: {self.spacy_model}")
            except OSError:
                logger.warning(f"spaCy model {self.spacy_model} not found, sentence analysis disabled")
                self.enable_sentence_analysis = False
        
        # Initialize network analysis
        self.networkx_available = NETWORKX_AVAILABLE and self.enable_network_analysis
        
        logger.info("SkillCoOccurrenceAnalyzer initialized")
    
    def analyze_patterns(self, text: str, skills: List[str], document_type: str = 'resume') -> PatternAnalysis:
        """
        Analyze skill co-occurrence patterns in text.
        
        Args:
            text: Document text
            skills: List of extracted skills
            document_type: Type of document
            
        Returns:
            PatternAnalysis with co-occurrence data and clusters
        """
        if not text or not skills:
            return PatternAnalysis(
                total_skills=0,
                co_occurrences=[],
                skill_clusters=[],
                network_metrics={},
                pattern_statistics={},
                processing_stats={'error': 'Empty text or skills provided'}
            )
        
        try:
            # Step 1: Find skill positions in text
            skill_positions = self._find_skill_positions(skills, text)
            
            # Step 2: Detect co-occurrences
            co_occurrences = self._detect_co_occurrences(skill_positions, text)
            
            # Step 3: Analyze patterns and clusters
            skill_clusters = []
            if self.enable_clustering:
                skill_clusters = self._detect_skill_clusters(co_occurrences)
            
            # Step 4: Calculate network metrics
            network_metrics = {}
            if self.networkx_available:
                network_metrics = self._calculate_network_metrics(co_occurrences)
            
            # Step 5: Calculate pattern statistics
            pattern_stats = self._calculate_pattern_statistics(co_occurrences, skill_clusters)
            
            # Step 6: Processing statistics
            processing_stats = self._calculate_processing_stats(skills, co_occurrences)
            
            return PatternAnalysis(
                total_skills=len(skills),
                co_occurrences=co_occurrences,
                skill_clusters=skill_clusters,
                network_metrics=network_metrics,
                pattern_statistics=pattern_stats,
                processing_stats=processing_stats
            )
        
        except Exception as e:
            logger.error(f"Pattern analysis failed: {e}")
            return PatternAnalysis(
                total_skills=len(skills),
                co_occurrences=[],
                skill_clusters=[],
                network_metrics={},
                pattern_statistics={},
                processing_stats={'error': str(e)}
            )
    
    def _find_skill_positions(self, skills: List[str], text: str) -> Dict[str, List[Tuple[int, int]]]:
        """Find all positions of skills in text."""
        skill_positions = defaultdict(list)
        
        for skill in skills:
            # Find exact matches
            pattern = re.compile(r'\b' + re.escape(skill) + r'\b', re.IGNORECASE)
            for match in pattern.finditer(text):
                skill_positions[skill].append((match.start(), match.end()))
            
            # Find variations using taxonomy
            if self.taxonomy:
                skill_entry = self.taxonomy.get_skill(skill)
                if skill_entry:
                    # Check synonyms
                    for synonym in skill_entry.synonyms:
                        synonym_pattern = re.compile(r'\b' + re.escape(synonym) + r'\b', re.IGNORECASE)
                        for match in synonym_pattern.finditer(text):
                            skill_positions[skill].append((match.start(), match.end()))
        
        return dict(skill_positions)
    
    def _detect_co_occurrences(self, skill_positions: Dict[str, List[Tuple[int, int]]], 
                              text: str) -> List[SkillCoOccurrence]:
        """Detect skill co-occurrences using multiple window sizes."""
        co_occurrences = []
        skill_pairs = list(itertools.combinations(skill_positions.keys(), 2))
        
        for skill1, skill2 in skill_pairs:
            positions1 = skill_positions[skill1]
            positions2 = skill_positions[skill2]
            
            if not positions1 or not positions2:
                continue
            
            # Find co-occurrences for each window size
            all_co_occurrences = []
            
            for window_size in self.context_window_sizes:
                window_co_occurrences = self._find_window_co_occurrences(
                    skill1, positions1, skill2, positions2, text, window_size
                )
                all_co_occurrences.extend(window_co_occurrences)
            
            if all_co_occurrences:
                # Aggregate co-occurrences
                aggregated = self._aggregate_co_occurrences(skill1, skill2, all_co_occurrences)
                if aggregated.co_occurrence_count >= self.min_co_occurrence_threshold:
                    co_occurrences.append(aggregated)
        
        # Sort by relationship strength
        co_occurrences.sort(key=lambda x: x.relationship_strength, reverse=True)
        
        return co_occurrences
    
    def _find_window_co_occurrences(self, skill1: str, positions1: List[Tuple[int, int]], 
                                   skill2: str, positions2: List[Tuple[int, int]], 
                                   text: str, window_size: int) -> List[Dict[str, Any]]:
        """Find co-occurrences within a specific window size."""
        co_occurrences = []
        
        for pos1_start, pos1_end in positions1:
            for pos2_start, pos2_end in positions2:
                # Calculate distance between skills
                distance = abs(pos1_start - pos2_start)
                
                if distance <= window_size:
                    # Get context window
                    window_start = min(pos1_start, pos2_start)
                    window_end = max(pos1_end, pos2_end)
                    context = text[window_start:window_end]
                    
                    # Determine pattern type
                    pattern_type = self._determine_pattern_type(pos1_start, pos2_start, text)
                    
                    co_occurrences.append({
                        'context': context,
                        'distance': distance,
                        'window_size': window_size,
                        'pattern_type': pattern_type,
                        'position1': (pos1_start, pos1_end),
                        'position2': (pos2_start, pos2_end)
                    })
        
        return co_occurrences
    
    def _determine_pattern_type(self, pos1: int, pos2: int, text: str) -> str:
        """Determine the type of co-occurrence pattern."""
        # Check if skills are in same sentence
        if self.nlp:
            doc = self.nlp(text)
            for sent in doc.sents:
                if (sent.start_char <= pos1 <= sent.end_char and 
                    sent.start_char <= pos2 <= sent.end_char):
                    return 'sentence_based'
        
        # Check if skills are in same section (basic heuristic)
        section_indicators = ['experience', 'skills', 'education', 'projects', 'requirements']
        text_lower = text.lower()
        
        # Look for section headers before both positions
        for indicator in section_indicators:
            pattern = rf'{indicator}.*?(?=\n\n|\n[A-Z]|\Z)'
            matches = list(re.finditer(pattern, text_lower, re.DOTALL | re.IGNORECASE))
            
            for match in matches:
                if (match.start() <= pos1 <= match.end() and 
                    match.start() <= pos2 <= match.end()):
                    return 'section_based'
        
        return 'direct'
    
    def _aggregate_co_occurrences(self, skill1: str, skill2: str, 
                                co_occurrences: List[Dict[str, Any]]) -> SkillCoOccurrence:
        """Aggregate multiple co-occurrences between the same skill pair."""
        total_count = len(co_occurrences)
        
        # Collect unique contexts and sections
        contexts = list(set(co['context'] for co in co_occurrences))
        pattern_types = list(set(co['pattern_type'] for co in co_occurrences))
        
        # Calculate relationship strength
        distances = [co['distance'] for co in co_occurrences]
        avg_distance = sum(distances) / len(distances) if distances else 0
        
        # Strength based on frequency and distance
        frequency_score = min(total_count / 10, 1.0)  # Normalize to 0-1
        distance_score = max(0, 1 - (avg_distance / 200))  # Closer skills are stronger
        
        relationship_strength = (frequency_score * 0.7 + distance_score * 0.3)
        
        # Determine dominant pattern type
        pattern_counts = Counter(co['pattern_type'] for co in co_occurrences)
        dominant_pattern = pattern_counts.most_common(1)[0][0] if pattern_counts else 'direct'
        
        return SkillCoOccurrence(
            skill1=skill1,
            skill2=skill2,
            co_occurrence_count=total_count,
            co_occurrence_frequency=total_count,  # Will be normalized later
            context_windows=contexts,
            document_sections=[],  # Will be filled if section analysis is enabled
            relationship_strength=relationship_strength,
            pattern_type=dominant_pattern
        )
    
    def _detect_skill_clusters(self, co_occurrences: List[SkillCoOccurrence]) -> List[SkillCluster]:
        """Detect clusters of related skills using network analysis."""
        if not self.networkx_available or not co_occurrences:
            return []
        
        try:
            # Create network graph
            G = nx.Graph()
            
            # Add edges based on co-occurrences
            for co in co_occurrences:
                if co.relationship_strength >= self.relationship_strength_threshold:
                    G.add_edge(co.skill1, co.skill2, weight=co.relationship_strength)
            
            # Detect communities (clusters)
            clusters = []
            if G.number_of_nodes() > 0:
                # Use community detection algorithm
                communities = nx.community.louvain_communities(G)
                
                for i, community in enumerate(communities):
                    if len(community) >= 2:  # Only include clusters with 2+ skills
                        cluster_skills = list(community)
                        
                        # Calculate cluster strength
                        cluster_strength = self._calculate_cluster_strength(cluster_skills, co_occurrences)
                        
                        # Determine dominant category
                        dominant_category = self._determine_dominant_category(cluster_skills)
                        
                        # Find common patterns
                        context_patterns = self._find_cluster_patterns(cluster_skills, co_occurrences)
                        
                        # Find common sections
                        common_sections = self._find_common_sections(cluster_skills, co_occurrences)
                        
                        cluster = SkillCluster(
                            cluster_id=f"cluster_{i}",
                            skills=cluster_skills,
                            cluster_strength=cluster_strength,
                            dominant_category=dominant_category,
                            context_patterns=context_patterns,
                            common_sections=common_sections
                        )
                        clusters.append(cluster)
            
            # Sort clusters by strength
            clusters.sort(key=lambda x: x.cluster_strength, reverse=True)
            
            return clusters
        
        except Exception as e:
            logger.error(f"Cluster detection failed: {e}")
            return []
    
    def _calculate_cluster_strength(self, skills: List[str], 
                                  co_occurrences: List[SkillCoOccurrence]) -> float:
        """Calculate the strength of a skill cluster."""
        if len(skills) < 2:
            return 0.0
        
        # Find all co-occurrences within this cluster
        cluster_co_occurrences = []
        skill_set = set(skills)
        
        for co in co_occurrences:
            if co.skill1 in skill_set and co.skill2 in skill_set:
                cluster_co_occurrences.append(co)
        
        if not cluster_co_occurrences:
            return 0.0
        
        # Calculate average relationship strength
        avg_strength = sum(co.relationship_strength for co in cluster_co_occurrences) / len(cluster_co_occurrences)
        
        # Calculate cluster density (actual connections / possible connections)
        possible_connections = len(skills) * (len(skills) - 1) / 2
        actual_connections = len(cluster_co_occurrences)
        density = actual_connections / possible_connections if possible_connections > 0 else 0
        
        # Combine strength and density
        cluster_strength = (avg_strength * 0.7 + density * 0.3)
        
        return cluster_strength
    
    def _determine_dominant_category(self, skills: List[str]) -> SkillCategory:
        """Determine the dominant skill category for a cluster."""
        category_counts = defaultdict(int)
        
        for skill in skills:
            skill_entry = self.taxonomy.get_skill(skill)
            if skill_entry:
                category_counts[skill_entry.category] += 1
        
        if category_counts:
            return max(category_counts, key=category_counts.get)
        
        return SkillCategory.TECHNICAL  # Default
    
    def _find_cluster_patterns(self, skills: List[str], 
                              co_occurrences: List[SkillCoOccurrence]) -> List[str]:
        """Find common context patterns for a cluster."""
        patterns = []
        
        # Collect all contexts for skills in this cluster
        skill_set = set(skills)
        all_contexts = []
        
        for co in co_occurrences:
            if co.skill1 in skill_set and co.skill2 in skill_set:
                all_contexts.extend(co.context_windows)
        
        # Find common words/phrases in contexts
        if all_contexts:
            # Simple pattern extraction - look for common words
            all_text = ' '.join(all_contexts).lower()
            words = re.findall(r'\b\w+\b', all_text)
            word_counts = Counter(words)
            
            # Get most common meaningful words (excluding common stop words)
            stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
            meaningful_words = [(word, count) for word, count in word_counts.most_common(10) 
                              if word not in stop_words and len(word) > 2]
            
            patterns = [word for word, count in meaningful_words[:5]]
        
        return patterns
    
    def _find_common_sections(self, skills: List[str], 
                             co_occurrences: List[SkillCoOccurrence]) -> List[str]:
        """Find common document sections for skills in a cluster."""
        sections = []
        
        # Collect all sections for skills in this cluster
        skill_set = set(skills)
        all_sections = []
        
        for co in co_occurrences:
            if co.skill1 in skill_set and co.skill2 in skill_set:
                all_sections.extend(co.document_sections)
        
        if all_sections:
            section_counts = Counter(all_sections)
            sections = [section for section, count in section_counts.most_common(3)]
        
        return sections
    
    def _calculate_network_metrics(self, co_occurrences: List[SkillCoOccurrence]) -> Dict[str, Any]:
        """Calculate network metrics for skill relationships."""
        if not self.networkx_available or not co_occurrences:
            return {}
        
        try:
            # Create network graph
            G = nx.Graph()
            
            # Add edges
            for co in co_occurrences:
                if co.relationship_strength >= self.relationship_strength_threshold:
                    G.add_edge(co.skill1, co.skill2, weight=co.relationship_strength)
            
            if G.number_of_nodes() == 0:
                return {}
            
            # Calculate basic metrics
            metrics = {
                'total_nodes': G.number_of_nodes(),
                'total_edges': G.number_of_edges(),
                'density': nx.density(G),
                'average_clustering': nx.average_clustering(G),
                'connected_components': nx.number_connected_components(G),
            }
            
            # Calculate centrality measures
            if G.number_of_edges() > 0:
                degree_centrality = nx.degree_centrality(G)
                betweenness_centrality = nx.betweenness_centrality(G)
                
                metrics['top_central_skills'] = [
                    {'skill': skill, 'centrality': centrality}
                    for skill, centrality in sorted(degree_centrality.items(), 
                                                  key=lambda x: x[1], reverse=True)[:10]
                ]
                
                metrics['top_bridging_skills'] = [
                    {'skill': skill, 'betweenness': betweenness}
                    for skill, betweenness in sorted(betweenness_centrality.items(), 
                                                    key=lambda x: x[1], reverse=True)[:10]
                ]
            
            return metrics
        
        except Exception as e:
            logger.error(f"Network metrics calculation failed: {e}")
            return {}
    
    def _calculate_pattern_statistics(self, co_occurrences: List[SkillCoOccurrence], 
                                    clusters: List[SkillCluster]) -> Dict[str, Any]:
        """Calculate pattern statistics."""
        if not co_occurrences:
            return {}
        
        stats = {
            'total_co_occurrences': len(co_occurrences),
            'pattern_types': {},
            'relationship_strength_distribution': {'high': 0, 'medium': 0, 'low': 0},
            'cluster_statistics': {},
            'top_skill_pairs': []
        }
        
        # Count pattern types
        for co in co_occurrences:
            pattern_type = co.pattern_type
            stats['pattern_types'][pattern_type] = stats['pattern_types'].get(pattern_type, 0) + 1
        
        # Distribution of relationship strengths
        for co in co_occurrences:
            if co.relationship_strength >= 0.7:
                stats['relationship_strength_distribution']['high'] += 1
            elif co.relationship_strength >= 0.4:
                stats['relationship_strength_distribution']['medium'] += 1
            else:
                stats['relationship_strength_distribution']['low'] += 1
        
        # Cluster statistics
        if clusters:
            stats['cluster_statistics'] = {
                'total_clusters': len(clusters),
                'average_cluster_size': sum(len(c.skills) for c in clusters) / len(clusters),
                'largest_cluster_size': max(len(c.skills) for c in clusters),
                'cluster_categories': {}
            }
            
            for cluster in clusters:
                category = cluster.dominant_category.value
                stats['cluster_statistics']['cluster_categories'][category] = \
                    stats['cluster_statistics']['cluster_categories'].get(category, 0) + 1
        
        # Top skill pairs by relationship strength
        stats['top_skill_pairs'] = [
            {
                'skill1': co.skill1,
                'skill2': co.skill2,
                'strength': co.relationship_strength,
                'count': co.co_occurrence_count
            }
            for co in sorted(co_occurrences, key=lambda x: x.relationship_strength, reverse=True)[:10]
        ]
        
        return stats
    
    def _calculate_processing_stats(self, skills: List[str], 
                                  co_occurrences: List[SkillCoOccurrence]) -> Dict[str, Any]:
        """Calculate processing statistics."""
        return {
            'skills_processed': len(skills),
            'co_occurrences_found': len(co_occurrences),
            'average_co_occurrences_per_skill': len(co_occurrences) / len(skills) if skills else 0,
            'context_windows_used': self.context_window_sizes,
            'network_analysis_enabled': self.networkx_available,
            'clustering_enabled': self.enable_clustering
        }
    
    def get_skill_relationships(self, skill: str, co_occurrences: List[SkillCoOccurrence], 
                              max_relationships: int = 10) -> List[SkillCoOccurrence]:
        """
        Get all relationships for a specific skill.
        
        Args:
            skill: Skill to find relationships for
            co_occurrences: List of co-occurrences
            max_relationships: Maximum number of relationships to return
            
        Returns:
            List of co-occurrences involving the skill
        """
        skill_relationships = [
            co for co in co_occurrences 
            if co.skill1 == skill or co.skill2 == skill
        ]
        
        # Sort by relationship strength
        skill_relationships.sort(key=lambda x: x.relationship_strength, reverse=True)
        
        return skill_relationships[:max_relationships]
    
    def get_related_skills(self, skill: str, co_occurrences: List[SkillCoOccurrence], 
                          threshold: float = 0.3) -> List[str]:
        """
        Get skills related to a specific skill above a threshold.
        
        Args:
            skill: Skill to find related skills for
            co_occurrences: List of co-occurrences
            threshold: Minimum relationship strength
            
        Returns:
            List of related skill names
        """
        related_skills = []
        
        for co in co_occurrences:
            if co.skill1 == skill and co.relationship_strength >= threshold:
                related_skills.append(co.skill2)
            elif co.skill2 == skill and co.relationship_strength >= threshold:
                related_skills.append(co.skill1)
        
        return related_skills
    
    def export_network_data(self, co_occurrences: List[SkillCoOccurrence], 
                           file_path: str, format: str = 'json'):
        """
        Export network data for visualization.
        
        Args:
            co_occurrences: List of co-occurrences
            file_path: Path to export file
            format: Export format ('json', 'gexf')
        """
        try:
            if format == 'json':
                # Export as JSON for web visualization
                nodes = []
                edges = []
                
                # Collect all unique skills
                skills = set()
                for co in co_occurrences:
                    skills.add(co.skill1)
                    skills.add(co.skill2)
                
                # Create nodes
                for skill in skills:
                    skill_entry = self.taxonomy.get_skill(skill)
                    nodes.append({
                        'id': skill,
                        'label': skill,
                        'category': skill_entry.category.value if skill_entry else 'unknown'
                    })
                
                # Create edges
                for co in co_occurrences:
                    edges.append({
                        'source': co.skill1,
                        'target': co.skill2,
                        'weight': co.relationship_strength,
                        'count': co.co_occurrence_count,
                        'type': co.pattern_type
                    })
                
                network_data = {
                    'nodes': nodes,
                    'edges': edges
                }
                
                import json
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(network_data, f, indent=2, ensure_ascii=False)
            
            elif format == 'gexf' and self.networkx_available:
                # Export as GEXF for Gephi
                G = nx.Graph()
                
                for co in co_occurrences:
                    if co.relationship_strength >= self.relationship_strength_threshold:
                        G.add_edge(co.skill1, co.skill2, weight=co.relationship_strength)
                
                nx.write_gexf(G, file_path)
            
            logger.info(f"Network data exported to {file_path}")
        
        except Exception as e:
            logger.error(f"Failed to export network data: {e}")
    
    def analyze_batch_patterns(self, documents: List[Tuple[str, List[str]]]) -> List[PatternAnalysis]:
        """
        Analyze patterns across multiple documents.
        
        Args:
            documents: List of (text, skills) tuples
            
        Returns:
            List of PatternAnalysis objects
        """
        results = []
        
        for text, skills in documents:
            analysis = self.analyze_patterns(text, skills)
            results.append(analysis)
        
        return results
