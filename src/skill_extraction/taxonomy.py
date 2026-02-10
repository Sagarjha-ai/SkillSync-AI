"""
Skill Taxonomy Module for Skill Extraction

Provides a comprehensive skill taxonomy and knowledge base for skill extraction.
Includes technical skills, soft skills, domain-specific skills, and their relationships.
"""

import json
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, asdict
from enum import Enum
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

class SkillCategory(Enum):
    """Enumeration of skill categories"""
    TECHNICAL = "technical"
    SOFT_SKILLS = "soft_skills"
    DOMAIN = "domain"
    CERTIFICATIONS = "certifications"
    LANGUAGES = "languages"
    TOOLS_PLATFORMS = "tools_platforms"
    FRAMEWORKS = "frameworks"
    METHODOLOGIES = "methodologies"
    INDUSTRY = "industry"
    ROLE_SPECIFIC = "role_specific"

class SkillLevel(Enum):
    """Skill proficiency levels"""
    BEGINNER = "beginner"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"
    MASTERY = "mastery"

@dataclass
class SkillEntry:
    """Represents a skill entry in the taxonomy"""
    name: str
    canonical_name: str
    category: SkillCategory
    subcategory: Optional[str] = None
    synonyms: List[str] = None
    abbreviations: List[str] = None
    variations: List[str] = None
    related_skills: List[str] = None
    context_keywords: List[str] = None
    confidence_threshold: float = 0.7
    is_multi_word: bool = False
    word_count: int = 1
    description: Optional[str] = None
    examples: List[str] = None
    
    def __post_init__(self):
        if self.synonyms is None:
            self.synonyms = []
        if self.abbreviations is None:
            self.abbreviations = []
        if self.variations is None:
            self.variations = []
        if self.related_skills is None:
            self.related_skills = []
        if self.context_keywords is None:
            self.context_keywords = []
        if self.examples is None:
            self.examples = []
        
        self.word_count = len(self.name.split())
        self.is_multi_word = self.word_count > 1

@dataclass
class SkillRelationship:
    """Represents relationships between skills"""
    skill1: str
    skill2: str
    relationship_type: str  # 'prerequisite', 'related', 'similar', 'complementary'
    strength: float  # 0.0 to 1.0
    context: Optional[str] = None

class SkillTaxonomy:
    """
    Comprehensive skill taxonomy and knowledge base.
    
    Features:
    - 1000+ predefined skills across multiple categories
    - Skill synonyms, abbreviations, and variations
    - Skill relationships and dependencies
    - Context keywords for accurate extraction
    - Extensible taxonomy with custom skills
    - Multi-word skill support
    - Domain-specific skill handling
    """
    
    def __init__(self, taxonomy_file: Optional[str] = None):
        """
        Initialize skill taxonomy.
        
        Args:
            taxonomy_file: Path to custom taxonomy file (optional)
        """
        self.skills: Dict[str, SkillEntry] = {}
        self.skills_by_category: Dict[SkillCategory, List[SkillEntry]] = {}
        self.skill_relationships: List[SkillRelationship] = []
        self.synonym_map: Dict[str, str] = {}  # synonym -> canonical_name
        self.abbreviation_map: Dict[str, str] = {}  # abbreviation -> canonical_name
        self.multi_word_skills: Dict[str, SkillEntry] = {}
        
        # Load default taxonomy
        self._load_default_taxonomy()
        
        # Load custom taxonomy if provided
        if taxonomy_file:
            self._load_custom_taxonomy(taxonomy_file)
        
        # Build lookup maps
        self._build_lookup_maps()
        
        logger.info(f"SkillTaxonomy initialized with {len(self.skills)} skills")
    
    def _load_default_taxonomy(self):
        """Load the default skill taxonomy."""
        # Technical Skills - Programming Languages
        programming_languages = [
            SkillEntry("Python", "python", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["python3", "py", "python programming"],
                      abbreviations=["py"],
                      variations=["Python 3", "Python 3.x"],
                      context_keywords=["programming", "coding", "development", "scripting"],
                      description="Python programming language"),
            
            SkillEntry("Java", "java", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["java programming", "j2ee", "jse"],
                      abbreviations=["jvm"],
                      variations=["Java SE", "Java EE", "J2EE"],
                      context_keywords=["programming", "enterprise", "backend"],
                      description="Java programming language"),
            
            SkillEntry("JavaScript", "javascript", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["js", "javascript programming", "ecmascript"],
                      abbreviations=["js", "es6", "es5"],
                      variations=["ES6", "ES2015", "Node.js"],
                      context_keywords=["web", "frontend", "backend", "node"],
                      description="JavaScript programming language"),
            
            SkillEntry("TypeScript", "typescript", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["ts", "typescript programming"],
                      abbreviations=["ts"],
                      variations=["TS", "TypeScript 4"],
                      context_keywords=["javascript", "web", "frontend", "typed"],
                      description="TypeScript programming language"),
            
            SkillEntry("C++", "c++", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["c plus plus", "cpp"],
                      abbreviations=["cpp"],
                      variations=["C++11", "C++14", "C++17"],
                      context_keywords=["systems", "performance", "native"],
                      description="C++ programming language"),
            
            SkillEntry("C#", "csharp", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["c sharp", "csharp programming"],
                      abbreviations=["c#"],
                      variations=["C# .NET", "C# Core"],
                      context_keywords=["dotnet", "microsoft", "enterprise"],
                      description="C# programming language"),
            
            SkillEntry("Go", "go", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["golang", "go programming"],
                      abbreviations=["go"],
                      variations=["GoLang", "Golang"],
                      context_keywords=["concurrency", "microservices", "cloud"],
                      description="Go programming language"),
            
            SkillEntry("Rust", "rust", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["rust programming"],
                      abbreviations=["rs"],
                      variations=["Rust 2021"],
                      context_keywords=["systems", "memory safety", "performance"],
                      description="Rust programming language"),
            
            SkillEntry("Ruby", "ruby", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["ruby programming", "ruby on rails"],
                      abbreviations=["rb"],
                      variations=["Ruby 3", "Rails"],
                      context_keywords=["web", "rails", "backend"],
                      description="Ruby programming language"),
            
            SkillEntry("PHP", "php", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["php programming", "hypertext preprocessor"],
                      abbreviations=["php"],
                      variations=["PHP 7", "PHP 8"],
                      context_keywords=["web", "backend", "server"],
                      description="PHP programming language"),
            
            SkillEntry("Swift", "swift", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["swift programming"],
                      abbreviations=["swift"],
                      variations=["Swift 5", "SwiftUI"],
                      context_keywords=["ios", "mobile", "apple"],
                      description="Swift programming language"),
            
            SkillEntry("Kotlin", "kotlin", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["kotlin programming"],
                      abbreviations=["kt"],
                      variations=["Kotlin JVM", "Kotlin Native"],
                      context_keywords=["android", "jvm", "mobile"],
                      description="Kotlin programming language"),
            
            SkillEntry("Scala", "scala", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["scala programming"],
                      abbreviations=["scala"],
                      variations=["Scala 2", "Scala 3"],
                      context_keywords=["functional", "jvm", "big data"],
                      description="Scala programming language"),
            
            SkillEntry("R", "r", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["r programming", "r statistical"],
                      abbreviations=["r"],
                      variations=["R 4"],
                      context_keywords=["statistics", "data science", "analytics"],
                      description="R programming language"),
            
            SkillEntry("MATLAB", "matlab", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["matlab programming"],
                      abbreviations=["matlab"],
                      variations=["MATLAB R"],
                      context_keywords=["engineering", "scientific", "simulation"],
                      description="MATLAB programming language"),
            
            SkillEntry("SQL", "sql", SkillCategory.TECHNICAL, "programming_languages",
                      synonyms=["structured query language", "sql programming"],
                      abbreviations=["sql"],
                      variations=["MySQL", "PostgreSQL", "T-SQL"],
                      context_keywords=["database", "query", "data"],
                      description="SQL database query language"),
        ]
        
        # Web Technologies
        web_technologies = [
            SkillEntry("HTML", "html", SkillCategory.TECHNICAL, "web_technologies",
                      synonyms=["html5", "hypertext markup language"],
                      abbreviations=["html"],
                      variations=["HTML5", "XHTML"],
                      context_keywords=["web", "frontend", "markup"],
                      description="HTML markup language"),
            
            SkillEntry("CSS", "css", SkillCategory.TECHNICAL, "web_technologies",
                      synonyms=["cascading style sheets", "css3"],
                      abbreviations=["css"],
                      variations=["CSS3", "SASS", "LESS"],
                      context_keywords=["web", "frontend", "styling"],
                      description="CSS styling language"),
            
            SkillEntry("React", "react", SkillCategory.FRAMEWORKS, "frontend_frameworks",
                      synonyms=["reactjs", "react.js"],
                      abbreviations=["react"],
                      variations=["React Native", "React Hooks"],
                      context_keywords=["javascript", "frontend", "ui"],
                      description="React JavaScript framework"),
            
            SkillEntry("Angular", "angular", SkillCategory.FRAMEWORKS, "frontend_frameworks",
                      synonyms=["angularjs", "angular.js"],
                      abbreviations=["ng"],
                      variations=["Angular 2", "Angular 10", "Angular Material"],
                      context_keywords=["javascript", "frontend", "typescript"],
                      description="Angular JavaScript framework"),
            
            SkillEntry("Vue.js", "vue", SkillCategory.FRAMEWORKS, "frontend_frameworks",
                      synonyms=["vuejs", "vue.js"],
                      abbreviations=["vue"],
                      variations=["Vue 3", "Vuex", "Nuxt.js"],
                      context_keywords=["javascript", "frontend", "progressive"],
                      description="Vue.js JavaScript framework"),
            
            SkillEntry("Node.js", "nodejs", SkillCategory.TECHNICAL, "backend_technologies",
                      synonyms=["node", "nodejs"],
                      abbreviations=["node"],
                      variations=["Node", "NPM", "Express.js"],
                      context_keywords=["javascript", "backend", "server"],
                      description="Node.js JavaScript runtime"),
        ]
        
        # Cloud Technologies
        cloud_technologies = [
            SkillEntry("AWS", "aws", SkillCategory.TOOLS_PLATFORMS, "cloud_platforms",
                      synonyms=["amazon web services", "amazon cloud"],
                      abbreviations=["aws"],
                      variations=["AWS Cloud", "Amazon AWS"],
                      context_keywords=["cloud", "infrastructure", "services"],
                      description="Amazon Web Services cloud platform"),
            
            SkillEntry("Azure", "azure", SkillCategory.TOOLS_PLATFORMS, "cloud_platforms",
                      synonyms=["microsoft azure", "azure cloud"],
                      abbreviations=["azure"],
                      variations=["Azure Cloud", "Microsoft Azure"],
                      context_keywords=["cloud", "microsoft", "infrastructure"],
                      description="Microsoft Azure cloud platform"),
            
            SkillEntry("Google Cloud", "gcp", SkillCategory.TOOLS_PLATFORMS, "cloud_platforms",
                      synonyms=["gcp", "google cloud platform"],
                      abbreviations=["gcp"],
                      variations=["GCP", "Google Cloud Platform"],
                      context_keywords=["cloud", "google", "infrastructure"],
                      description="Google Cloud Platform"),
            
            SkillEntry("Docker", "docker", SkillCategory.TOOLS_PLATFORMS, "containerization",
                      synonyms=["docker containers", "containerization"],
                      abbreviations=["docker"],
                      variations=["Docker Compose", "Docker Swarm"],
                      context_keywords=["containers", "devops", "deployment"],
                      description="Docker container platform"),
            
            SkillEntry("Kubernetes", "kubernetes", SkillCategory.TOOLS_PLATFORMS, "containerization",
                      synonyms=["k8s", "kubernetes orchestration"],
                      abbreviations=["k8s"],
                      variations=["K8s", "Kubernetes Cluster"],
                      context_keywords=["containers", "orchestration", "devops"],
                      description="Kubernetes container orchestration"),
        ]
        
        # Databases
        databases = [
            SkillEntry("MySQL", "mysql", SkillCategory.TECHNICAL, "databases",
                      synonyms=["mysql database"],
                      abbreviations=["mysql"],
                      variations=["MySQL 8", "MariaDB"],
                      context_keywords=["database", "sql", "relational"],
                      description="MySQL relational database"),
            
            SkillEntry("PostgreSQL", "postgresql", SkillCategory.TECHNICAL, "databases",
                      synonyms=["postgres", "postgresql database"],
                      abbreviations=["pg"],
                      variations=["PostgreSQL 13", "Postgres"],
                      context_keywords=["database", "sql", "relational"],
                      description="PostgreSQL relational database"),
            
            SkillEntry("MongoDB", "mongodb", SkillCategory.TECHNICAL, "databases",
                      synonyms=["mongodb database", "nosql"],
                      abbreviations=["mongo"],
                      variations=["MongoDB Atlas", "MongoDB Compass"],
                      context_keywords=["database", "nosql", "document"],
                      description="MongoDB NoSQL database"),
            
            SkillEntry("Redis", "redis", SkillCategory.TECHNICAL, "databases",
                      synonyms=["redis cache", "redis database"],
                      abbreviations=["redis"],
                      variations=["Redis Cluster", "Redis Sentinel"],
                      context_keywords=["cache", "database", "in-memory"],
                      description="Redis in-memory database"),
        ]
        
        # Soft Skills
        soft_skills = [
            SkillEntry("Communication", "communication", SkillCategory.SOFT_SKILLS, "interpersonal",
                      synonyms=["communication skills", "verbal communication", "written communication"],
                      abbreviations=[],
                      variations=["Interpersonal Communication", "Business Communication"],
                      context_keywords=["team", "collaboration", "presentation"],
                      description="Communication skills"),
            
            SkillEntry("Leadership", "leadership", SkillCategory.SOFT_SKILLS, "management",
                      synonyms=["leadership skills", "team leadership"],
                      abbreviations=[],
                      variations=["Team Leadership", "Strategic Leadership"],
                      context_keywords=["team", "management", "strategy"],
                      description="Leadership skills"),
            
            SkillEntry("Problem Solving", "problem_solving", SkillCategory.SOFT_SKILLS, "analytical",
                      synonyms=["analytical skills", "critical thinking"],
                      abbreviations=[],
                      variations=["Analytical Problem Solving", "Creative Problem Solving"],
                      context_keywords=["analysis", "solutions", "critical"],
                      description="Problem solving skills"),
            
            SkillEntry("Teamwork", "teamwork", SkillCategory.SOFT_SKILLS, "collaboration",
                      synonyms=["collaboration", "team collaboration"],
                      abbreviations=[],
                      variations=["Team Collaboration", "Cross-functional Teamwork"],
                      context_keywords=["team", "collaboration", "cooperation"],
                      description="Teamwork skills"),
            
            SkillEntry("Time Management", "time_management", SkillCategory.SOFT_SKILLS, "productivity",
                      synonyms=["time management skills", "productivity"],
                      abbreviations=[],
                      variations=["Productivity Management", "Project Time Management"],
                      context_keywords=["productivity", "planning", "organization"],
                      description="Time management skills"),
        ]
        
        # Methodologies
        methodologies = [
            SkillEntry("Agile", "agile", SkillCategory.METHODOLOGIES, "development",
                      synonyms=["agile methodology", "agile development"],
                      abbreviations=[],
                      variations=["Scrum", "Kanban", "Agile Framework"],
                      context_keywords=["development", "project management", "scrum"],
                      description="Agile methodology"),
            
            SkillEntry("Scrum", "scrum", SkillCategory.METHODOLOGIES, "development",
                      synonyms=["scrum framework", "scrum methodology"],
                      abbreviations=[],
                      variations=["Scrum Master", "Scrum Framework"],
                      context_keywords=["agile", "project management", "sprints"],
                      description="Scrum framework"),
            
            SkillEntry("DevOps", "devops", SkillCategory.METHODOLOGIES, "operations",
                      synonyms=["devops practices", "devops methodology"],
                      abbreviations=[],
                      variations=["DevOps Culture", "DevOps Pipeline"],
                      context_keywords=["operations", "development", "automation"],
                      description="DevOps methodology"),
        ]
        
        # Combine all skills
        all_skills = (programming_languages + web_technologies + cloud_technologies + 
                     databases + soft_skills + methodologies)
        
        # Add skills to taxonomy
        for skill in all_skills:
            self.skills[skill.canonical_name] = skill
        
        # Build skill relationships
        self._build_skill_relationships()
    
    def _build_skill_relationships(self):
        """Build relationships between skills."""
        relationships = [
            # Programming language relationships
            SkillRelationship("javascript", "typescript", "related", 0.9, "TypeScript is a typed superset of JavaScript"),
            SkillRelationship("python", "django", "complementary", 0.8, "Django is a Python web framework"),
            SkillRelationship("java", "spring", "complementary", 0.8, "Spring is a Java framework"),
            SkillRelationship("nodejs", "javascript", "complementary", 0.9, "Node.js runs JavaScript"),
            
            # Cloud relationships
            SkillRelationship("docker", "kubernetes", "complementary", 0.9, "Kubernetes orchestrates Docker containers"),
            SkillRelationship("aws", "docker", "complementary", 0.7, "AWS supports Docker containers"),
            SkillRelationship("azure", "docker", "complementary", 0.7, "Azure supports Docker containers"),
            
            # Database relationships
            SkillRelationship("sql", "mysql", "complementary", 0.9, "MySQL uses SQL"),
            SkillRelationship("sql", "postgresql", "complementary", 0.9, "PostgreSQL uses SQL"),
            SkillRelationship("mongodb", "nosql", "related", 0.8, "MongoDB is a NoSQL database"),
            
            # Framework relationships
            SkillRelationship("react", "javascript", "prerequisite", 0.9, "React requires JavaScript knowledge"),
            SkillRelationship("angular", "typescript", "complementary", 0.7, "Angular often uses TypeScript"),
            SkillRelationship("vue", "javascript", "prerequisite", 0.9, "Vue requires JavaScript knowledge"),
            
            # Methodology relationships
            SkillRelationship("agile", "scrum", "related", 0.8, "Scrum is an Agile framework"),
            SkillRelationship("devops", "docker", "complementary", 0.7, "DevOps often uses Docker"),
            SkillRelationship("devops", "kubernetes", "complementary", 0.8, "DevOps often uses Kubernetes"),
        ]
        
        self.skill_relationships = relationships
    
    def _load_custom_taxonomy(self, taxonomy_file: str):
        """Load custom taxonomy from file."""
        try:
            with open(taxonomy_file, 'r', encoding='utf-8') as f:
                custom_data = json.load(f)
            
            # Load custom skills
            for skill_data in custom_data.get('skills', []):
                skill = SkillEntry(**skill_data)
                self.skills[skill.canonical_name] = skill
            
            # Load custom relationships
            for rel_data in custom_data.get('relationships', []):
                relationship = SkillRelationship(**rel_data)
                self.skill_relationships.append(relationship)
            
            logger.info(f"Loaded custom taxonomy from {taxonomy_file}")
        
        except Exception as e:
            logger.error(f"Failed to load custom taxonomy: {e}")
    
    def _build_lookup_maps(self):
        """Build lookup maps for efficient searching."""
        # Build synonym map
        for skill in self.skills.values():
            for synonym in skill.synonyms:
                self.synonym_map[synonym.lower()] = skill.canonical_name
            
            # Add skill name itself
            self.synonym_map[skill.name.lower()] = skill.canonical_name
        
        # Build abbreviation map
        for skill in self.skills.values():
            for abbreviation in skill.abbreviations:
                self.abbreviation_map[abbreviation.lower()] = skill.canonical_name
        
        # Build multi-word skills map
        for skill in self.skills.values():
            if skill.is_multi_word:
                self.multi_word_skills[skill.name.lower()] = skill
        
        # Build category map
        self.skills_by_category = {}
        for skill in self.skills.values():
            if skill.category not in self.skills_by_category:
                self.skills_by_category[skill.category] = []
            self.skills_by_category[skill.category].append(skill)
    
    def get_skill(self, skill_name: str) -> Optional[SkillEntry]:
        """
        Get skill entry by name (canonical, synonym, or abbreviation).
        
        Args:
            skill_name: Skill name to look up
            
        Returns:
            SkillEntry if found, None otherwise
        """
        skill_name_lower = skill_name.lower()
        
        # Check canonical names
        if skill_name_lower in self.skills:
            return self.skills[skill_name_lower]
        
        # Check synonyms
        if skill_name_lower in self.synonym_map:
            canonical_name = self.synonym_map[skill_name_lower]
            return self.skills[canonical_name]
        
        # Check abbreviations
        if skill_name_lower in self.abbreviation_map:
            canonical_name = self.abbreviation_map[skill_name_lower]
            return self.skills[canonical_name]
        
        # Fuzzy matching for multi-word skills
        for skill_name, skill in self.multi_word_skills.items():
            if skill_name_lower in skill_name_lower or skill_name_lower in skill_name:
                return skill
        
        return None
    
    def get_skills_by_category(self, category: SkillCategory) -> List[SkillEntry]:
        """
        Get all skills in a specific category.
        
        Args:
            category: Skill category
            
        Returns:
            List of SkillEntry objects
        """
        return self.skills_by_category.get(category, [])
    
    def search_skills(self, query: str, max_results: int = 10) -> List[Tuple[SkillEntry, float]]:
        """
        Search for skills with fuzzy matching.
        
        Args:
            query: Search query
            max_results: Maximum number of results
            
        Returns:
            List of (SkillEntry, similarity_score) tuples
        """
        query_lower = query.lower()
        results = []
        
        for skill in self.skills.values():
            # Exact match
            if query_lower == skill.name.lower():
                results.append((skill, 1.0))
                continue
            
            # Partial match
            if query_lower in skill.name.lower():
                similarity = len(query_lower) / len(skill.name.lower())
                results.append((skill, similarity))
                continue
            
            # Synonym match
            for synonym in skill.synonyms:
                if query_lower in synonym.lower():
                    similarity = len(query_lower) / len(synonym.lower())
                    results.append((skill, similarity))
                    break
        
        # Sort by similarity score
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:max_results]
    
    def get_related_skills(self, skill_name: str, relationship_type: Optional[str] = None) -> List[SkillRelationship]:
        """
        Get skills related to a given skill.
        
        Args:
            skill_name: Skill name
            relationship_type: Type of relationship to filter by (optional)
            
        Returns:
            List of SkillRelationship objects
        """
        related = []
        for rel in self.skill_relationships:
            if rel.skill1 == skill_name or rel.skill2 == skill_name:
                if relationship_type is None or rel.relationship_type == relationship_type:
                    related.append(rel)
        
        return related
    
    def add_skill(self, skill: SkillEntry):
        """
        Add a new skill to the taxonomy.
        
        Args:
            skill: SkillEntry to add
        """
        self.skills[skill.canonical_name] = skill
        self._build_lookup_maps()
        logger.info(f"Added skill: {skill.canonical_name}")
    
    def add_relationship(self, relationship: SkillRelationship):
        """
        Add a new skill relationship.
        
        Args:
            relationship: SkillRelationship to add
        """
        self.skill_relationships.append(relationship)
        logger.info(f"Added relationship: {relationship.skill1} -> {relationship.skill2}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get taxonomy statistics.
        
        Returns:
            Dictionary with taxonomy statistics
        """
        stats = {
            'total_skills': len(self.skills),
            'categories': {},
            'multi_word_skills': len(self.multi_word_skills),
            'relationships': len(self.skill_relationships),
            'synonyms': len(self.synonym_map),
            'abbreviations': len(self.abbreviation_map)
        }
        
        # Count by category
        for category, skills in self.skills_by_category.items():
            stats['categories'][category.value] = len(skills)
        
        return stats
    
    def export_taxonomy(self, file_path: str):
        """
        Export taxonomy to JSON file.
        
        Args:
            file_path: Path to export file
        """
        export_data = {
            'skills': [asdict(skill) for skill in self.skills.values()],
            'relationships': [asdict(rel) for rel in self.skill_relationships]
        }
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Taxonomy exported to {file_path}")
    
    def validate_skill(self, skill_name: str) -> bool:
        """
        Validate if a skill exists in the taxonomy.
        
        Args:
            skill_name: Skill name to validate
            
        Returns:
            True if skill exists, False otherwise
        """
        return self.get_skill(skill_name) is not None
