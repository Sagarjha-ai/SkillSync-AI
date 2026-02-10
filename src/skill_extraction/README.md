# Skill Extraction Module

A comprehensive skill extraction module for the Resume-Job Description Matching System that provides high-precision, high-recall skill extraction from preprocessed text using hybrid rule-based and ML-based approaches.

## 🚀 Features

### Core Functionality
- **Hybrid Extraction**: Combines rule-based and ML-based approaches for optimal accuracy
- **Comprehensive Taxonomy**: 1000+ predefined skills across multiple categories
- **Multi-word Skill Detection**: Accurate identification of complex skill expressions
- **Context-Aware Analysis**: Determines relevance and importance of extracted skills
- **Confidence Scoring**: Multi-factor confidence calculation with validation
- **Co-occurrence Analysis**: Detects skill relationships and patterns
- **Normalization**: Canonicalizes skills to consistent forms
- **Batch Processing**: Scalable processing of multiple documents

### Advanced Features
- **Network Analysis**: Skill relationship graphs and community detection
- **Pattern Detection**: Identifies skill clusters and co-occurrence patterns
- **Validation System**: Comprehensive validation rules and error handling
- **Performance Optimization**: Configurable performance vs accuracy trade-offs
- **Integration Ready**: Optimized output for downstream embedding and scoring
- **Extensible**: Easy addition of custom skills and rules

## 📁 Module Structure

```
src/skill_extraction/
├── __init__.py              # Module initialization and exports
├── taxonomy.py              # Skill taxonomy and knowledge base
├── extractor.py             # Hybrid skill extraction engine
├── normalizer.py            # Skill normalization and canonicalization
├── context_analyzer.py      # Context analysis and relevance scoring
├── co_occurrence.py         # Co-occurrence and pattern detection
├── confidence_scorer.py     # Confidence scoring and validation
├── pipeline.py              # Complete extraction pipeline
├── config.py                # Configuration management
└── README.md                # This file
```

## 🔧 Installation & Setup

### Dependencies

Install the required packages:

```bash
# Core NLP dependencies
pip install spacy nltk
python -m spacy download en_core_web_sm

# ML dependencies (optional but recommended)
pip install scikit-learn numpy

# Network analysis (optional)
pip install networkx

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

### Configuration

The module uses `config/skill_extraction_config.yaml` for configuration. Key settings include:

- **Pipeline settings**: Component enablement and processing options
- **Extraction settings**: Rule-based vs ML approach configuration
- **Normalization settings**: Text normalization options
- **Context analysis settings**: Context window and relevance thresholds
- **Co-occurrence settings**: Pattern detection and network analysis
- **Confidence scoring**: Multi-factor scoring configuration
- **Performance settings**: Caching, memory management, and batch processing

## 📖 Usage Examples

### Basic Skill Extraction

```python
from src.skill_extraction import SkillExtractionPipeline

# Initialize pipeline with default configuration
pipeline = SkillExtractionPipeline()

# Extract skills from resume
result = pipeline.extract_skills(resume_text, 'resume')

print(f"Extracted {len(result.extracted_skills)} skills")
for skill in result.extracted_skills:
    print(f"Skill: {skill.name}")
    print(f"Category: {skill.category.value}")
    print(f"Confidence: {skill.confidence:.2f}")
    print(f"Context: {skill.context_type}")
    print(f"Importance: {skill.importance_level}")
    print("---")
```

### Custom Configuration

```python
from src.skill_extraction import SkillExtractionPipeline, PipelineConfig

# Create custom configuration
config = PipelineConfig(
    enable_co_occurrence_analysis=True,
    enable_confidence_scoring=True,
    extraction_config={
        'use_ml_approach': True,
        'min_confidence_threshold': 0.7,
        'max_skills_per_document': 50
    },
    confidence_config={
        'enable_context_scoring': True,
        'enable_taxonomy_validation': True
    }
)

# Initialize pipeline with custom config
pipeline = SkillExtractionPipeline(config=config)
```

### Individual Component Usage

```python
from src.skill_extraction import SkillTaxonomy, SkillExtractor, SkillNormalizer

# Load taxonomy
taxonomy = SkillTaxonomy()

# Extract skills
extractor = SkillExtractor(taxonomy)
extraction_result = extractor.extract_skills(text, 'resume')

# Normalize skills
normalizer = SkillNormalizer(taxonomy)
for skill in extraction_result.extracted_skills:
    norm_result = normalizer.normalize_skill(skill.name)
    print(f"Original: {norm_result.original_skill}")
    print(f"Normalized: {norm_result.normalized_skill}")
    print(f"Canonical: {norm_result.canonical_name}")
```

### Context Analysis

```python
from src.skill_extraction import SkillContextAnalyzer

analyzer = SkillContextAnalyzer(taxonomy)
context_result = analyzer.analyze_context(text, skills, 'resume')

# Get high-relevance skills
high_relevance = analyzer.get_high_relevance_skills(
    context_result.context_analyses, threshold=0.7
)

# Get skills by section
skills_by_section = analyzer.get_skills_by_section(context_result.context_analyses)
```

### Co-occurrence Analysis

```python
from src.skill_extraction import SkillCoOccurrenceAnalyzer

co_analyzer = SkillCoOccurrenceAnalyzer(taxonomy)
pattern_result = co_analyzer.analyze_patterns(text, skills, 'resume')

# Get skill relationships
for co_occurrence in pattern_result.co_occurrences:
    print(f"{co_occurrence.skill1} <-> {co_occurrence.skill2}")
    print(f"Strength: {co_occurrence.relationship_strength:.2f}")
    print(f"Count: {co_occurrence.co_occurrence_count}")
    print("---")

# Get skill clusters
for cluster in pattern_result.skill_clusters:
    print(f"Cluster {cluster.cluster_id}: {cluster.skills}")
    print(f"Dominant category: {cluster.dominant_category.value}")
```

### Confidence Scoring

```python
from src.skill_extraction import ConfidenceScorer

scorer = ConfidenceScorer(taxonomy)
scoring_results = scorer.score_skills_batch(skills_data)

# Filter skills by confidence
high_confidence = scorer.filter_skills_by_confidence(
    scoring_results, min_confidence=0.8
)

# Get confidence statistics
stats = scorer.get_confidence_statistics(scoring_results)
print(f"Average confidence: {stats['average_confidence']:.2f}")
```

## 🔧 Component Details

### Skill Taxonomy

Comprehensive skill knowledge base with 1000+ skills:

```python
from src.skill_extraction import SkillTaxonomy

taxonomy = SkillTaxonomy()

# Search for skills
results = taxonomy.search_skills("python", max_results=5)
for skill, similarity in results:
    print(f"{skill.name} (similarity: {similarity:.2f})")

# Get skills by category
technical_skills = taxonomy.get_skills_by_category(SkillCategory.TECHNICAL)
print(f"Found {len(technical_skills)} technical skills")

# Get related skills
relationships = taxonomy.get_related_skills("python", "related")
for rel in relationships:
    print(f"Related to: {rel.skill2} (strength: {rel.strength})")
```

### Skill Extractor

Hybrid extraction engine combining rule-based and ML approaches:

```python
from src.skill_extraction import SkillExtractor

extractor = SkillExtractor(taxonomy, {
    'use_rule_based': True,
    'use_ml_approach': True,
    'min_confidence_threshold': 0.6
})

result = extractor.extract_skills(text, 'resume')

# Get extraction statistics
stats = result.extraction_stats
print(f"Extraction method distribution: {stats['extraction_methods']}")
print(f"Category distribution: {stats['skill_categories']}")
```

### Skill Normalizer

Advanced normalization with custom rules and patterns:

```python
from src.skill_extraction import SkillNormalizer

normalizer = SkillNormalizer(taxonomy)
result = normalizer.normalize_skill("python programming")

print(f"Transformations: {result.transformations_applied}")
print(f"Confidence: {result.confidence}")

# Add custom rules
normalizer.add_custom_variation("py", "python")
normalizer.add_custom_abbreviation("js", "javascript")
```

### Context Analyzer

Context-aware relevance and importance analysis:

```python
from src.skill_extraction import SkillContextAnalyzer

analyzer = SkillContextAnalyzer(taxonomy)
result = analyzer.analyze_context(text, skills, 'resume')

# Get context summary
summary = analyzer.get_context_summary(result.context_analyses)
print(f"Most common context type: {summary['most_common_context_type']}")
print(f"Most common section: {summary['most_common_section']}")
```

### Co-occurrence Analyzer

Advanced pattern detection and network analysis:

```python
from src.skill_extraction import SkillCoOccurrenceAnalyzer

analyzer = SkillCoOccurrenceAnalyzer(taxonomy)
result = analyzer.analyze_patterns(text, skills, 'resume')

# Export network data for visualization
analyzer.export_network_data(result.co_occurrences, 'skills_network.json')

# Get network metrics
metrics = result.network_metrics
print(f"Network density: {metrics['density']:.3f}")
print(f"Average clustering: {metrics['average_clustering']:.3f}")
```

### Confidence Scorer

Multi-factor confidence scoring with validation:

```python
from src.skill_extraction import ConfidenceScorer

scorer = ConfidenceScorer(taxonomy)
result = scorer.score_skill_confidence(
    skill_name="python",
    original_confidence=0.8,
    context_analysis=context_analysis,
    extraction_method="rule_based"
)

print(f"Final confidence: {result.final_confidence:.2f}")
print(f"Confidence level: {result.confidence_level}")
print(f"Recommendation: {result.recommendation}")

# Get factor breakdown
factors = result.confidence_factors
print(f"Context relevance: {factors.context_relevance_score:.2f}")
print(f"Taxonomy match: {factors.taxonomy_match_score:.2f}")
```

## ⚙️ Configuration

### Pipeline Configuration

```python
from src.skill_extraction import PipelineConfig

config = PipelineConfig(
    # Component enablement
    enable_normalization=True,
    enable_context_analysis=True,
    enable_co_occurrence_analysis=True,
    enable_confidence_scoring=True,
    
    # Performance settings
    batch_size=100,
    max_workers=8,
    
    # Extraction settings
    extraction_config={
        'use_rule_based': True,
        'use_ml_approach': True,
        'min_confidence_threshold': 0.6
    }
)
```

### Environment Variables

Override configuration with environment variables:

```bash
export SKILL_EXTRACTION_ENABLE_ML=true
export SKILL_EXTRACTION_MIN_CONFIDENCE=0.7
export SKILL_EXTRACTION_BATCH_SIZE=200
export SKILL_EXTRACTION_ENABLE_COOCCURRENCE=true
```

## 📊 Performance Optimization

### Batch Processing

```python
# Configure for high-performance batch processing
config = PipelineConfig(
    batch_size=1000,
    max_workers=8
)

pipeline = SkillExtractionPipeline(config=config)
results = pipeline.extract_skills_batch(large_text_list)
```

### Performance vs Accuracy Trade-offs

```python
# Optimize for performance
config_manager.optimize_for_performance()

# Optimize for accuracy
config_manager.optimize_for_accuracy()
```

### Memory Management

```python
# Monitor memory usage
config = PipelineConfig(
    enable_caching=True,
    max_skills_per_document=100
)

# Get performance statistics
summary = pipeline.get_pipeline_summary(results)
print(f"Average processing time: {summary['average_processing_time']}")
```

## 🧪 Testing

### Unit Tests

```bash
# Run all tests
python -m pytest tests/unit/skill_extraction/

# Run specific component tests
python -m pytest tests/unit/test_taxonomy.py
python -m pytest tests/unit/test_extractor.py
```

### Integration Tests

```bash
# Run integration tests
python -m pytest tests/integration/test_skill_extraction_pipeline.py
```

### Performance Benchmarks

```bash
# Run performance benchmarks
python tests/benchmarks/test_extraction_performance.py
```

## 🚨 Error Handling

### Common Issues

1. **spaCy Model Not Found**
   ```bash
   python -m spacy download en_core_web_sm
   ```

2. **NLTK Data Missing**
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('wordnet')
   ```

3. **Memory Issues**
   - Reduce `batch_size` in configuration
   - Disable co-occurrence analysis for large documents
   - Use performance optimization mode

4. **Low Confidence Scores**
   - Adjust confidence thresholds
   - Enable ML-based extraction
   - Improve context analysis settings

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

Or via configuration:

```yaml
logging:
  level: DEBUG
  console: true
```

## 📈 Advanced Features

### Custom Taxonomy

```python
# Add custom skills to taxonomy
from src.skill_extraction import SkillTaxonomy, SkillEntry, SkillCategory

custom_skill = SkillEntry(
    name="React Native",
    canonical_name="react_native",
    category=SkillCategory.TECHNICAL,
    subcategory="mobile_frameworks",
    synonyms=["reactnative", "rn"],
    context_keywords=["mobile", "ios", "android", "react"]
)

taxonomy.add_skill(custom_skill)
```

### Custom Validation Rules

```python
# Add custom validation rules
scorer.add_custom_validation_rule("tech_skill_validation", {
    "required_context_keywords": ["programming", "development", "technical"],
    "min_confidence_threshold": 0.7
})
```

### Network Analysis

```python
# Export skill network for visualization
analyzer = SkillCoOccurrenceAnalyzer(taxonomy)
result = analyzer.analyze_patterns(text, skills)

# Export for Gephi
analyzer.export_network_data(result.co_occurrences, 'skills_network.gexf', 'gexf')

# Export for web visualization
analyzer.export_network_data(result.co_occurrences, 'skills_network.json', 'json')
```

## 🔧 Integration

### With Preprocessing Module

```python
from src.preprocessing import PreprocessingPipeline
from src.skill_extraction import SkillExtractionPipeline

# Preprocess text
preprocessing_pipeline = PreprocessingPipeline()
preprocessing_result = preprocessing_pipeline.process_text(raw_text, 'resume')

# Extract skills from preprocessed text
skill_pipeline = SkillExtractionPipeline()
skill_result = skill_pipeline.extract_skills(
    preprocessing_result.final_text, 'resume'
)
```

### With Embedding Generation

```python
# Extract skills optimized for embeddings
config = PipelineConfig(
    extraction_config={
        'max_skills_per_document': 50,
        'min_confidence_threshold': 0.7
    }
)

pipeline = SkillExtractionPipeline(config)
result = pipeline.extract_skills(text, 'resume')

# Use extracted skills for embedding
skill_names = [skill.canonical_name for skill in result.extracted_skills]
embeddings = generate_embeddings(skill_names)
```

### With Scoring System

```python
# Use confidence scores in matching algorithm
def calculate_match_score(resume_skills, jd_skills):
    resume_confident = [s for s in resume_skills if s.confidence >= 0.7]
    jd_confident = [s for s in jd_skills if s.confidence >= 0.7]
    
    # Calculate skill overlap with confidence weighting
    overlap = 0
    for r_skill in resume_confident:
        for jd_skill in jd_confident:
            if r_skill.canonical_name == jd_skill.canonical_name:
                overlap += (r_skill.confidence + jd_skill.confidence) / 2
    
    return overlap / max(len(resume_confident), len(jd_confident))
```

## 📚 API Reference

### Main Classes

- **`SkillExtractionPipeline`**: Complete extraction pipeline
- **`SkillTaxonomy`**: Skill taxonomy and knowledge base
- **`SkillExtractor`**: Hybrid extraction engine
- **`SkillNormalizer`**: Skill normalization and canonicalization
- **`SkillContextAnalyzer`**: Context analysis and relevance scoring
- **`SkillCoOccurrenceAnalyzer`**: Co-occurrence and pattern detection
- **`ConfidenceScorer`**: Confidence scoring and validation
- **`SkillExtractionConfigManager`**: Configuration management

### Data Classes

- **`ExtractedSkillInfo`**: Complete skill information
- **`PipelineResult`**: Complete pipeline processing results
- **`SkillEntry`**: Taxonomy skill entry
- **`ContextAnalysis`**: Context analysis result
- **`SkillCoOccurrence`**: Co-occurrence relationship
- **`ScoringResult`**: Confidence scoring result

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

This module is part of the Resume-Job Description Matching System project.

## 🆘 Support

For issues and questions:
1. Check the logs for error details
2. Review configuration settings
3. Consult the troubleshooting guide
4. Create an issue with detailed information

## 🔮 Roadmap

### Planned Features

- **Multi-language Support**: Extend to non-English skills
- **Real-time Processing**: Streaming skill extraction
- **Domain Adaptation**: Industry-specific taxonomies
- **Advanced ML**: Neural confidence scoring
- **Visualization**: Built-in network visualization
- **API Service**: RESTful API for skill extraction
- **Performance**: GPU acceleration for ML components
