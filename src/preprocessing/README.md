# Text Preprocessing Module

A comprehensive text preprocessing module for the Resume-Job Description Matching System that provides clean, semantically rich text optimized for downstream NLP processing.

## 🚀 Features

### Core Functionality
- **Text Cleaning**: Normalization, encoding standardization, boilerplate removal
- **Stopword Handling**: Domain-aware stopword removal with technical term preservation
- **Lemmatization**: Advanced linguistic processing with spaCy/NLTK support
- **Segmentation**: Sentence and section segmentation with structural preservation
- **Normalization**: Numerical expression, abbreviation, and acronym normalization
- **PII Detection**: Comprehensive PII detection with configurable masking
- **Pipeline Orchestration**: Unified pipeline with progress tracking and error handling

### Advanced Features
- **Configurable Pipeline**: Flexible step ordering and component configuration
- **Performance Optimization**: Batch processing, caching, and memory management
- **Traceability**: Detailed logging and intermediate result preservation
- **Quality Control**: Text quality validation and error handling
- **Integration Ready**: Optimized output for skill extraction and embedding generation

## 📁 Module Structure

```
src/preprocessing/
├── __init__.py              # Module initialization and exports
├── text_cleaner.py          # Text cleaning and normalization
├── stopwords.py             # Domain-aware stopword handling
├── lemmatizer.py           # Advanced lemmatization and linguistic processing
├── segmentation.py         # Sentence and section segmentation
├── normalizer.py           # Numerical and abbreviation normalization
├── pii_detector.py         # PII detection and masking
├── pipeline.py             # Complete preprocessing pipeline
├── config.py               # Configuration management
└── README.md               # This file
```

## 🔧 Installation & Setup

### Dependencies

Install the required packages:

```bash
# Core NLP dependencies
pip install spacy nltk
python -m spacy download en_core_web_sm

# Additional dependencies (optional)
pip install python-magic chardet

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

### Configuration

The module uses `config/preprocessing_config.yaml` for configuration. Key settings include:

- **Pipeline settings**: Component enablement and processing options
- **Text cleaning**: Normalization and cleaning options
- **Lemmatization**: NLP model and technical term preservation
- **PII detection**: Detection types and masking strategies
- **Performance**: Caching, memory management, and batch processing

## 📖 Usage Examples

### Basic Text Preprocessing

```python
from src.preprocessing import PreprocessingPipeline, PipelineConfig

# Initialize pipeline with default configuration
pipeline = PreprocessingPipeline()

# Process a resume
result = pipeline.process_text(resume_text, 'resume')

print(f"Original length: {len(result.original_text)}")
print(f"Processed length: {len(result.final_text)}")
print(f"Processing steps: {result.processing_steps}")
print(f"Processing time: {result.processing_time:.3f}s")
```

### Custom Configuration

```python
from src.preprocessing import PreprocessingPipeline, PipelineConfig

# Create custom configuration
config = PipelineConfig(
    enable_pii_detection=True,
    enable_lemmatization=True,
    pii_config={
        'masking_strategy': 'partial',
        'detect_emails': True,
        'detect_phones': True
    },
    lemmatizer_config={
        'use_spacy': True,
        'preserve_technical_terms': True
    }
)

# Initialize pipeline with custom config
pipeline = PreprocessingPipeline(config)
```

### Individual Component Usage

```python
from src.preprocessing import TextCleaner, StopwordHandler, TextLemmatizer

# Text cleaning
cleaner = TextCleaner()
cleaning_result = cleaner.clean_text(raw_text)

# Stopword removal
stopword_handler = StopwordHandler()
stopword_result = stopword_handler.remove_stopwords(cleaned_text)

# Lemmatization
lemmatizer = TextLemmatizer()
lemmatization_result = lemmatizer.lemmatize_text(processed_text)
```

### Batch Processing

```python
# Process multiple documents
texts = [resume1, resume2, resume3]
document_types = ['resume', 'resume', 'resume']

results = pipeline.process_batch(texts, document_types)

# Get batch summary
summary = pipeline.get_pipeline_summary(results)
print(f"Success rate: {summary['success_rate']:.1f}%")
print(f"Average processing time: {summary['average_processing_time']:.3f}s")
```

### Progress Tracking

```python
def progress_callback(progress):
    print(f"Progress: {progress['progress_percentage']:.1f}%")
    print(f"Current step: {progress['step']}")
    print(f"Text length: {progress['current_text_length']}")

# Process with progress tracking
result = pipeline.process_text(text, 'resume')
```

## 🔧 Component Details

### Text Cleaner

Handles comprehensive text cleaning and normalization:

```python
from src.preprocessing import TextCleaner

cleaner = TextCleaner({
    'preserve_case': False,
    'remove_boilerplate': True,
    'preserve_structure': True
})

result = cleaner.clean_text(text)
print(f"Boilerplate removed: {result.cleaning_stats['boilerplate_removed']}")
print(f"Length reduction: {result.cleaning_stats['length_reduction_percent']:.1f}%")
```

### Stopword Handler

Domain-aware stopword removal with technical term preservation:

```python
from src.preprocessing import StopwordHandler

handler = StopwordHandler()
result = handler.remove_stopwords(text)

print(f"Stopwords removed: {len(result.stopwords_removed)}")
print(f"Domain terms preserved: {len(result.domain_terms_preserved)}")

# Add custom domain terms
handler.add_custom_domain_terms(['react', 'vue', 'angular'])
```

### Text Lemmatizer

Advanced lemmatization with technical term preservation:

```python
from src.preprocessing import TextLemmatizer

lemmatizer = TextLemmatizer({
    'use_spacy': True,
    'preserve_technical_terms': True
})

result = lemmatizer.lemmatize_text(text)
print(f"Technical terms preserved: {result.processing_stats['technical_terms_preserved']}")

# Add custom lemmatization rules
lemmatizer.add_custom_rule('developing', 'develop')
```

### Text Segmenter

Sentence and section segmentation with structural preservation:

```python
from src.preprocessing import TextSegmenter

segmenter = TextSegmenter()
result = segmenter.segment_text(text)

print(f"Sentences: {len(result.sentences)}")
print(f"Sections: {list(result.sections.keys())}")

# Extract bullet points
bullets = segmenter.extract_bullet_points(text)
print(f"Bullet points: {len(bullets)}")
```

### Text Normalizer

Numerical expression and abbreviation normalization:

```python
from src.preprocessing import TextNormalizer

normalizer = TextNormalizer({
    'normalize_experience': True,
    'expand_abbreviations': True
})

result = normalizer.normalize_text(text)
print(f"Numerical expressions: {len(result.numerical_expressions)}")
print(f"Abbreviations expanded: {len(result.abbreviations_expanded)}")
```

### PII Detector

Comprehensive PII detection with configurable masking:

```python
from src.preprocessing import PIIDetector

detector = PIIDetector({
    'masking_strategy': 'partial',
    'detect_emails': True,
    'detect_phones': True
})

result = detector.detect_and_clean_pii(text)
print(f"PII detected: {len(result.pii_detected)}")
print(f"Cleaned text: {result.cleaned_text}")
```

## ⚙️ Configuration

### Pipeline Configuration

```python
from src.preprocessing import PipelineConfig

config = PipelineConfig(
    # Enable/disable components
    enable_cleaning=True,
    enable_stopword_removal=True,
    enable_lemmatization=True,
    enable_segmentation=True,
    enable_normalization=True,
    enable_pii_detection=True,
    
    # Pipeline options
    preserve_intermediate_results=True,
    enable_traceability=True,
    batch_size=100
)
```

### Environment Variables

Override configuration with environment variables:

```bash
export PREPROCESSING_ENABLE_PII=true
export PREPROCESSING_BATCH_SIZE=200
export PREPROCESSING_LEMMATIZER_USE_SPACY=true
export PREPROCESSING_PII_MASKING_STRATEGY=partial
```

## 📊 Performance Optimization

### Batch Processing

```python
# Configure for high-performance batch processing
config = PipelineConfig(
    batch_size=1000,
    max_workers=8
)

pipeline = PreprocessingPipeline(config)
results = pipeline.process_batch(large_text_list)
```

### Memory Management

```python
# Monitor memory usage
config = PipelineConfig()
pipeline = PreprocessingPipeline(config)

# Get processing statistics
summary = pipeline.get_pipeline_summary(results)
print(f"Average processing time: {summary['average_processing_time']}")
```

### Caching

Enable caching for repeated operations:

```yaml
performance:
  enable_caching: true
  cache_ttl: 3600
```

## 🧪 Testing

### Unit Tests

```bash
# Run all tests
python -m pytest tests/unit/preprocessing/

# Run specific component tests
python -m pytest tests/unit/test_text_cleaner.py
python -m pytest tests/unit/test_lemmatizer.py
```

### Integration Tests

```bash
# Run integration tests
python -m pytest tests/integration/test_preprocessing_pipeline.py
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
   - Enable memory monitoring
   - Use streaming for large datasets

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

### Custom Processing Steps

```python
def custom_cleaning_step(text):
    # Custom processing logic
    return processed_text

# Add to pipeline
pipeline.add_processing_step('custom_clean', custom_cleaning_step)
```

### Custom PII Patterns

```python
detector = PIIDetector()
detector.add_custom_pattern('custom_id', [r'\bID-\d{6}\b'])
```

### Performance Monitoring

```python
# Get detailed step statistics
step_stats = pipeline.get_step_statistics(results, 'lemmatization')
print(f"Technical terms preserved: {step_stats['total_technical_terms_preserved']}")
```

## 🔧 Integration

### With Data Ingestion

```python
from src.data_ingestion import ResumeParser
from src.preprocessing import PreprocessingPipeline

# Parse resume
parser = ResumeParser()
parsed_resume = parser.parse_resume('resume.pdf')

# Preprocess text
pipeline = PreprocessingPipeline()
processed = pipeline.process_text(parsed_resume.raw_text, 'resume')
```

### With Skill Extraction

```python
# Preprocessing optimized for skill extraction
config = PipelineConfig(
    enable_segmentation=True,
    preserve_intermediate_results=True
)

pipeline = PreprocessingPipeline(config)
result = pipeline.process_text(text, 'resume')

# Use segmented text for skill extraction
sections = result.intermediate_results['segmentation']['sections']
```

### With Embedding Generation

```python
# Preprocessing optimized for embeddings
config = PipelineConfig(
    enable_cleaning=True,
    enable_lemmatization=True,
    max_sentence_length=512
)

pipeline = PreprocessingPipeline(config)
result = pipeline.process_text(text, 'resume')

# Use processed text for embeddings
sentences = result.intermediate_results['segmentation']['sentences']
```

## 📚 API Reference

### Main Classes

- **`PreprocessingPipeline`**: Complete preprocessing pipeline
- **`TextCleaner`**: Text cleaning and normalization
- **`StopwordHandler`**: Domain-aware stopword removal
- **`TextLemmatizer`**: Advanced lemmatization
- **`TextSegmenter`**: Sentence and section segmentation
- **`TextNormalizer`**: Numerical and abbreviation normalization
- **`PIIDetector`**: PII detection and masking
- **`PreprocessingConfigManager`**: Configuration management

### Data Classes

- **`PipelineResult`**: Complete pipeline processing results
- **`CleaningResult`**: Text cleaning results
- **`StopwordResult`**: Stopword removal results
- **`LemmatizationResult`**: Lemmatization results
- **`SegmentationResult`**: Segmentation results
- **`NormalizationResult`**: Normalization results
- **`PIIResult`**: PII detection results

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
