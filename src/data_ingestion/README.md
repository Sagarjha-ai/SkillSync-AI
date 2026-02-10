# Data Ingestion Module

A comprehensive data ingestion module for the Resume-Job Description Matching System that handles multi-format document parsing, validation, security scanning, and batch processing.

## 🚀 Features

### Core Functionality
- **Multi-format Support**: PDF, DOCX, TXT for resumes; Text, PDF, Database for job descriptions
- **Intelligent Validation**: File type, size, encoding validation with security scanning
- **Structure Preservation**: Maintains logical sections and document layout
- **Metadata Management**: Comprehensive metadata extraction and storage
- **Batch Processing**: Parallel processing with progress tracking
- **Security First**: Malicious content detection and sanitization

### Advanced Features
- **Duplicate Detection**: Checksum-based duplicate prevention
- **Error Recovery**: Robust error handling and retry mechanisms
- **Performance Optimization**: Configurable caching and memory management
- **Scalable Architecture**: Enterprise-ready for high-volume processing
- **Comprehensive Logging**: Detailed logging with rotation and monitoring

## 📁 Module Structure

```
src/data_ingestion/
├── __init__.py              # Module initialization and exports
├── validators.py            # File validation and security checks
├── resume_parser.py         # Resume parsing (PDF, DOCX, TXT)
├── jd_parser.py            # Job description parsing
├── metadata_extractor.py    # Metadata extraction and storage
├── batch_processor.py      # Batch processing with parallel execution
├── security.py             # Security scanning and sanitization
├── config.py              # Configuration management
└── README.md              # This file
```

## 🔧 Installation & Setup

### Dependencies

Install the required packages:

```bash
# Core dependencies
pip install PyPDF2 pdfplumber python-docx chardet python-magic

# Database support (optional)
pip install psycopg2-binary sqlite3

# Advanced text processing
pip install spacy

# Download spaCy model
python -m spacy download en_core_web_sm
```

### Configuration

The module uses `config/data_ingestion_config.yaml` for configuration. Key settings include:

- **File validation limits** (size, pages, formats)
- **Security scanning** (risk thresholds, threat patterns)
- **Performance settings** (workers, caching, memory limits)
- **Metadata storage** (file-based or database)
- **Logging configuration** (levels, rotation, outputs)

## 📖 Usage Examples

### Basic Resume Parsing

```python
from src.data_ingestion import ResumeParser

# Initialize parser
parser = ResumeParser()

# Parse a resume
result = parser.parse_resume('path/to/resume.pdf')

if result.parsing_info['success']:
    print(f"Extracted text length: {len(result.raw_text)}")
    print(f"Sections found: {list(result.sections.keys())}")
    print(f"Metadata: {result.metadata}")
else:
    print(f"Parsing failed: {result.parsing_info['errors']}")
```

### Job Description Parsing

```python
from src.data_ingestion import JobDescriptionParser, JDSource

# Initialize parser
parser = JobDescriptionParser()

# Parse from file
source = JDSource(
    source_type='file',
    source_path='path/to/job_description.pdf'
)

result = parser.parse_job_description(source)

# Parse from database
db_source = JDSource(
    source_type='database',
    source_id='jd_123',
    database_config={
        'db_type': 'postgresql',
        'host': 'localhost',
        'database': 'jobs_db',
        'user': 'user',
        'password': 'password',
        'table': 'job_descriptions'
    }
)

db_result = parser.parse_job_description(db_source)
```

### Batch Processing

```python
from src.data_ingestion import BatchProcessor

# Initialize batch processor
processor = BatchProcessor()

# Create batch job
files = ['resume1.pdf', 'resume2.docx', 'resume3.txt']
job_id = processor.create_batch_job(files, 'resume')

# Process with progress callback
def progress_callback(progress):
    print(f"Progress: {progress.progress_percentage:.1f}%")
    print(f"Files processed: {progress.processed_files}/{progress.total_files}")

# Process the batch
result = processor.process_batch_job(job_id, progress_callback)

print(f"Batch completed: {result.successful_files}/{result.total_files} successful")
```

### File Validation

```python
from src.data_ingestion import FileValidator

# Initialize validator
validator = FileValidator()

# Validate file
validation_result = validator.validate_file('resume.pdf', 'resume')

if validation_result.is_valid:
    print(f"File is valid: {validation_result.file_type}")
    print(f"Size: {validation_result.file_size} bytes")
    print(f"Checksum: {validation_result.checksum}")
else:
    print(f"Validation errors: {validation_result.errors}")
    print(f"Warnings: {validation_result.warnings}")
```

### Security Scanning

```python
from src.data_ingestion.security import SecuritySanitizer

# Initialize security scanner
scanner = SecuritySanitizer()

# Scan file
security_report = scanner.scan_file('resume.pdf')

if security_report.is_safe:
    print("File is safe to process")
else:
    print(f"Risk score: {security_report.risk_score}/10")
    print(f"Threats detected: {len(security_report.threats)}")
    
    for threat in security_report.threats:
        print(f"- {threat.threat_type}: {threat.description}")

# Sanitize content
sanitized_content, applied = scanner.sanitize_content(raw_text)
print(f"Applied sanitizations: {applied}")
```

### Metadata Management

```python
from src.data_ingestion import MetadataExtractor

# Initialize metadata extractor
extractor = MetadataExtractor()

# Extract file metadata
metadata = extractor.extract_file_metadata('resume.pdf', 'resume')

# Save metadata
extractor.save_metadata(metadata)

# Check for duplicates
duplicate = extractor.check_duplicate(metadata.checksum, 'resume')
if duplicate:
    print(f"Duplicate found: {duplicate.document_id}")

# Search metadata
results = extractor.search_metadata({
    'document_type': 'resume',
    'file_format': '.pdf'
})
```

## 🔒 Security Features

### Threat Detection

The security module detects various types of threats:

- **Script Injection**: `<script>`, `javascript:`, event handlers
- **SQL Injection**: SQL keywords, syntax patterns
- **Command Injection**: System commands, shell execution
- **Path Traversal**: Directory traversal attempts
- **Binary Threats**: Malicious binary content
- **Information Disclosure**: Passwords, API keys, sensitive data

### Risk Scoring

Each detected threat is assigned:
- **Severity Level**: Low, Medium, High, Critical
- **Confidence Score**: 0.0 to 1.0
- **Overall Risk Score**: 0.0 to 10.0

Files with risk scores above the threshold (default: 7.0) are blocked.

## ⚙️ Configuration

### Key Configuration Options

```yaml
# File validation limits
validation:
  max_file_sizes:
    resume: 10485760      # 10MB
    job_description: 5242880  # 5MB
  max_pages: 20
  enable_security_scan: true

# Performance settings
general:
  max_workers: 4
  enable_parallel: true
  chunk_size: 10

# Security settings
security:
  risk_threshold: 7.0
  enable_deep_scan: true
  enable_content_sanitization: true

# Metadata storage
metadata:
  storage_type: file  # or database
  metadata_dir: data/metadata
```

### Environment Variables

Override configuration with environment variables:

```bash
export DATA_INGESTION_MAX_WORKERS=8
export DATA_INGESTION_ENABLE_PARALLEL=true
export DATA_INGESTION_SECURITY_RISK_THRESHOLD=6.5
export DATA_INGESTION_LOG_LEVEL=DEBUG
```

## 📊 Performance Optimization

### Parallel Processing

- **Multi-threading**: Configurable worker threads
- **Batch Operations**: Process multiple files simultaneously
- **Memory Management**: Controlled memory usage with limits
- **Caching**: Intelligent caching for repeated operations

### Monitoring

- **Progress Tracking**: Real-time progress updates
- **Performance Metrics**: Processing time and rates
- **Error Tracking**: Comprehensive error logging
- **Resource Monitoring**: Memory and CPU usage

## 🧪 Testing

### Unit Tests

```bash
# Run all tests
python -m pytest tests/unit/

# Run specific module tests
python -m pytest tests/unit/test_validators.py
python -m pytest tests/unit/test_parsers.py
```

### Integration Tests

```bash
# Run integration tests
python -m pytest tests/integration/

# Test with sample files
python -m pytest tests/integration/test_batch_processing.py
```

## 🚨 Error Handling

### Common Issues

1. **PDF Parsing Errors**
   - Ensure PyPDF2 and pdfplumber are installed
   - Check if PDF is password-protected
   - Verify PDF is not corrupted

2. **Memory Issues**
   - Reduce `max_workers` in configuration
   - Lower `max_batch_size`
   - Enable memory monitoring

3. **Security Scanning Timeouts**
   - Increase `processing_timeout`
   - Disable deep scan for large files
   - Exclude large files from scanning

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

## 📈 Scalability

### Enterprise Features

- **Database Storage**: PostgreSQL/SQLite for metadata
- **Distributed Processing**: Support for multiple processing nodes
- **Load Balancing**: Intelligent workload distribution
- **Monitoring Integration**: Metrics and alerting

### Performance Tuning

1. **Adjust Worker Count**: Set to CPU core count
2. **Optimize Memory**: Configure appropriate limits
3. **Enable Caching**: Reduce repeated processing
4. **Batch Sizing**: Optimize chunk sizes for throughput

## 🔧 Advanced Usage

### Custom Parsers

```python
from src.data_ingestion.resume_parser import ResumeParser

class CustomResumeParser(ResumeParser):
    def _extract_sections(self, text):
        # Custom section extraction logic
        sections = super()._extract_sections(text)
        # Add custom processing
        return sections
```

### Custom Security Rules

```python
from src.data_ingestion.security import SecuritySanitizer

class CustomSecurityScanner(SecuritySanitizer):
    def __init__(self, config):
        super().__init__(config)
        # Add custom threat patterns
        self.MALICIOUS_PATTERNS['custom_threat'] = [
            (r'custom_pattern', 'high', 'Custom threat description')
        ]
```

## 📚 API Reference

### Main Classes

- **`FileValidator`**: File validation and security checks
- **`ResumeParser`**: Resume document parsing
- **`JobDescriptionParser`**: Job description parsing
- **`BatchProcessor`**: Batch processing operations
- **`MetadataExtractor`**: Metadata management
- **`SecuritySanitizer`**: Security scanning and sanitization
- **`ConfigManager`**: Configuration management

### Data Classes

- **`ValidationResult`**: File validation results
- **`ParsedResume`**: Parsed resume data
- **`ParsedJobDescription`**: Parsed job description data
- **`DocumentMetadata`**: Document metadata
- **`SecurityReport`**: Security scan results
- **`BatchJob`**: Batch processing job information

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
