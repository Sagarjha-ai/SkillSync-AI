# Resume-Job Description Matching System - Project Structure

## 📁 Directory Structure

```
Resume/
├── 📂 src/                          # Core application source code
│   ├── 📂 data_ingestion/           # Resume & JD data processing
│   │   ├── __init__.py
│   │   ├── resume_parser.py         # PDF, DOCX, TXT parsers
│   │   ├── jd_parser.py             # Job description parsers
│   │   └── validators.py            # File validation logic
│   │
│   ├── 📂 preprocessing/            # Text cleaning & normalization
│   │   ├── __init__.py
│   │   ├── text_cleaner.py          # Lowercasing, whitespace, noise removal
│   │   ├── stopwords.py             # Domain-aware stopword handling
│   │   ├── lemmatizer.py            # spaCy lemmatization
│   │   └── regex_utils.py           # Email, phone, pattern cleaning
│   │
│   ├── 📂 skill_extraction/          # Skill identification & extraction
│   │   ├── __init__.py
│   │   ├── taxonomy_loader.py       # Load skill taxonomies (JSON/CSV)
│   │   ├── keyword_extractor.py     # Keyword-based extraction
│   │   ├── ner_extractor.py         # spaCy NER-based extraction
│   │   ├── synonym_handler.py       # Handle skill synonyms
│   │   └── section_parser.py        # Section-wise skill extraction
│   │
│   ├── 📂 embedding/                 # Text embedding generation
│   │   ├── __init__.py
│   │   ├── sentence_bert.py         # Sentence-BERT embeddings
│   │   ├── huggingface_models.py    # HF transformer models
│   │   ├── pooling_utils.py         # Mean pooling operations
│   │   └── batch_processor.py       # Batch inference for scalability
│   │
│   ├── 📂 similarity/                # Similarity computation
│   │   ├── __init__.py
│   │   ├── cosine_similarity.py     # Cosine similarity calculations
│   │   ├── vector_matcher.py        # Resume-JD vector matching
│   │   ├── skill_weighted.py        # Skill-weighted similarity
│   │   └── threshold_filter.py      # Relevance filtering
│   │
│   ├── 📂 ranking/                   # Candidate ranking & scoring
│   │   ├── __init__.py
│   │   ├── score_calculator.py      # Weighted scoring logic
│   │   ├── normalizer.py            # Score normalization (0-100)
│   │   ├── ranker.py               # Candidate ranking per JD
│   │   └── top_k_selector.py       # Top-K resume selection
│   │
│   ├── 📂 api/                       # REST API layer
│   │   ├── __init__.py
│   │   ├── main.py                  # FastAPI/Flask app entry point
│   │   ├── 📂 routes/               # API endpoints
│   │   │   ├── __init__.py
│   │   │   ├── upload.py            # File upload endpoints
│   │   │   ├── matching.py          # Resume-JD matching endpoints
│   │   │   └── ranking.py           # Ranking endpoints
│   │   ├── 📂 models/               # Pydantic data models
│   │   │   ├── __init__.py
│   │   │   ├── request_models.py    # API request schemas
│   │   │   └── response_models.py   # API response schemas
│   │   └── 📂 middleware/           # API middleware
│   │       ├── __init__.py
│   │       ├── auth.py              # Authentication middleware
│   │       ├── validation.py        # Request validation
│   │       └── error_handlers.py    # Error handling
│   │
│   ├── 📂 storage/                   # Database & storage layer
│   │   ├── __init__.py
│   │   ├── database.py              # PostgreSQL/SQLite connections
│   │   ├── resume_metadata.py       # Resume metadata operations
│   │   ├── embedding_cache.py       # Embedding caching (NumPy/FAISS)
│   │   └── migrations/              # Database migrations
│   │
│   ├── 📂 evaluation/                # Model evaluation & metrics
│   │   ├── __init__.py
│   │   ├── precision_recall.py      # Precision@K, Recall@K
│   │   ├── relevance_labeler.py     # Manual relevance labeling
│   │   └── error_analysis.py        # Error analysis reports
│   │
│   └── 📂 utils/                     # Utility functions
│       ├── __init__.py
│       ├── logger.py                # Loguru logging setup
│       ├── config_loader.py         # Configuration management
│       ├── file_utils.py            # File operations
│       └── security.py              # Security utilities
│
├── 📂 tests/                         # Test suite
│   ├── 📂 unit/                     # Unit tests
│   │   ├── test_data_ingestion.py
│   │   ├── test_preprocessing.py
│   │   ├── test_skill_extraction.py
│   │   ├── test_embedding.py
│   │   ├── test_similarity.py
│   │   └── test_ranking.py
│   ├── 📂 integration/              # Integration tests
│   │   ├── test_api_endpoints.py
│   │   ├── test_database.py
│   │   └── test_pipeline.py
│   └── 📂 fixtures/                 # Test data & fixtures
│       ├── sample_resumes/
│       ├── sample_jds/
│       └── mock_data.json
│
├── 📂 data/                          # Data storage
│   ├── 📂 raw/                      # Raw input data
│   │   ├── resumes/                # Uploaded resumes
│   │   └── job_descriptions/       # Job descriptions
│   ├── 📂 processed/               # Processed data
│   │   ├── cleaned_resumes/
│   │   ├── cleaned_jds/
│   │   └── extracted_skills/
│   ├── 📂 models/                  # Trained models
│   │   ├── skill_classifier/
│   │   └── similarity_models/
│   ├── 📂 embeddings/              # Pre-computed embeddings
│   │   ├── resume_embeddings/
│   │   └── jd_embeddings/
│   └── 📂 cache/                   # Temporary cache
│       ├── embeddings_cache/
│       └── similarity_cache/
│
├── 📂 config/                        # Configuration files
│   ├── 📂 models/                  # Model configurations
│   │   ├── sentence_bert_config.json
│   │   ├── spacy_config.json
│   │   └── skill_taxonomy.json
│   ├── 📂 datasets/                # Dataset configurations
│   │   └── data_config.yaml
│   └── 📂 api/                     # API configurations
│       ├── api_config.yaml
│       └── security_config.yaml
│
├── 📂 web/                           # Web interface
│   ├── 📂 frontend/                # Frontend application
│   │   ├── streamlit_app.py        # Streamlit app
│   │   └── 📂 react/               # React app (optional)
│   │       ├── src/
│   │       ├── public/
│   │       └── package.json
│   └── 📂 static/                  # Static assets
│       ├── css/
│       ├── js/
│       └── images/
│
├── 📂 deployment/                    # Deployment configurations
│   ├── 📂 docker/                  # Docker configurations
│   │   ├── Dockerfile
│   │   ├── docker-compose.yml
│   │   └── .dockerignore
│   ├── 📂 k8s/                     # Kubernetes manifests
│   │   ├── deployment.yaml
│   │   ├── service.yaml
│   │   └── ingress.yaml
│   └── 📂 scripts/                 # Deployment scripts
│       ├── deploy.sh
│       └── setup.sh
│
├── 📂 docs/                          # Documentation
│   ├── 📂 api/                     # API documentation
│   │   ├── openapi.json
│   │   └── endpoints.md
│   ├── 📂 architecture/             # Architecture docs
│   │   ├── system_design.md
│   │   └── data_flow.md
│   └── 📂 user_guide/              # User guides
│       ├── installation.md
│       ├── usage.md
│       └── troubleshooting.md
│
├── 📂 scripts/                       # Utility scripts
│   ├── setup_environment.py        # Environment setup
│   ├── download_models.py          # Model downloads
│   ├── data_preparation.py         # Data preparation
│   └── batch_processing.py         # Batch processing
│
├── 📄 requirements.txt               # Python dependencies
├── 📄 setup.py                      # Package setup
├── 📄 pyproject.toml                # Modern Python packaging
├── 📄 .env.example                  # Environment variables template
├── 📄 .gitignore                    # Git ignore rules
├── 📄 README.md                     # Project documentation
└── 📄 LICENSE                       # License file
```

## 🏗️ Architecture Overview

### Core Modules
1. **Data Ingestion**: Multi-format resume and JD parsing
2. **Preprocessing**: Text cleaning and normalization pipeline
3. **Skill Extraction**: Hybrid keyword + NER skill identification
4. **Embedding**: Sentence-BERT based text embeddings
5. **Similarity**: Multi-dimensional similarity computation
6. **Ranking**: Weighted scoring and candidate ranking
7. **API**: RESTful interface for all operations
8. **Storage**: Metadata and embedding persistence

### Key Features
- **Modular Design**: Each component is independent and testable
- **Scalable Architecture**: Batch processing and caching support
- **Multiple Input Formats**: PDF, DOCX, TXT support
- **Industry-Grade**: Comprehensive error handling, logging, and security
- **Deployment Ready**: Docker, Kubernetes, and cloud deployment support
- **Extensive Testing**: Unit and integration test coverage

## 🚀 Quick Start

1. **Setup Environment**: `python scripts/setup_environment.py`
2. **Install Dependencies**: `pip install -r requirements.txt`
3. **Download Models**: `python scripts/download_models.py`
4. **Start API**: `uvicorn src.api.main:app --reload`
5. **Launch Web UI**: `streamlit run web/frontend/streamlit_app.py`

## 📊 Technology Stack

- **Backend**: FastAPI/Flask
- **NLP**: spaCy, Sentence-BERT, Hugging Face
- **Database**: PostgreSQL/SQLite
- **Frontend**: Streamlit/React
- **Deployment**: Docker, Kubernetes
- **Testing**: pytest, unittest
- **Documentation**: OpenAPI/Swagger
