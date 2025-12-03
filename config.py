"""
Configuration file for PDF Chatbot
"""

import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = BASE_DIR / "uploads"
VECTOR_DB_DIR = DATA_DIR / "vector_db"

# Create directories if they don't exist
DATA_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)
VECTOR_DB_DIR.mkdir(exist_ok=True)

# Embedding Model Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384

# Text Chunking Configuration
CHUNK_SIZE = 800  # tokens
CHUNK_OVERLAP = 200  # tokens
MAX_CHUNK_SIZE = 1000

# Vector Store Configuration
COLLECTION_NAME = "pdf_documents"
TOP_K_RESULTS = 5  # Number of chunks to retrieve

# LLM Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3"  # Users can change this to mistral, phi, etc.
LLM_TEMPERATURE = 0.1  # Low temperature for factual responses
LLM_MAX_TOKENS = 2000

# Context Configuration
MAX_CONVERSATION_HISTORY = 10  # Number of previous messages to keep
CONTEXT_WINDOW = 4000  # tokens

# Citation Configuration
ENABLE_CITATIONS = True
CITATION_FORMAT = "page"  # "page" or "paragraph"

# Application Settings
APP_TITLE = "PDF Chatbot - Intelligent Document Analysis"
APP_ICON = "📚"
PAGE_TITLE = "PDF Chatbot"
