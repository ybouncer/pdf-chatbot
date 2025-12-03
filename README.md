# 📚 PDF Chatbot - Intelligent Document Analysis

A production-ready chatbot application that reads, analyzes, and converses intelligently about PDF documents using Retrieval-Augmented Generation (RAG) and open-source LLMs.

## ✨ Features

### Core Capabilities
- 📄 **PDF Text Extraction** - Preserves document structure including headings, paragraphs, and tables
- 🧠 **Semantic Search** - Finds relevant content using vector embeddings
- 💬 **Context-Aware Conversations** - Maintains conversation history and resolves references
- 📍 **Citation Tracking** - Provides page references for all answers
- 🔍 **Deep Analysis** - Summarizes, compares, and extracts insights from documents

### Advanced Features
- Multi-section reasoning and comparison
- Table extraction and understanding
- Follow-up question handling with context
- Streaming responses for better UX
- Multiple LLM model support (Llama 3, Mistral, Phi, etc.)
- Configurable retrieval parameters

## 🏗️ Architecture

```
┌─────────────┐
│   PDF File  │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│ Text Extraction │ (pdfplumber)
│  & Chunking     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Embedding     │ (sentence-transformers)
│   Generation    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Vector Store   │ (ChromaDB)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  User Query     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Semantic Search │ (Top-K Retrieval)
│  & Retrieval    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LLM Response   │ (Ollama - Local Models)
│  Generation     │
└─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

1. **Python 3.8+**
2. **Ollama** - Install from [ollama.ai](https://ollama.ai)
   ```bash
   # Install Ollama (macOS/Linux)
   curl -fsSL https://ollama.ai/install.sh | sh

   # Start Ollama
   ollama serve
   ```

3. **Download an LLM model**
   ```bash
   # Recommended: Llama 3 (4.7GB)
   ollama pull llama3

   # Or other models
   ollama pull mistral
   ollama pull phi
   ```

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd pdf-chatbot
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

**Web Interface (Recommended)**
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

**Programmatic Usage**
```python
from src.rag_pipeline import RAGPipeline

# Initialize pipeline
rag = RAGPipeline(
    vector_db_path="./data/vector_db",
    llm_model="llama3"
)

# Ingest PDF
stats = rag.ingest_pdf("document.pdf", reset_store=True)

# Query
response = rag.query("What are the main findings?")
print(response['answer'])
```

## 📖 Usage Guide

### Web Interface

1. **Upload PDF**
   - Click "Browse files" in the sidebar
   - Select your PDF document
   - Click "Process PDF"

2. **Configure Settings**
   - Select LLM model
   - Adjust number of chunks to retrieve (1-10)

3. **Ask Questions**
   - Type your question in the chat input
   - View answers with page citations
   - Expand "Sources" to see retrieved passages

### Example Queries

**Summarization**
```
- "Summarize chapter 3 in bullet points"
- "What are the key takeaways from this document?"
- "Provide an executive summary"
```

**Specific Questions**
```
- "What methodology was used in the study?"
- "What are the main findings on page 15?"
- "List all definitions of technical terms"
```

**Comparison**
```
- "Compare the arguments in sections 2 and 5"
- "How do chapters 3 and 4 differ in approach?"
- "What's the difference between methods A and B?"
```

**Follow-up Questions**
```
User: "What does chapter 2 discuss?"
Bot: [Answer about chapter 2]

User: "Can you elaborate on the first point?"
Bot: [Elaborates on first point from chapter 2]

User: "How does this relate to chapter 5?"
Bot: [Compares chapter 2 content with chapter 5]
```

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Embedding Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800  # tokens
CHUNK_OVERLAP = 200  # tokens

# Retrieval Configuration
TOP_K_RESULTS = 5  # chunks to retrieve

# LLM Configuration
DEFAULT_MODEL = "llama3"
LLM_TEMPERATURE = 0.1  # Lower = more factual
LLM_MAX_TOKENS = 2000

# Context Configuration
MAX_CONVERSATION_HISTORY = 10  # messages
```

## 📁 Project Structure

```
pdf-chatbot/
├── app.py                  # Streamlit web application
├── config.py               # Configuration settings
├── requirements.txt        # Python dependencies
├── README.md              # Documentation
├── .gitignore             # Git ignore rules
│
├── src/                   # Core modules
│   ├── __init__.py
│   ├── pdf_extractor.py   # PDF text extraction
│   ├── text_chunker.py    # Text chunking logic
│   ├── embeddings.py      # Embedding generation
│   ├── vector_store.py    # ChromaDB interface
│   ├── llm_handler.py     # Ollama LLM interface
│   └── rag_pipeline.py    # Main RAG orchestration
│
├── examples/              # Usage examples
│   └── sample_usage.py    # Programmatic examples
│
├── data/                  # Data directory (auto-created)
│   └── vector_db/         # Vector database storage
│
└── uploads/               # Uploaded PDFs (auto-created)
```

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| PDF Extraction | pdfplumber | Extract text with structure preservation |
| Embeddings | sentence-transformers | Generate semantic embeddings (all-MiniLM-L6-v2) |
| Vector DB | ChromaDB | Store and retrieve document chunks |
| LLM | Ollama | Local LLM inference (Llama 3, Mistral, etc.) |
| Web UI | Streamlit | Interactive web interface |
| Text Processing | LangChain + tiktoken | Smart chunking and tokenization |

## 🎯 Key Components

### PDF Extractor (`src/pdf_extractor.py`)
- Extracts text from PDFs page by page
- Preserves tables and structure
- Provides search functionality
- Tracks page numbers for citations

### Text Chunker (`src/text_chunker.py`)
- Intelligently splits text into chunks
- Maintains context with overlapping chunks
- Preserves paragraph and sentence boundaries
- Optimizes chunk size for embeddings

### Embeddings (`src/embeddings.py`)
- Generates vector embeddings for text
- Uses sentence-transformers (384 dimensions)
- Batch processing for efficiency
- Similarity computation

### Vector Store (`src/vector_store.py`)
- Persistent vector database using ChromaDB
- Semantic search with metadata filtering
- Efficient retrieval of top-K similar chunks
- Document management

### LLM Handler (`src/llm_handler.py`)
- Interfaces with Ollama API
- Manages conversation history
- Streaming and non-streaming responses
- Configurable temperature and tokens

### RAG Pipeline (`src/rag_pipeline.py`)
- Orchestrates the entire RAG workflow
- Manages conversation state
- Combines retrieval and generation
- Provides citation tracking

## 🔒 Privacy & Security

- **100% Local** - All processing happens on your machine
- **No API Keys** - No external API calls or cloud services
- **Data Privacy** - Your PDFs never leave your computer
- **Open Source** - Full transparency and control

## 🐛 Troubleshooting

### Ollama Connection Error
```
Error: Could not connect to Ollama
```
**Solution:**
1. Make sure Ollama is running: `ollama serve`
2. Check if model is installed: `ollama list`
3. Pull model if needed: `ollama pull llama3`

### Model Not Found
```
Error: model 'llama3' not found
```
**Solution:**
```bash
ollama pull llama3
```

### Out of Memory
**Solution:**
- Use a smaller model (phi, gemma)
- Reduce `CHUNK_SIZE` in config.py
- Reduce `TOP_K_RESULTS`

### Slow Performance
**Solution:**
- Use a faster model (phi is lightweight)
- Reduce number of retrieved chunks
- Use GPU acceleration if available

## 📊 Performance

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| Llama 3 | 4.7GB | Medium | Excellent |
| Mistral | 4.1GB | Fast | Excellent |
| Phi | 2.7GB | Very Fast | Good |
| Gemma | 5.2GB | Medium | Excellent |

**Benchmarks** (Approximate, on M1 Mac):
- PDF Ingestion: ~10 pages/second
- Embedding Generation: ~50 chunks/second
- Query Response: 2-5 seconds (depends on model)

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Support for more document types (DOCX, HTML, etc.)
- Multi-document querying
- Advanced citation formats
- Image/diagram understanding
- Export conversation history

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- **Ollama** - Local LLM inference
- **ChromaDB** - Vector database
- **Sentence Transformers** - Embeddings
- **Streamlit** - Web interface
- **pdfplumber** - PDF extraction

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review example usage in `examples/sample_usage.py`
3. Check Ollama documentation: https://ollama.ai
4. Open an issue on GitHub

---

**Made with ❤️ for intelligent document analysis**

*Version 1.0.0*
