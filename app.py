"""
PDF Chatbot - Streamlit Web Application
Main application for intelligent PDF document analysis
"""

import streamlit as st
import sys
from pathlib import Path
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.rag_pipeline import RAGPipeline
import config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_session_state():
    """Initialize Streamlit session state"""
    if "rag_pipeline" not in st.session_state:
        st.session_state.rag_pipeline = None

    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "pdf_loaded" not in st.session_state:
        st.session_state.pdf_loaded = False

    if "current_pdf" not in st.session_state:
        st.session_state.current_pdf = None

    if "stats" not in st.session_state:
        st.session_state.stats = {}


def initialize_rag_pipeline():
    """Initialize or get RAG pipeline"""
    if st.session_state.rag_pipeline is None:
        with st.spinner("Initializing RAG Pipeline..."):
            try:
                st.session_state.rag_pipeline = RAGPipeline(
                    vector_db_path=str(config.VECTOR_DB_DIR),
                    embedding_model=config.EMBEDDING_MODEL,
                    llm_model=st.session_state.get("selected_model", config.DEFAULT_MODEL),
                    chunk_size=config.CHUNK_SIZE,
                    chunk_overlap=config.CHUNK_OVERLAP,
                    top_k=config.TOP_K_RESULTS
                )
                logger.info("RAG Pipeline initialized")
            except Exception as e:
                st.error(f"Error initializing RAG Pipeline: {str(e)}")
                logger.error(f"Pipeline initialization error: {e}")
                return None

    return st.session_state.rag_pipeline


def sidebar():
    """Render sidebar with controls"""
    with st.sidebar:
        st.title(f"{config.APP_ICON} PDF Chatbot")
        st.markdown("---")

        # Model selection
        st.subheader("⚙️ Settings")

        model_options = ["llama3", "mistral", "phi", "gemma", "llama2"]
        selected_model = st.selectbox(
            "LLM Model",
            model_options,
            index=0,
            help="Select the Ollama model to use"
        )

        if "selected_model" not in st.session_state or st.session_state.selected_model != selected_model:
            st.session_state.selected_model = selected_model
            st.session_state.rag_pipeline = None

        # Retrieval settings
        top_k = st.slider(
            "Chunks to Retrieve",
            min_value=1,
            max_value=10,
            value=config.TOP_K_RESULTS,
            help="Number of relevant chunks to retrieve"
        )
        st.session_state.top_k = top_k

        st.markdown("---")

        # PDF Upload
        st.subheader("📄 Upload PDF")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload a PDF document to analyze"
        )

        if uploaded_file is not None:
            # Save uploaded file
            upload_path = config.UPLOADS_DIR / uploaded_file.name

            if st.session_state.current_pdf != uploaded_file.name:
                with open(upload_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())

                # Process PDF
                if st.button("📥 Process PDF", type="primary"):
                    process_pdf(str(upload_path), uploaded_file.name)

        st.markdown("---")

        # Document info
        if st.session_state.pdf_loaded:
            st.subheader("📊 Document Info")
            stats = st.session_state.stats

            st.metric("Total Pages", stats.get("total_pages", 0))
            st.metric("Text Chunks", stats.get("total_chunks", 0))
            st.metric("Words", f"{stats.get('total_words', 0):,}")

            st.markdown("---")

            # Clear conversation
            if st.button("🗑️ Clear Conversation"):
                st.session_state.messages = []
                if st.session_state.rag_pipeline:
                    st.session_state.rag_pipeline.clear_history()
                st.success("Conversation cleared!")
                st.rerun()

            # Reset system
            if st.button("🔄 Reset System"):
                if st.session_state.rag_pipeline:
                    st.session_state.rag_pipeline.reset()
                st.session_state.messages = []
                st.session_state.pdf_loaded = False
                st.session_state.current_pdf = None
                st.session_state.stats = {}
                st.success("System reset!")
                st.rerun()

        st.markdown("---")

        # Help section
        with st.expander("ℹ️ Help"):
            st.markdown("""
            **How to use:**
            1. Select an LLM model
            2. Upload a PDF document
            3. Click "Process PDF"
            4. Ask questions about the document

            **Example queries:**
            - Summarize chapter 3
            - What are the main findings?
            - Compare sections 2 and 4
            - List all definitions
            - What does page 5 discuss?

            **Requirements:**
            - Ollama must be running
            - Selected model must be installed
            """)

        st.markdown("---")
        st.caption(f"Version 1.0.0 | Powered by Ollama")


def process_pdf(pdf_path: str, filename: str):
    """Process uploaded PDF"""
    rag = initialize_rag_pipeline()

    if rag is None:
        st.error("Failed to initialize RAG pipeline")
        return

    with st.spinner(f"Processing {filename}..."):
        try:
            stats = rag.ingest_pdf(pdf_path, reset_store=True)

            st.session_state.pdf_loaded = True
            st.session_state.current_pdf = filename
            st.session_state.stats = stats
            st.session_state.messages = []

            st.success(f"✅ Successfully processed {filename}!")
            st.balloons()
            st.rerun()

        except Exception as e:
            st.error(f"Error processing PDF: {str(e)}")
            logger.error(f"PDF processing error: {e}")


def display_chat_history():
    """Display chat messages"""
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Display sources if available
            if message["role"] == "assistant" and "sources" in message:
                with st.expander("📚 Sources"):
                    for idx, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {idx} (Page {source['page']})**")
                        st.text(source["preview"])
                        st.markdown("---")


def handle_user_input():
    """Handle user chat input"""
    if prompt := st.chat_input("Ask a question about the PDF..."):
        if not st.session_state.pdf_loaded:
            st.warning("Please upload and process a PDF first!")
            return

        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    rag = st.session_state.rag_pipeline
                    response = rag.query(
                        prompt,
                        top_k=st.session_state.get("top_k", config.TOP_K_RESULTS)
                    )

                    answer = response["answer"]
                    sources = response["sources"]

                    # Display answer
                    st.markdown(answer)

                    # Display sources
                    with st.expander("📚 Sources"):
                        for idx, source in enumerate(sources, 1):
                            st.markdown(f"**Source {idx} (Page {source['page']})**")
                            st.text(source["preview"])
                            st.markdown("---")

                    # Add to messages
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:
                    error_msg = f"Error generating response: {str(e)}"
                    st.error(error_msg)
                    logger.error(error_msg)


def main():
    """Main application"""
    initialize_session_state()

    # Render sidebar
    sidebar()

    # Main content
    st.title(f"{config.APP_ICON} PDF Chatbot - Intelligent Document Analysis")

    if not st.session_state.pdf_loaded:
        # Welcome screen
        st.markdown("""
        ## Welcome! 👋

        This is an intelligent PDF chatbot that can:
        - 📖 Read and analyze PDF documents
        - 💬 Answer questions about the content
        - 🔍 Provide specific citations and page references
        - 🧠 Maintain conversation context
        - 📊 Compare and analyze different sections

        ### Getting Started:
        1. **Upload a PDF** using the sidebar
        2. **Process the document** (this may take a moment)
        3. **Start asking questions!**

        ### Example Queries:
        - "Summarize the main findings"
        - "What does chapter 3 discuss?"
        - "Compare the arguments in sections 2 and 5"
        - "List all key definitions"
        - "What are the conclusions on page 15?"

        ---

        ### ⚠️ Prerequisites:
        Before using this application, ensure:
        - **Ollama is installed and running** (`ollama serve`)
        - **Your chosen model is downloaded** (e.g., `ollama pull llama3`)

        To check available models: `ollama list`
        """)

        # System check
        with st.expander("🔧 System Status"):
            try:
                rag = initialize_rag_pipeline()
                if rag:
                    models = rag.llm.list_available_models()
                    if models:
                        st.success(f"✅ Ollama connected ({len(models)} models available)")
                        st.write("Available models:", ", ".join(models))
                    else:
                        st.warning("⚠️ Ollama connected but no models found")
                else:
                    st.error("❌ Could not connect to Ollama")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    else:
        # Chat interface
        st.markdown(f"**Current Document:** {st.session_state.current_pdf}")

        # Display chat history
        display_chat_history()

        # Handle user input
        handle_user_input()


if __name__ == "__main__":
    main()
