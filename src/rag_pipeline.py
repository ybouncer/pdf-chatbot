"""
RAG Pipeline Module
Orchestrates the complete Retrieval-Augmented Generation pipeline
"""

from typing import List, Dict, Any, Optional
import logging
from pathlib import Path

from src.pdf_extractor import PDFExtractor
from src.text_chunker import TextChunker
from src.embeddings import EmbeddingModel
from src.vector_store import VectorStore
from src.llm_handler import LLMHandler

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Complete RAG pipeline for PDF chatbot"""

    def __init__(
        self,
        vector_db_path: str,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "llama3",
        chunk_size: int = 800,
        chunk_overlap: int = 200,
        top_k: int = 5
    ):
        """
        Initialize RAG pipeline

        Args:
            vector_db_path: Path to vector database
            embedding_model: Sentence transformer model name
            llm_model: Ollama model name
            chunk_size: Chunk size in tokens
            chunk_overlap: Overlap between chunks
            top_k: Number of chunks to retrieve
        """
        logger.info("Initializing RAG Pipeline")

        self.vector_db_path = vector_db_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

        # Initialize components
        self.embedding_model = EmbeddingModel(embedding_model)
        self.text_chunker = TextChunker(chunk_size, chunk_overlap)
        self.vector_store = VectorStore(vector_db_path)
        self.llm = LLMHandler(model=llm_model)

        # Conversation state
        self.conversation_history: List[Dict[str, str]] = []
        self.current_document: Optional[str] = None

        logger.info("RAG Pipeline initialized successfully")

    def ingest_pdf(self, pdf_path: str, reset_store: bool = False) -> Dict[str, Any]:
        """
        Ingest a PDF document into the system

        Args:
            pdf_path: Path to PDF file
            reset_store: Whether to reset the vector store first

        Returns:
            Ingestion statistics
        """
        logger.info(f"Starting PDF ingestion: {pdf_path}")

        if reset_store:
            logger.info("Resetting vector store")
            self.vector_store.reset()

        # Extract text from PDF
        extractor = PDFExtractor(pdf_path)
        pdf_data = extractor.extract()

        # Chunk the text
        chunks = self.text_chunker.chunk_pages(pdf_data["pages"])

        # Generate embeddings
        chunk_texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_model.embed_texts(chunk_texts)

        # Store in vector database
        self.vector_store.add_documents(chunks, embeddings.tolist())

        # Update state
        self.current_document = pdf_path
        self.conversation_history = []

        stats = {
            "pdf_path": pdf_path,
            "total_pages": pdf_data["total_pages"],
            "total_chunks": len(chunks),
            "total_words": pdf_data["total_words"],
            "vector_store_size": self.vector_store.get_collection_size()
        }

        logger.info(f"PDF ingestion complete: {stats}")
        return stats

    def query(
        self,
        question: str,
        include_history: bool = True,
        top_k: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Query the PDF document

        Args:
            question: User question
            include_history: Include conversation history
            top_k: Number of chunks to retrieve (overrides default)

        Returns:
            Response with answer and metadata
        """
        logger.info(f"Processing query: {question[:100]}...")

        if top_k is None:
            top_k = self.top_k

        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(question)

        # Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(
            query_embedding.tolist(),
            top_k=top_k
        )

        # Build context from retrieved chunks
        context = self._build_context(retrieved_chunks)

        # Generate response
        conversation_history = self.conversation_history if include_history else None

        answer = self.llm.generate_response(
            query=question,
            context=context,
            conversation_history=conversation_history
        )

        # Update conversation history
        self.conversation_history.append({"role": "user", "content": question})
        self.conversation_history.append({"role": "assistant", "content": answer})

        # Build response
        response = {
            "question": question,
            "answer": answer,
            "sources": self._extract_sources(retrieved_chunks),
            "retrieved_chunks": len(retrieved_chunks),
            "context_length": len(context)
        }

        logger.info(f"Query processed. Answer length: {len(answer)} chars")
        return response

    def stream_query(
        self,
        question: str,
        include_history: bool = True,
        top_k: Optional[int] = None
    ):
        """
        Stream query response (for better UX)

        Args:
            question: User question
            include_history: Include conversation history
            top_k: Number of chunks to retrieve

        Yields:
            Response chunks and metadata
        """
        if top_k is None:
            top_k = self.top_k

        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(question)

        # Retrieve relevant chunks
        retrieved_chunks = self.vector_store.search(
            query_embedding.tolist(),
            top_k=top_k
        )

        # Build context
        context = self._build_context(retrieved_chunks)

        # Get conversation history
        conversation_history = self.conversation_history if include_history else None

        # Yield sources first
        yield {
            "type": "sources",
            "data": self._extract_sources(retrieved_chunks)
        }

        # Stream response
        full_answer = ""
        for chunk in self.llm.stream_response(question, context, conversation_history):
            full_answer += chunk
            yield {
                "type": "answer_chunk",
                "data": chunk
            }

        # Update conversation history
        self.conversation_history.append({"role": "user", "content": question})
        self.conversation_history.append({"role": "assistant", "content": full_answer})

        # Yield completion
        yield {
            "type": "complete",
            "data": {
                "question": question,
                "answer": full_answer,
                "chunks_retrieved": len(retrieved_chunks)
            }
        }

    def _build_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Build context string from retrieved chunks"""
        context_parts = []

        for idx, chunk in enumerate(chunks, 1):
            page_num = chunk["metadata"].get("page_number", "Unknown")
            text = chunk["text"]

            context_parts.append(
                f"[Source {idx} - Page {page_num}]\n{text}"
            )

        context = "\n\n---\n\n".join(context_parts)
        return context

    def _extract_sources(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract source information from chunks"""
        sources = []

        for chunk in chunks:
            source = {
                "page": chunk["metadata"].get("page_number", "Unknown"),
                "chunk_id": chunk["metadata"].get("chunk_id", "Unknown"),
                "preview": chunk["text"][:200] + "..." if len(chunk["text"]) > 200 else chunk["text"]
            }
            sources.append(source)

        return sources

    def clear_history(self) -> None:
        """Clear conversation history"""
        logger.info("Clearing conversation history")
        self.conversation_history = []

    def get_history(self) -> List[Dict[str, str]]:
        """Get conversation history"""
        return self.conversation_history

    def get_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        return {
            "current_document": self.current_document,
            "vector_store_size": self.vector_store.get_collection_size(),
            "conversation_length": len(self.conversation_history),
            "embedding_dimension": self.embedding_model.get_dimension()
        }

    def reset(self) -> None:
        """Reset the entire pipeline"""
        logger.info("Resetting RAG pipeline")
        self.vector_store.reset()
        self.conversation_history = []
        self.current_document = None
        logger.info("Pipeline reset complete")
