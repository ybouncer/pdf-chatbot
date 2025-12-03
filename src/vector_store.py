"""
Vector Store Module
Manages document storage and retrieval using ChromaDB
"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class VectorStore:
    """Vector database for storing and retrieving document chunks"""

    def __init__(self, persist_directory: str, collection_name: str = "pdf_documents"):
        """
        Initialize vector store

        Args:
            persist_directory: Directory to persist the database
            collection_name: Name of the collection
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        logger.info(f"Initializing ChromaDB at {persist_directory}")

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "PDF document chunks with embeddings"}
        )

        logger.info(f"Collection '{collection_name}' ready. Current size: {self.collection.count()}")

    def add_documents(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]]
    ) -> None:
        """
        Add document chunks to the vector store

        Args:
            chunks: List of chunk dictionaries
            embeddings: List of embedding vectors
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks and embeddings must match")

        if not chunks:
            logger.warning("No chunks to add")
            return

        # Prepare data for ChromaDB
        ids = [f"chunk_{chunk['chunk_id']}" for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = []

        for chunk in chunks:
            metadata = {
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk.get("page_number", 0),
                "chunk_index": chunk.get("chunk_index", 0),
                "token_count": chunk.get("token_count", 0)
            }
            # Add additional metadata if present
            if "metadata" in chunk:
                for key, value in chunk["metadata"].items():
                    # ChromaDB only supports string, int, float, bool
                    if isinstance(value, (str, int, float, bool)):
                        metadata[key] = value

            metadatas.append(metadata)

        # Add to collection
        logger.info(f"Adding {len(chunks)} chunks to vector store")
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        logger.info(f"Successfully added {len(chunks)} chunks. Total: {self.collection.count()}")

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            filter_metadata: Optional metadata filter

        Returns:
            List of matching documents with metadata
        """
        logger.info(f"Searching for top {top_k} results")

        # Query the collection
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata
        )

        # Format results
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for idx in range(len(results["documents"][0])):
                result = {
                    "text": results["documents"][0][idx],
                    "metadata": results["metadatas"][0][idx],
                    "distance": results["distances"][0][idx] if "distances" in results else None,
                    "id": results["ids"][0][idx]
                }
                formatted_results.append(result)

        logger.info(f"Found {len(formatted_results)} results")
        return formatted_results

    def delete_collection(self) -> None:
        """Delete the collection"""
        logger.info(f"Deleting collection: {self.collection_name}")
        self.client.delete_collection(self.collection_name)
        logger.info("Collection deleted")

    def reset(self) -> None:
        """Reset the vector store (delete and recreate collection)"""
        logger.info("Resetting vector store")
        try:
            self.delete_collection()
        except Exception as e:
            logger.warning(f"Could not delete collection: {e}")

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "PDF document chunks with embeddings"}
        )
        logger.info("Vector store reset complete")

    def get_collection_size(self) -> int:
        """Get number of documents in collection"""
        return self.collection.count()

    def get_document_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieve a specific document by ID

        Args:
            doc_id: Document ID

        Returns:
            Document data or None if not found
        """
        try:
            result = self.collection.get(ids=[doc_id])
            if result["documents"]:
                return {
                    "text": result["documents"][0],
                    "metadata": result["metadatas"][0],
                    "id": result["ids"][0]
                }
        except Exception as e:
            logger.error(f"Error retrieving document {doc_id}: {e}")

        return None
