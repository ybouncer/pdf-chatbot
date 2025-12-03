"""
Text Chunking Module
Intelligently splits text into chunks for embedding
"""

import re
from typing import List, Dict, Any
import tiktoken
import logging

logger = logging.getLogger(__name__)


class TextChunker:
    """Smart text chunking with overlap and metadata preservation"""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 200):
        """
        Initialize text chunker

        Args:
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of overlapping tokens between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def chunk_pages(self, pages_content: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Chunk pages into smaller pieces with metadata

        Args:
            pages_content: List of page dictionaries from PDFExtractor

        Returns:
            List of chunks with metadata
        """
        all_chunks = []
        chunk_id = 0

        for page_data in pages_content:
            page_num = page_data["page_number"]
            text = page_data["text"]

            # Skip empty pages
            if not text.strip():
                continue

            # Split into chunks
            chunks = self._split_text(text)

            # Add metadata to each chunk
            for chunk_idx, chunk_text in enumerate(chunks):
                chunk_dict = {
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "page_number": page_num,
                    "chunk_index": chunk_idx,
                    "token_count": len(self.encoding.encode(chunk_text)),
                    "metadata": {
                        "page": page_num,
                        "chunk": chunk_idx,
                        "has_tables": page_data.get("has_tables", False)
                    }
                }
                all_chunks.append(chunk_dict)
                chunk_id += 1

        logger.info(f"Created {len(all_chunks)} chunks from {len(pages_content)} pages")
        return all_chunks

    def _split_text(self, text: str) -> List[str]:
        """
        Split text into chunks with overlap

        Args:
            text: Text to split

        Returns:
            List of text chunks
        """
        # First, try to split by paragraphs
        paragraphs = re.split(r'\n\s*\n', text)

        chunks = []
        current_chunk = []
        current_tokens = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_tokens = len(self.encoding.encode(para))

            # If single paragraph is too large, split by sentences
            if para_tokens > self.chunk_size:
                if current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_tokens = 0

                # Split large paragraph
                sentence_chunks = self._split_by_sentences(para)
                chunks.extend(sentence_chunks)
                continue

            # Check if adding this paragraph exceeds chunk size
            if current_tokens + para_tokens > self.chunk_size and current_chunk:
                # Save current chunk
                chunks.append("\n\n".join(current_chunk))

                # Start new chunk with overlap
                overlap_text = self._get_overlap(current_chunk)
                current_chunk = [overlap_text, para] if overlap_text else [para]
                current_tokens = len(self.encoding.encode("\n\n".join(current_chunk)))
            else:
                current_chunk.append(para)
                current_tokens += para_tokens

        # Add remaining chunk
        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks

    def _split_by_sentences(self, text: str) -> List[str]:
        """Split large text by sentences"""
        # Simple sentence splitter
        sentences = re.split(r'(?<=[.!?])\s+', text)

        chunks = []
        current_chunk = []
        current_tokens = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            sentence_tokens = len(self.encoding.encode(sentence))

            if current_tokens + sentence_tokens > self.chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))

                # Add overlap
                overlap_text = self._get_sentence_overlap(current_chunk)
                current_chunk = [overlap_text, sentence] if overlap_text else [sentence]
                current_tokens = len(self.encoding.encode(" ".join(current_chunk)))
            else:
                current_chunk.append(sentence)
                current_tokens += sentence_tokens

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _get_overlap(self, chunks: List[str]) -> str:
        """Get overlap text from end of current chunk"""
        if not chunks:
            return ""

        overlap_text = chunks[-1]
        overlap_tokens = len(self.encoding.encode(overlap_text))

        if overlap_tokens <= self.chunk_overlap:
            return overlap_text

        # Truncate to overlap size
        tokens = self.encoding.encode(overlap_text)
        overlap_tokens_list = tokens[-self.chunk_overlap:]
        return self.encoding.decode(overlap_tokens_list)

    def _get_sentence_overlap(self, sentences: List[str]) -> str:
        """Get sentence-level overlap"""
        if not sentences:
            return ""

        # Try to get last few sentences up to overlap size
        overlap_sentences = []
        total_tokens = 0

        for sentence in reversed(sentences):
            sentence_tokens = len(self.encoding.encode(sentence))
            if total_tokens + sentence_tokens > self.chunk_overlap:
                break
            overlap_sentences.insert(0, sentence)
            total_tokens += sentence_tokens

        return " ".join(overlap_sentences)

    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Chunk raw text (utility method)

        Args:
            text: Text to chunk
            metadata: Optional metadata to attach

        Returns:
            List of chunks with metadata
        """
        chunks = self._split_text(text)
        metadata = metadata or {}

        result = []
        for idx, chunk_text in enumerate(chunks):
            chunk_dict = {
                "chunk_id": idx,
                "text": chunk_text,
                "chunk_index": idx,
                "token_count": len(self.encoding.encode(chunk_text)),
                "metadata": {**metadata, "chunk": idx}
            }
            result.append(chunk_dict)

        return result
