"""
PDF Extraction Module
Handles PDF text extraction with structure preservation
"""

import pdfplumber
from typing import List, Dict, Any
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PDFChunk:
    """Represents a chunk of text from PDF with metadata"""
    text: str
    page_number: int
    chunk_index: int
    metadata: Dict[str, Any]


class PDFExtractor:
    """Extract text and structure from PDF documents"""

    def __init__(self, pdf_path: str):
        """
        Initialize PDF extractor

        Args:
            pdf_path: Path to the PDF file
        """
        self.pdf_path = pdf_path
        self.pages_content: List[Dict[str, Any]] = []
        self.full_text = ""

    def extract(self) -> Dict[str, Any]:
        """
        Extract text and metadata from PDF

        Returns:
            Dictionary containing extracted text and metadata
        """
        logger.info(f"Extracting content from: {self.pdf_path}")

        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                total_pages = len(pdf.pages)
                logger.info(f"Total pages: {total_pages}")

                for page_num, page in enumerate(pdf.pages, start=1):
                    # Extract text
                    text = page.extract_text() or ""

                    # Extract tables
                    tables = page.extract_tables()

                    # Process tables into text
                    table_text = ""
                    if tables:
                        for table_idx, table in enumerate(tables):
                            table_text += f"\n\n[Table {table_idx + 1}]\n"
                            for row in table:
                                row_text = " | ".join([str(cell) if cell else "" for cell in row])
                                table_text += row_text + "\n"

                    # Combine text and tables
                    full_page_text = text + table_text

                    # Store page content
                    page_data = {
                        "page_number": page_num,
                        "text": full_page_text,
                        "has_tables": len(tables) > 0,
                        "table_count": len(tables),
                        "char_count": len(full_page_text),
                        "word_count": len(full_page_text.split())
                    }

                    self.pages_content.append(page_data)
                    self.full_text += f"\n\n--- Page {page_num} ---\n\n{full_page_text}"

                logger.info(f"Successfully extracted {total_pages} pages")

                return {
                    "pages": self.pages_content,
                    "full_text": self.full_text,
                    "total_pages": total_pages,
                    "total_chars": len(self.full_text),
                    "total_words": len(self.full_text.split()),
                    "metadata": {
                        "filename": self.pdf_path,
                        "pages": total_pages
                    }
                }

        except Exception as e:
            logger.error(f"Error extracting PDF: {str(e)}")
            raise

    def get_page_text(self, page_number: int) -> str:
        """
        Get text from a specific page

        Args:
            page_number: Page number (1-indexed)

        Returns:
            Text content of the page
        """
        if 0 < page_number <= len(self.pages_content):
            return self.pages_content[page_number - 1]["text"]
        return ""

    def search_text(self, query: str) -> List[Dict[str, Any]]:
        """
        Search for text across all pages

        Args:
            query: Search query

        Returns:
            List of pages containing the query
        """
        results = []
        query_lower = query.lower()

        for page_data in self.pages_content:
            if query_lower in page_data["text"].lower():
                results.append({
                    "page_number": page_data["page_number"],
                    "text": page_data["text"],
                    "context": self._extract_context(page_data["text"], query)
                })

        return results

    def _extract_context(self, text: str, query: str, context_chars: int = 200) -> str:
        """Extract context around a query match"""
        text_lower = text.lower()
        query_lower = query.lower()

        index = text_lower.find(query_lower)
        if index == -1:
            return ""

        start = max(0, index - context_chars)
        end = min(len(text), index + len(query) + context_chars)

        context = text[start:end]
        if start > 0:
            context = "..." + context
        if end < len(text):
            context = context + "..."

        return context
