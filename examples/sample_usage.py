"""
Sample Usage Examples for PDF Chatbot
Demonstrates how to use the RAG pipeline programmatically
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag_pipeline import RAGPipeline
import config


def example_basic_usage():
    """Basic usage example"""
    print("=" * 80)
    print("EXAMPLE 1: Basic PDF Query")
    print("=" * 80)

    # Initialize RAG pipeline
    rag = RAGPipeline(
        vector_db_path=str(config.VECTOR_DB_DIR),
        llm_model="llama3"
    )

    # Ingest a PDF (replace with your PDF path)
    pdf_path = "your_document.pdf"

    print(f"\n📄 Ingesting PDF: {pdf_path}")
    stats = rag.ingest_pdf(pdf_path, reset_store=True)

    print(f"\n✅ Ingestion complete!")
    print(f"   - Total pages: {stats['total_pages']}")
    print(f"   - Total chunks: {stats['total_chunks']}")
    print(f"   - Total words: {stats['total_words']:,}")

    # Query the document
    question = "What is the main topic of this document?"
    print(f"\n❓ Question: {question}")

    response = rag.query(question)

    print(f"\n💬 Answer:")
    print(response['answer'])

    print(f"\n📚 Sources:")
    for idx, source in enumerate(response['sources'], 1):
        print(f"   {idx}. Page {source['page']}: {source['preview'][:100]}...")


def example_conversation():
    """Example with conversation history"""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Multi-turn Conversation")
    print("=" * 80)

    rag = RAGPipeline(
        vector_db_path=str(config.VECTOR_DB_DIR),
        llm_model="llama3"
    )

    # Assume PDF is already ingested
    questions = [
        "What are the key findings in chapter 2?",
        "Can you elaborate on the first finding?",
        "How does this compare to chapter 3?"
    ]

    for idx, question in enumerate(questions, 1):
        print(f"\n{'=' * 40}")
        print(f"Question {idx}: {question}")
        print('=' * 40)

        response = rag.query(question, include_history=True)
        print(f"\nAnswer: {response['answer'][:300]}...")

    # View conversation history
    print(f"\n📜 Conversation History:")
    history = rag.get_history()
    print(f"Total messages: {len(history)}")


def example_advanced_retrieval():
    """Advanced retrieval with custom parameters"""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Advanced Retrieval")
    print("=" * 80)

    rag = RAGPipeline(
        vector_db_path=str(config.VECTOR_DB_DIR),
        llm_model="llama3",
        top_k=10  # Retrieve more chunks
    )

    # Query with more context
    question = "Provide a comprehensive summary of the methodology section"

    print(f"\n❓ Question: {question}")
    print(f"📊 Retrieving top 10 chunks for comprehensive context...")

    response = rag.query(question, top_k=10)

    print(f"\n💬 Answer:")
    print(response['answer'])

    print(f"\n📈 Statistics:")
    print(f"   - Chunks retrieved: {response['retrieved_chunks']}")
    print(f"   - Context length: {response['context_length']} characters")


def example_streaming_response():
    """Example with streaming response"""
    print("\n" + "=" * 80)
    print("EXAMPLE 4: Streaming Response")
    print("=" * 80)

    rag = RAGPipeline(
        vector_db_path=str(config.VECTOR_DB_DIR),
        llm_model="llama3"
    )

    question = "Explain the main conclusions of the paper"

    print(f"\n❓ Question: {question}")
    print(f"\n💬 Streaming Answer:")
    print("-" * 80)

    for chunk in rag.stream_query(question):
        if chunk["type"] == "sources":
            print(f"\n📚 Retrieved {len(chunk['data'])} sources")

        elif chunk["type"] == "answer_chunk":
            print(chunk["data"], end="", flush=True)

        elif chunk["type"] == "complete":
            print("\n" + "-" * 80)
            print(f"✅ Complete! Answer length: {len(chunk['data']['answer'])} characters")


def example_cli_interface():
    """Simple CLI interface example"""
    print("\n" + "=" * 80)
    print("EXAMPLE 5: Interactive CLI")
    print("=" * 80)

    rag = RAGPipeline(
        vector_db_path=str(config.VECTOR_DB_DIR),
        llm_model="llama3"
    )

    print("\nWelcome to PDF Chatbot CLI!")
    print("Commands: 'quit' to exit, 'clear' to clear history, 'stats' for statistics")
    print("-" * 80)

    while True:
        try:
            question = input("\n🤔 You: ").strip()

            if not question:
                continue

            if question.lower() == 'quit':
                print("Goodbye!")
                break

            if question.lower() == 'clear':
                rag.clear_history()
                print("✅ Conversation history cleared!")
                continue

            if question.lower() == 'stats':
                stats = rag.get_stats()
                print(f"\n📊 Statistics:")
                for key, value in stats.items():
                    print(f"   {key}: {value}")
                continue

            # Process query
            response = rag.query(question)

            print(f"\n🤖 Assistant: {response['answer']}")

            # Show sources
            print(f"\n📚 Sources (Pages): ", end="")
            pages = [str(s['page']) for s in response['sources']]
            print(", ".join(pages))

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    print("\n🚀 PDF Chatbot - Sample Usage Examples")
    print("=" * 80)

    # Run examples (uncomment to use)
    # example_basic_usage()
    # example_conversation()
    # example_advanced_retrieval()
    # example_streaming_response()
    # example_cli_interface()

    print("\n💡 Tip: Uncomment the example functions you want to run!")
    print("   Make sure to replace 'your_document.pdf' with an actual PDF path.")
