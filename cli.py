#!/usr/bin/env python3
"""
PDF Chatbot - Command Line Interface
Simple CLI for querying PDFs from the terminal
"""

import sys
import argparse
from pathlib import Path
import logging

from src.rag_pipeline import RAGPipeline
import config

# Configure logging
logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def print_banner():
    """Print application banner"""
    print("\n" + "=" * 80)
    print("📚 PDF Chatbot - Command Line Interface")
    print("=" * 80 + "\n")


def process_pdf(rag: RAGPipeline, pdf_path: str) -> bool:
    """Process a PDF file"""
    pdf_file = Path(pdf_path)

    if not pdf_file.exists():
        print(f"❌ Error: File '{pdf_path}' not found")
        return False

    if not pdf_file.suffix.lower() == '.pdf':
        print(f"❌ Error: File '{pdf_path}' is not a PDF")
        return False

    print(f"📄 Processing: {pdf_file.name}")
    print("⏳ This may take a moment...\n")

    try:
        stats = rag.ingest_pdf(str(pdf_file), reset_store=True)

        print("✅ PDF processed successfully!\n")
        print(f"📊 Statistics:")
        print(f"   - Pages: {stats['total_pages']}")
        print(f"   - Chunks: {stats['total_chunks']}")
        print(f"   - Words: {stats['total_words']:,}")
        print()

        return True

    except Exception as e:
        print(f"❌ Error processing PDF: {e}")
        return False


def interactive_mode(rag: RAGPipeline):
    """Run interactive chat mode"""
    print("💬 Interactive Mode")
    print("-" * 80)
    print("Commands:")
    print("  - Type your question to query the PDF")
    print("  - 'clear' - Clear conversation history")
    print("  - 'stats' - Show statistics")
    print("  - 'quit' or 'exit' - Exit the program")
    print("-" * 80)
    print()

    while True:
        try:
            # Get user input
            question = input("🤔 You: ").strip()

            if not question:
                continue

            # Handle commands
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Goodbye!\n")
                break

            if question.lower() == 'clear':
                rag.clear_history()
                print("✅ Conversation history cleared!\n")
                continue

            if question.lower() == 'stats':
                stats = rag.get_stats()
                print("\n📊 Statistics:")
                for key, value in stats.items():
                    print(f"   {key}: {value}")
                print()
                continue

            # Process query
            print("\n🤖 Assistant: ", end="", flush=True)

            response = rag.query(question)
            answer = response['answer']

            # Print answer
            print(answer)

            # Print sources
            sources = response['sources']
            if sources:
                pages = sorted(set(str(s['page']) for s in sources))
                print(f"\n📚 Sources: Pages {', '.join(pages)}")

            print()

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!\n")
            break

        except Exception as e:
            print(f"\n❌ Error: {e}\n")


def single_query_mode(rag: RAGPipeline, question: str):
    """Process a single query and exit"""
    print(f"❓ Question: {question}\n")

    try:
        response = rag.query(question)

        print("💬 Answer:")
        print("-" * 80)
        print(response['answer'])
        print("-" * 80)

        # Print sources
        sources = response['sources']
        if sources:
            print("\n📚 Sources:")
            for idx, source in enumerate(sources, 1):
                print(f"\n{idx}. Page {source['page']}")
                print(f"   {source['preview'][:150]}...")

        print()

    except Exception as e:
        print(f"❌ Error: {e}\n")
        sys.exit(1)


def main():
    """Main CLI function"""
    parser = argparse.ArgumentParser(
        description="PDF Chatbot - Intelligent Document Analysis CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a PDF and start interactive mode
  python cli.py document.pdf

  # Ask a single question
  python cli.py document.pdf -q "What is the main topic?"

  # Use a different model
  python cli.py document.pdf --model mistral

  # Adjust retrieval
  python cli.py document.pdf --top-k 10
        """
    )

    parser.add_argument(
        'pdf',
        type=str,
        help='Path to PDF file'
    )

    parser.add_argument(
        '-q', '--query',
        type=str,
        help='Single query mode (ask one question and exit)'
    )

    parser.add_argument(
        '--model',
        type=str,
        default=config.DEFAULT_MODEL,
        help=f'LLM model to use (default: {config.DEFAULT_MODEL})'
    )

    parser.add_argument(
        '--top-k',
        type=int,
        default=config.TOP_K_RESULTS,
        help=f'Number of chunks to retrieve (default: {config.TOP_K_RESULTS})'
    )

    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Verbose output'
    )

    args = parser.parse_args()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)

    # Print banner
    print_banner()

    # Initialize RAG pipeline
    print("🔧 Initializing RAG Pipeline...")
    try:
        rag = RAGPipeline(
            vector_db_path=str(config.VECTOR_DB_DIR),
            llm_model=args.model,
            top_k=args.top_k
        )
        print("✅ Pipeline initialized\n")
    except Exception as e:
        print(f"❌ Error initializing pipeline: {e}")
        print("\nMake sure:")
        print("1. Ollama is running (ollama serve)")
        print(f"2. Model '{args.model}' is installed (ollama pull {args.model})")
        sys.exit(1)

    # Process PDF
    if not process_pdf(rag, args.pdf):
        sys.exit(1)

    # Run in appropriate mode
    if args.query:
        single_query_mode(rag, args.query)
    else:
        interactive_mode(rag)


if __name__ == "__main__":
    main()
