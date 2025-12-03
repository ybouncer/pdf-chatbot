#!/usr/bin/env python3
"""
Test script to verify project structure and imports
"""

import sys
from pathlib import Path

def test_imports():
    """Test all module imports"""
    print("Testing module imports...\n")

    modules = [
        ("config", "Configuration"),
        ("src.pdf_extractor", "PDF Extractor"),
        ("src.text_chunker", "Text Chunker"),
        ("src.embeddings", "Embeddings"),
        ("src.vector_store", "Vector Store"),
        ("src.llm_handler", "LLM Handler"),
        ("src.rag_pipeline", "RAG Pipeline"),
    ]

    success = True
    for module_name, display_name in modules:
        try:
            __import__(module_name)
            print(f"✅ {display_name}: OK")
        except ImportError as e:
            print(f"❌ {display_name}: FAILED - {e}")
            success = False

    return success


def test_structure():
    """Test directory structure"""
    print("\n" + "="*60)
    print("Testing directory structure...\n")

    required_dirs = [
        "src",
        "examples",
        "data",
        "uploads",
    ]

    required_files = [
        "config.py",
        "requirements.txt",
        "README.md",
        "app.py",
        "cli.py",
        "setup.sh",
        "src/__init__.py",
        "src/pdf_extractor.py",
        "src/text_chunker.py",
        "src/embeddings.py",
        "src/vector_store.py",
        "src/llm_handler.py",
        "src/rag_pipeline.py",
        "examples/sample_usage.py",
    ]

    success = True

    # Check directories
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        if dir_path.exists() and dir_path.is_dir():
            print(f"✅ Directory: {dir_name}")
        else:
            print(f"❌ Directory missing: {dir_name}")
            success = False

    print()

    # Check files
    for file_name in required_files:
        file_path = Path(file_name)
        if file_path.exists() and file_path.is_file():
            size = file_path.stat().st_size
            print(f"✅ File: {file_name} ({size} bytes)")
        else:
            print(f"❌ File missing: {file_name}")
            success = False

    return success


def print_summary():
    """Print project summary"""
    print("\n" + "="*60)
    print("Project Summary")
    print("="*60)

    total_files = sum(1 for _ in Path('.').rglob('*.py'))
    total_lines = 0

    for py_file in Path('.').rglob('*.py'):
        if 'venv' not in str(py_file) and '__pycache__' not in str(py_file):
            try:
                with open(py_file) as f:
                    total_lines += len(f.readlines())
            except:
                pass

    print(f"\n📊 Statistics:")
    print(f"   - Python files: {total_files}")
    print(f"   - Total lines: {total_lines:,}")
    print(f"\n📁 Project Structure:")
    print(f"   - Core modules: 7")
    print(f"   - Example scripts: 1")
    print(f"   - Applications: 2 (Web + CLI)")
    print()


def main():
    print("="*60)
    print("PDF Chatbot - Structure Validation")
    print("="*60)
    print()

    # Test imports
    import_success = test_imports()

    # Test structure
    structure_success = test_structure()

    # Print summary
    print_summary()

    # Final result
    print("="*60)
    if import_success and structure_success:
        print("✅ All tests passed!")
        print("="*60)
        print("\n🚀 Ready to run!")
        print("\nNext steps:")
        print("1. Make sure Ollama is running: ollama serve")
        print("2. Run the web app: streamlit run app.py")
        print("3. Or use CLI: python cli.py <pdf_file>")
        return 0
    else:
        print("❌ Some tests failed!")
        print("="*60)
        print("\nPlease install dependencies:")
        print("pip install -r requirements.txt")
        return 1


if __name__ == "__main__":
    sys.exit(main())
