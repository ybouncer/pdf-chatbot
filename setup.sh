#!/bin/bash

# PDF Chatbot Setup Script
# This script sets up the environment and checks prerequisites

echo "🚀 PDF Chatbot - Setup Script"
echo "=============================="
echo ""

# Check Python version
echo "1️⃣  Checking Python version..."
if command -v python3 &> /dev/null; then
    PYTHON_VERSION=$(python3 --version)
    echo "   ✅ $PYTHON_VERSION found"
else
    echo "   ❌ Python 3 not found. Please install Python 3.8 or higher."
    exit 1
fi

# Check if Ollama is installed
echo ""
echo "2️⃣  Checking Ollama installation..."
if command -v ollama &> /dev/null; then
    echo "   ✅ Ollama is installed"

    # Check if Ollama is running
    if curl -s http://localhost:11434/api/tags &> /dev/null; then
        echo "   ✅ Ollama is running"

        # List available models
        echo ""
        echo "   📦 Available models:"
        ollama list
    else
        echo "   ⚠️  Ollama is not running"
        echo "   💡 Start it with: ollama serve"
    fi
else
    echo "   ❌ Ollama not found"
    echo "   📥 Install from: https://ollama.ai"
    echo ""
    echo "   Installation commands:"
    echo "   - macOS/Linux: curl -fsSL https://ollama.ai/install.sh | sh"
    echo "   - Then run: ollama serve"
fi

# Create virtual environment
echo ""
echo "3️⃣  Setting up virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "   ✅ Virtual environment created"
else
    echo "   ℹ️  Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "4️⃣  Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "5️⃣  Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "   ✅ Dependencies installed"

# Create necessary directories
echo ""
echo "6️⃣  Creating directories..."
mkdir -p data/vector_db
mkdir -p uploads
echo "   ✅ Directories created"

# Check if models need to be downloaded
echo ""
echo "7️⃣  Checking LLM models..."
if command -v ollama &> /dev/null; then
    if curl -s http://localhost:11434/api/tags &> /dev/null; then
        MODEL_COUNT=$(ollama list | grep -v "NAME" | wc -l)
        if [ $MODEL_COUNT -eq 0 ]; then
            echo "   ⚠️  No models found"
            echo ""
            read -p "   Would you like to download Llama 3? (y/n) " -n 1 -r
            echo
            if [[ $REPLY =~ ^[Yy]$ ]]; then
                echo "   📥 Downloading Llama 3 (this may take a few minutes)..."
                ollama pull llama3
                echo "   ✅ Llama 3 downloaded"
            fi
        else
            echo "   ✅ Found $MODEL_COUNT model(s)"
        fi
    fi
fi

echo ""
echo "=============================="
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Make sure Ollama is running:"
echo "   ollama serve"
echo ""
echo "3. Run the application:"
echo "   streamlit run app.py"
echo ""
echo "Or use the CLI interface:"
echo "   python cli.py"
echo ""
