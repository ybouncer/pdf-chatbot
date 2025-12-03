"""
LLM Handler Module
Manages interaction with Ollama for text generation
"""

import ollama
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class LLMHandler:
    """Handle LLM operations using Ollama"""

    def __init__(
        self,
        model: str = "llama3",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_tokens: int = 2000
    ):
        """
        Initialize LLM handler

        Args:
            model: Model name (llama3, mistral, phi, etc.)
            base_url: Ollama API base URL
            temperature: Generation temperature
            max_tokens: Maximum tokens to generate
        """
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens

        logger.info(f"Initializing LLM handler with model: {model}")

        # Test connection
        self._test_connection()

    def _test_connection(self) -> bool:
        """Test connection to Ollama"""
        try:
            models = ollama.list()
            logger.info(f"Connected to Ollama. Available models: {len(models.get('models', []))}")
            return True
        except Exception as e:
            logger.warning(f"Could not connect to Ollama: {e}")
            logger.warning("Make sure Ollama is running: 'ollama serve'")
            return False

    def generate_response(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate response using LLM

        Args:
            query: User query
            context: Retrieved context from PDF
            conversation_history: Previous conversation messages
            system_prompt: Optional system prompt

        Returns:
            Generated response
        """
        # Default system prompt
        if system_prompt is None:
            system_prompt = self._get_default_system_prompt()

        # Build messages
        messages = [{"role": "system", "content": system_prompt}]

        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history[-10:])  # Last 10 messages

        # Build user message with context
        user_message = self._build_user_message(query, context)
        messages.append({"role": "user", "content": user_message})

        try:
            logger.info(f"Generating response with model: {self.model}")

            response = ollama.chat(
                model=self.model,
                messages=messages,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            answer = response["message"]["content"]
            logger.info(f"Generated response ({len(answer)} characters)")
            return answer

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            error_message = (
                f"Error: Could not generate response.\n"
                f"Details: {str(e)}\n\n"
                f"Please make sure:\n"
                f"1. Ollama is running ('ollama serve')\n"
                f"2. Model '{self.model}' is installed ('ollama pull {self.model}')"
            )
            return error_message

    def _get_default_system_prompt(self) -> str:
        """Get default system prompt"""
        return """You are an expert AI assistant specialized in analyzing PDF documents. Your role is to:

1. Answer questions based ONLY on the provided context from the PDF document
2. Be specific, precise, and analytical in your responses
3. Always ground your answers in the document content
4. Cite page numbers when referencing specific information
5. If information is not in the provided context, explicitly state: "This information is not covered in the provided document sections."
6. Maintain conversation context and resolve references from previous messages
7. Provide detailed explanations when asked
8. Compare and contrast sections when requested
9. Extract and summarize key points accurately

Important guidelines:
- Do NOT make up information not present in the context
- Do NOT use external knowledge beyond what's in the document
- Be concise but thorough
- Use clear, professional language
- Include citations in format: (Page X)
"""

    def _build_user_message(self, query: str, context: str) -> str:
        """Build user message with context"""
        message = f"""Based on the following context from the PDF document, please answer the question.

CONTEXT:
{context}

QUESTION:
{query}

Please provide a detailed, specific answer based on the context above. Include page references when citing information."""

        return message

    def list_available_models(self) -> List[str]:
        """List available Ollama models"""
        try:
            models_response = ollama.list()
            models = [model["name"] for model in models_response.get("models", [])]
            return models
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []

    def pull_model(self, model_name: str) -> bool:
        """
        Pull a model from Ollama

        Args:
            model_name: Name of model to pull

        Returns:
            Success status
        """
        try:
            logger.info(f"Pulling model: {model_name}")
            ollama.pull(model_name)
            logger.info(f"Successfully pulled model: {model_name}")
            return True
        except Exception as e:
            logger.error(f"Error pulling model: {e}")
            return False

    def stream_response(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        system_prompt: Optional[str] = None
    ):
        """
        Generate streaming response (for better UX)

        Args:
            query: User query
            context: Retrieved context from PDF
            conversation_history: Previous conversation messages
            system_prompt: Optional system prompt

        Yields:
            Response chunks
        """
        if system_prompt is None:
            system_prompt = self._get_default_system_prompt()

        messages = [{"role": "system", "content": system_prompt}]

        if conversation_history:
            messages.extend(conversation_history[-10:])

        user_message = self._build_user_message(query, context)
        messages.append({"role": "user", "content": user_message})

        try:
            stream = ollama.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            for chunk in stream:
                if "message" in chunk and "content" in chunk["message"]:
                    yield chunk["message"]["content"]

        except Exception as e:
            logger.error(f"Error in streaming response: {e}")
            yield f"Error: {str(e)}"
