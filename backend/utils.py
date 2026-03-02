"""
Utility functions and classes for the agentic chatbot.

This module contains helpers for loading text generation and
summarisation models, managing conversation state and performing a
simple search against a local knowledge base. It is designed to be
resilient: if loading a Hugging Face model fails (for example,
without internet access), it falls back to deterministic behaviour.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# ``transformers`` is an optional dependency. If it cannot be imported
# (for example, in environments without the package installed), we set
# ``pipeline`` and ``Pipeline`` to ``None`` and rely on fallbacks.
try:
    from transformers import pipeline, Pipeline  # type: ignore
except Exception:  # pragma: no cover
    pipeline = None  # type: ignore
    Pipeline = None  # type: ignore

# Path to the configuration file
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
# Path to the knowledge base file
KB_PATH = Path(__file__).resolve().parent / "knowledge_base.json"


def load_config() -> Dict[str, Any]:
    """Load the chatbot configuration from ``config.json``.

    Returns:
        A dictionary with keys ``models`` and ``summarizer``.
    """
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def get_generator(model_name: str) -> Callable[[str], str]:
    """Return a text‑generation function for the given model.

    The returned function accepts a prompt and returns generated text.
    If loading fails, a fallback echo function is returned.

    Args:
        model_name: Name of the model as defined in the config.

    Returns:
        A callable that generates a response from a prompt.
    """
    cfg = load_config()
    model_cfg = cfg["models"].get(model_name)
    if model_cfg is None:
        raise ValueError(f"Unknown model: {model_name}")
    # If transformers is available, attempt to create a generation pipeline
    if pipeline is not None:
        try:
            gen_pipeline: Pipeline = pipeline(
                "text-generation",
                model=model_cfg["generator_model"],
                device=0,
            )

            def generate(prompt: str) -> str:
                outputs = gen_pipeline(
                    prompt,
                    max_new_tokens=model_cfg.get("max_new_tokens", 60),
                    temperature=model_cfg.get("temperature", 0.7),
                )
                text = outputs[0]["generated_text"]
                return text[len(prompt) :].strip()

            return generate
        except Exception:
            pass
    # Fallback: return the prompt with a simple prefix
    def fallback(prompt: str) -> str:
        return f"(echo) {prompt}"

    return fallback


def get_summarizer() -> Callable[[str], str]:
    """Return a summarisation function.

    Tries to load the summariser specified in ``config.json``. If
    loading fails, returns a fallback that truncates the input.

    Returns:
        A callable that summarises long text into a shorter version.
    """
    cfg = load_config()
    summarizer_cfg = cfg.get("summarizer", {})
    model_name = summarizer_cfg.get("model")
    # Use the transformers pipeline if available
    if pipeline is not None and model_name:
        try:
            sum_pipeline: Pipeline = pipeline(
                "summarization",
                model=model_name,
                device=0,
            )

            def summarise(text: str) -> str:
                params = {
                    "max_length": summarizer_cfg.get("max_length", 120),
                    "min_length": summarizer_cfg.get("min_length", 30),
                    "do_sample": False,
                }
                result = sum_pipeline(text, **params)[0]["summary_text"]
                return result.strip()

            return summarise
        except Exception:
            pass
    # Fallback summariser: return the last 200 characters
    def fallback(text: str) -> str:
        return text[-200:]

    return fallback


def load_knowledge_base() -> List[Dict[str, str]]:
    """Load the simple knowledge base from JSON.

    Returns:
        A list of question/answer dictionaries.
    """
    if KB_PATH.exists():
        with open(KB_PATH, "r") as f:
            return json.load(f)
    return []


def search_knowledge_base(query: str) -> Optional[str]:
    """Search the knowledge base for a relevant answer.

    Performs a naive substring match against the ``question`` field of
    each entry. Returns the first matching answer or ``None``.

    Args:
        query: The user’s search query.

    Returns:
        A string answer if found, otherwise ``None``.
    """
    kb = load_knowledge_base()
    query_lower = query.lower()
    for entry in kb:
        if query_lower in entry.get("question", "").lower():
            return entry.get("answer")
    return None


class ConversationManager:
    """Manage conversation history and summarisation.

    This class stores messages per conversation ID. When the number of
    messages exceeds a threshold, it calls a summariser to condense
    older exchanges into a shorter context. The last few messages are
    preserved verbatim to maintain the most recent context.
    """

    def __init__(self, summariser: Callable[[str], str], max_history: int = 10):
        self.summariser = summariser
        self.max_history = max_history
        self.conversations: Dict[str, List[str]] = {}

    def append(self, conv_id: str, speaker: str, message: str) -> None:
        """Append a message to the conversation history."""
        self.conversations.setdefault(conv_id, []).append(f"{speaker}: {message}")
        # If history is too long, summarise older messages
        if len(self.conversations[conv_id]) > self.max_history:
            self._summarise(conv_id)

    def get_history(self, conv_id: str) -> str:
        """Return the entire conversation as a single string."""
        return "\n".join(self.conversations.get(conv_id, []))

    def _summarise(self, conv_id: str) -> None:
        """Summarise the oldest part of the conversation."""
        history = self.conversations[conv_id]
        # Keep the last 4 messages verbatim
        recent = history[-4:]
        older = "\n".join(history[:-4])
        summary = self.summariser(older)
        # Replace history with the summary + recent messages
        new_history = [f"summary: {summary}"] + recent
        self.conversations[conv_id] = new_history