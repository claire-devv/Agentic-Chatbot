"""
FastAPI server for the advanced agentic chatbot.

This API exposes endpoints for chatting with a language model and
performing a simple search over a local knowledge base. It maintains
conversation state across requests and uses a summariser to compress
long histories. You can customise available models and summarisation
settings via ``config.json``.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List

from .utils import (
    get_generator,
    get_summarizer,
    search_knowledge_base,
    ConversationManager,
)


app = FastAPI(title="Agentic Chatbot API")

# Create a conversation manager with a summariser
summariser_fn = get_summarizer()
conv_manager = ConversationManager(summariser_fn)


class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    model: str


@app.post("/chat")
async def chat(request: ChatRequest) -> Dict[str, List[str]]:
    """Handle a chat message from the user.

    This endpoint accepts a conversation ID, the user's message and a
    model name. It appends the message to the conversation, generates
    a reply using the specified model and returns the updated history.

    Raises:
        HTTPException: If the specified model is not available.
    """
    conversation_id = request.conversation_id.strip()
    if not conversation_id:
        raise HTTPException(status_code=400, detail="conversation_id must be provided")

    # Append the user's message
    conv_manager.append(conversation_id, "user", request.message)

    # Load the generator function for the selected model
    try:
        generator = get_generator(request.model)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Build the prompt: entire history + assistant prefix
    history_text = conv_manager.get_history(conversation_id)
    prompt = f"{history_text}\nassistant:"
    reply = generator(prompt)

    # Append the assistant's reply to the conversation
    conv_manager.append(conversation_id, "assistant", reply)

    # Return the full conversation for display
    return {"conversation": conv_manager.conversations[conversation_id], "reply": reply}


@app.get("/search")
async def search(q: str) -> Dict[str, str]:
    """Search the knowledge base for the given query.

    Args:
        q: The query string.

    Returns:
        A dictionary with the answer if found, otherwise a message.
    """
    answer = search_knowledge_base(q)
    if answer is None:
        return {"answer": "I'm sorry, I couldn't find an answer to that."}
    return {"answer": answer}