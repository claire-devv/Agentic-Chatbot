"""
Streamlit interface for the agentic chatbot.

This simple front‑end allows the user to select a language model,
enter a conversation ID and chat with the backend. It maintains
conversation state in the Streamlit session and displays the full
history after each exchange.
"""

import json
from pathlib import Path
from typing import List

import streamlit as st
import requests


# Load model names from config.json
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.json"
with open(CONFIG_PATH, "r") as f:
    CONFIG = json.load(f)


def send_message(api_url: str, conv_id: str, message: str, model: str) -> List[str]:
    """Send a message to the backend and return the updated conversation."""
    payload = {"conversation_id": conv_id, "message": message, "model": model}
    response = requests.post(f"{api_url}/chat", json=payload, timeout=30)
    if response.status_code != 200:
        st.error(f"Error: {response.json().get('detail', response.status_code)}")
        return []
    data = response.json()
    return data.get("conversation", [])


def search(api_url: str, query: str) -> str:
    """Perform a search against the knowledge base."""
    params = {"q": query}
    response = requests.get(f"{api_url}/search", params=params, timeout=10)
    if response.status_code != 200:
        return "Error contacting search API"
    return response.json().get("answer", "No answer found")


def main() -> None:
    st.set_page_config(page_title="Agentic Chatbot")
    st.title("🤖 Agentic Chatbot")

    # Backend settings
    default_api_url = "http://localhost:8000"
    api_url = st.sidebar.text_input("API URL", default_api_url)

    # Select model
    model_names = list(CONFIG.get("models", {}).keys())
    selected_model = st.sidebar.selectbox("Choose a model", model_names)

    # Conversation identifier
    conv_id = st.sidebar.text_input("Conversation ID", value="guest")

    st.sidebar.write("---")
    if st.sidebar.button("Clear conversation"):
        st.session_state.conversation = []

    # Initialize session state
    if "conversation" not in st.session_state:
        st.session_state.conversation: List[str] = []

    # Display conversation history
    chat_container = st.container()
    with chat_container:
        for line in st.session_state.conversation:
            if line.startswith("user:"):
                st.markdown(f"**You:** {line[len('user: '):]}")
            elif line.startswith("assistant:"):
                st.markdown(f"**Assistant:** {line[len('assistant: '):]}")
            elif line.startswith("summary:"):
                st.markdown(f"_Summary: {line[len('summary: '):]}_")

    st.write("---")

    # Input area
    user_input = st.text_input("Your message", key="message_input")
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("Send") and user_input.strip():
            new_history = send_message(api_url, conv_id, user_input, selected_model)
            if new_history:
                st.session_state.conversation = new_history
            st.experimental_rerun()
    with col2:
        search_query = st.text_input("Ask the search tool", key="search_input")
        if st.button("Search") and search_query.strip():
            answer = search(api_url, search_query)
            st.info(answer)


if __name__ == "__main__":
    main()