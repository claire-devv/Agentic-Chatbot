# Advanced Agentic Chatbot (Simplified)

This project is a lightweight demonstration of an **agentic chatbot**
architecture inspired by modern conversational AI systems. It combines
an API built with FastAPI, a simple Streamlit user interface and a
configuration file to support multiple language models. The goal is to
illustrate how to structure an extensible chatbot with model selection,
conversation memory and summarisation without relying on proprietary
services.

## Features

- **Multiple models:** Choose between different text‑generation models
  defined in `config.json`. The default configuration uses a small
  open‑source model (`gpt2`) for response generation and a summariser
  model (`facebook/bart‑large‑cnn`) to condense long conversations.
- **Conversation memory:** Each chat is tracked by a conversation ID.
  Messages are stored so the chatbot can maintain context. When the
  dialogue becomes long, the history is summarised to keep the prompt
  length manageable.
- **Agentic workflow:** The backend can perform an external “search”
  by looking up a local knowledge base (`knowledge_base.json`). This
  simulates an agent calling tools to fetch relevant information.
- **Streamlit front‑end:** A user‑friendly interface allows you to
  select a model, enter messages and view the conversation history.
  Responses are fetched from the FastAPI backend.
- **Easy customisation:** Edit `config.json` to add more models or
  change default parameters. The code in `utils.py` is organised so
  you can swap in your own generators or tool calls.

## Repository structure

```text
agentic_chatbot/
├── backend/
│   ├── app.py            # FastAPI server for chat and search
│   ├── utils.py          # Helper functions for model loading and responses
│   └── knowledge_base.json # Sample knowledge base for the search tool
├── frontend/
│   └── app.py            # Streamlit interface for user interaction
├── config.json           # Available models and summariser config
├── requirements.txt      # Python dependencies
└── README.md            # Project overview and usage
```

## Quick start

1. **Install dependencies**

   It’s recommended to use a virtual environment. Install the
   requirements for both backend and frontend:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Run the backend**

   Start the FastAPI server on port 8000:

   ```bash
   uvicorn backend.app:app --reload --port 8000
   ```

   The API exposes two endpoints:

   - `POST /chat`: send a message with a `conversation_id` and
     `model_name`. It returns the assistant’s reply and the updated
     conversation.
   - `GET /search?q=<query>`: search the local knowledge base for a
     matching answer.

3. **Run the frontend**

   Launch the Streamlit interface in a separate terminal:

   ```bash
   streamlit run frontend/app.py --server.port 8501
   ```

   Open your browser to http://localhost:8501. Select a model from
   the sidebar, enter your name (conversation ID) and start chatting.

## Customisation ideas

- **Add more models:** Modify `config.json` to include other
  Hugging Face model names. You can then load them via the Hugging
  Face hub using the code in `utils.py`. Be aware that large models
  may require GPUs and significant memory.
- **Connect real tools:** Replace the fake knowledge base search in
  `backend/utils.py` with calls to external APIs (e.g. Wikipedia
  search or your own data sources).
- **Enhance summarisation:** Use more advanced summarisation methods
  or integrate memory‑compression strategies.
- **Deploy with Docker:** Create a `Dockerfile` and `docker-compose.yml`
  to run the backend and frontend in containers. This repository uses
  plain Python to keep things simple.

## Licence

This project is provided under the MIT licence. You are free to use,
modify and distribute it, but please attribute the original source.