# 🤖 NoobBot – AI Chatbot Powered by LangGraph & Groq

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/Framework-LangGraph-green)](https://www.langchain.com/langgraph)
[![Groq](https://img.shields.io/badge/LLM-Groq-orange)](https://groq.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?logo=streamlit)](https://streamlit.io/)

**NoobBot** is a conversational AI chatbot built using **LangGraph, LangChain, Groq, and Streamlit**. It provides an interactive chat experience with conversation memory, configurable LLM models, customizable system prompts, and real-time streaming responses.

The project demonstrates the implementation of a stateful chatbot using LangGraph and its deployment as a web application using Streamlit Community Cloud.

## 🚀 Live Demo

**Try NoobBot here:**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://noobbot-8aq4st9csdc2meuemnlytj.streamlit.app/)

**GitHub Repository:**  
https://github.com/aryan2026-mishra/NoobBot

## ✨ Features

- **Conversational AI:** Interact with an AI assistant through a simple chat interface.
- **LangGraph Workflow:** Uses StateGraph to manage chatbot execution and message flow.
- **Conversation Memory:** Maintains conversation context using LangGraph's InMemorySaver checkpointer.
- **Multiple LLM Models:** Select from supported Groq models.
- **Adjustable Temperature:** Control the creativity of AI responses.
- **Custom System Prompt:** Define the chatbot's behavior and response instructions.
- **Streaming Responses:** Displays AI responses progressively as they are generated.
- **New Chat:** Start a separate conversation with a unique thread ID.
- **Export Chat:** Download conversation history as a text file.
- **Web Interface:** Interactive user interface built with Streamlit.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| LangGraph | Workflow and state management |
| LangChain | LLM integration and message handling |
| Groq API | Large Language Model inference |
| Streamlit | Frontend and web application |
| InMemorySaver | Conversation checkpointing |
| Python-dotenv | Environment variable management |
| Typing Extensions | Type hints and state definitions |

## 🏗️ Application Architecture

The chatbot follows a simple LangGraph workflow:

```text
        User Input
             |
             v
      Streamlit Interface
             |
             v
        HumanMessage
             |
             v
       LangGraph StateGraph
             |
             v
          Chat Node
             |
             v
         Groq LLM
             |
             v
       AI Generated Response
             |
             v
      Update Conversation State
             |
             v
       Streamlit Chat UI
```

### How It Works

1. The user enters a message through the Streamlit chat interface.
2. The message is converted into a HumanMessage.
3. LangGraph receives the message through its state.
4. The chat node sends the conversation history and system prompt to the Groq LLM.
5. The LLM generates a response.
6. LangGraph updates the conversation state using the `add_messages` reducer.
7. The response is streamed to the Streamlit interface.
8. The checkpointer maintains conversation history for the current thread.

## 🧠 LangGraph Implementation

The chatbot uses a TypedDict state to manage messages.

```python
class BotState(TypedDict):
    messages: Annotated[
        list[BaseMessage],
        add_messages
    ]
```

The workflow is constructed using StateGraph:

```python
builder = StateGraph(BotState)

builder.add_node("chat", chat_node)

builder.add_edge(START, "chat")
builder.add_edge("chat", END)

graph = builder.compile(
    checkpointer=InMemorySaver()
)
```

Each conversation is assigned a unique thread ID to maintain separate conversation histories.

## 📂 Project Structure

```text
NoobBot/
│
├── app.py
│   └── Main Streamlit application
│
├── requirements.txt
│   └── Project dependencies
│
├── .gitignore
│   └── Files excluded from Git
│
├── README.md
│   └── Project documentation
│
└── NoobBot.ipynb
    └── Original chatbot implementation
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/aryan2026-mishra/NoobBot.git

cd NoobBot
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Groq API Key

Get your API key from:

https://console.groq.com/keys

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

**Important:** Never upload your `.env` file or expose your API key on GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

The application will open at:

```text
http://localhost:8501
```

## ☁️ Deployment

NoobBot is configured for deployment using **Streamlit Community Cloud**.

Deployment platform:

https://share.streamlit.io/

The application uses Streamlit Secrets to securely access the Groq API key in the cloud environment.

Add the following in Streamlit Cloud Secrets:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

## 🔮 Future Improvements

Potential improvements for future versions:

- Persistent conversation storage using SQLite or PostgreSQL.
- User authentication and personalized chat sessions.
- Integration of external tools and web search.
- Retrieval-Augmented Generation (RAG) capabilities.
- Human-in-the-loop interaction.
- Advanced LangGraph workflows and conditional routing.
- Improved conversation management and chat history.

## ⚠️ Current Limitations

- Conversation checkpoints use InMemorySaver and are not permanently stored.
- Conversation history may be lost when the application restarts.
- The application currently does not include user authentication.
- Model availability depends on the Groq API and its current supported models.

## 👨‍💻 Author

**Aryan Mishra**

B.Tech Computer Science & Engineering

Interested in Data Analytics, Generative AI, Agentic AI, LangChain, and LangGraph.

- **GitHub:** https://github.com/aryan2026-mishra
- **LinkedIn:** https://www.linkedin.com/in/aryan-mishra-61561b298/

---

⭐ If you find this project useful, consider giving the repository a star!
