
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)

from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, TypedDict


# ============================================================
# 1. ENVIRONMENT CONFIGURATION
# ============================================================

load_dotenv()

# Read API key from Streamlit Cloud Secrets
# Fallback to local .env environment variable

try:
    api_key = st.secrets.get("GROQ_API_KEY")
except Exception:
    api_key = None

api_key = api_key or os.getenv("GROQ_API_KEY")

# Validate API key

if not api_key:
    st.error(
        "Groq API key is missing. "
        "Please configure GROQ_API_KEY in Streamlit Secrets "
        "or your local .env file."
    )
    st.stop()


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="LangGraph Chat",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            max-width: 820px;
        }

        .app-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 0;
            background: linear-gradient(90deg, #6366f1, #ec4899);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .app-sub {
            color: #8b8b9b;
            margin-top: 0.1rem;
            margin-bottom: 1.2rem;
        }

        [data-testid="stChatMessage"] {
            border-radius: 14px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.5rem;
        }

        footer {
            visibility: hidden;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. AVAILABLE MODELS
# ============================================================

MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


# ============================================================
# 4. LANGGRAPH STATE
# ============================================================

class BotState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ============================================================
# 5. MEMORY CHECKPOINTER
# ============================================================

@st.cache_resource
def get_memory() -> InMemorySaver:
    """
    Shared in-memory checkpointer.

    Preserves conversation checkpoints during
    the running application process.
    """
    return InMemorySaver()


# ============================================================
# 6. BUILD LANGGRAPH
# ============================================================

@st.cache_resource
def build_graph(
    model: str,
    temperature: float,
    system_prompt: str,
):

    # Initialize Groq LLM with API key

    llm = ChatGroq(
        model=model,
        temperature=temperature,
        api_key=api_key,
    )

    # Define chatbot node

    def chat_node(state: BotState):

        messages = state["messages"]

        # Add system prompt

        if system_prompt.strip():

            messages = [
                SystemMessage(content=system_prompt)
            ] + messages

        # Generate response

        response = llm.invoke(messages)

        return {
            "messages": [response]
        }

    # Create StateGraph

    builder = StateGraph(BotState)

    # Add node

    builder.add_node("chat", chat_node)

    # Define edges

    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)

    # Compile graph

    graph = builder.compile(
        checkpointer=get_memory()
    )

    return graph


# ============================================================
# 7. SESSION STATE
# ============================================================

if "thread_id" not in st.session_state:

    st.session_state.thread_id = str(uuid.uuid4())


def new_chat():

    st.session_state.thread_id = str(uuid.uuid4())


# ============================================================
# 8. SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.header("⚙️ Settings")

    model = st.selectbox(
        "Model",
        MODELS,
        index=0,
    )

    temperature = st.slider(
        "Temperature",
        0.0,
        1.5,
        0.0,
        0.1,
    )

    system_prompt = st.text_area(
        "System prompt (optional)",
        placeholder="e.g. You are a concise, friendly assistant.",
        height=110,
    )

    st.divider()

    st.button(
        "➕ New chat",
        on_click=new_chat,
        use_container_width=True,
    )


# ============================================================
# 9. INITIALIZE GRAPH
# ============================================================

try:

    graph = build_graph(
        model,
        temperature,
        system_prompt,
    )

except Exception as e:

    st.error(
        f"Unable to initialize chatbot: {str(e)}"
    )

    st.stop()


config = {
    "configurable": {
        "thread_id": st.session_state.thread_id
    }
}


# ============================================================
# 10. LOAD CONVERSATION HISTORY
# ============================================================

def get_history() -> list[BaseMessage]:

    snapshot = graph.get_state(config)

    return (
        snapshot.values.get("messages", [])
        if snapshot.values
        else []
    )


history = get_history()


# ============================================================
# 11. SIDEBAR CHAT EXPORT
# ============================================================

with st.sidebar:

    if history:

        transcript = "\n\n".join(
            f"{'You' if isinstance(m, HumanMessage) else 'AI'}: {m.content}"
            for m in history
            if isinstance(m, (HumanMessage, AIMessage))
        )

        st.download_button(
            "⬇️ Export chat",
            transcript,
            file_name="chat.txt",
            use_container_width=True,
        )

    st.caption(
        f"Thread: `{st.session_state.thread_id[:8]}` "
        f"· {len(history)} messages"
    )


# ============================================================
# 12. MAIN CHAT INTERFACE
# ============================================================

st.markdown(
    '<p class="app-title">LangGraph Chat</p>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<p class="app-sub">Powered by Groq · {model}</p>',
    unsafe_allow_html=True,
)


if not history:

    st.info(
        "👋 Say something to get started. "
        "I remember our conversation within a chat."
    )


# Display previous conversation

for msg in history:

    if isinstance(msg, HumanMessage):

        with st.chat_message("user", avatar="🧑"):

            st.markdown(msg.content)

    elif isinstance(msg, AIMessage) and msg.content:

        with st.chat_message("assistant", avatar="🤖"):

            st.markdown(msg.content)


# ============================================================
# 13. STREAMING RESPONSE
# ============================================================

def stream_reply(user_input: str):

    """
    Stream tokens from LangGraph as they arrive.
    """

    for chunk, metadata in graph.stream(

        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },

        config,

        stream_mode="messages",

    ):

        if metadata.get("langgraph_node") != "chat":

            continue

        if isinstance(chunk.content, str) and chunk.content:

            yield chunk.content


# ============================================================
# 14. USER INPUT
# ============================================================

if prompt := st.chat_input("Type your message..."):

    # Display user message

    with st.chat_message("user", avatar="🧑"):

        st.markdown(prompt)

    # Generate AI response

    with st.chat_message("assistant", avatar="🤖"):

        try:

            response = st.write_stream(
                stream_reply(prompt)
            )

        except Exception as e:

            st.error(
                f"Something went wrong: {str(e)}"
            )

