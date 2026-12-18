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

load_dotenv()

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="LangGraph Chat",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; max-width: 820px; }
        .app-title {
            font-size: 2rem; font-weight: 700; margin-bottom: 0;
            background: linear-gradient(90deg, #6366f1, #ec4899);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .app-sub { color: #8b8b9b; margin-top: 0.1rem; margin-bottom: 1.2rem; }
        [data-testid="stChatMessage"] {
            border-radius: 14px; padding: 0.9rem 1rem; margin-bottom: 0.5rem;
        }
        footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


# ----------------------------------------------------------------------------
# Graph (cached so it isn't rebuilt on every Streamlit rerun)
# ----------------------------------------------------------------------------
class BotState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


@st.cache_resource
def get_memory() -> InMemorySaver:
    """One shared checkpointer, so history survives reruns and setting changes."""
    return InMemorySaver()


@st.cache_resource
def build_graph(model: str, temperature: float, system_prompt: str):
    llm = ChatGroq(model=model, temperature=temperature)

    def chat_node(state: BotState):
        messages = state["messages"]
        if system_prompt.strip():
            # Prepended per call, not stored in the saved history
            messages = [SystemMessage(content=system_prompt)] + messages
        response = llm.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(BotState)
    builder.add_node("chat", chat_node)
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile(checkpointer=get_memory())


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


def new_chat():
    st.session_state.thread_id = str(uuid.uuid4())


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox("Model", MODELS, index=0)
    temperature = st.slider("Temperature", 0.0, 1.5, 0.0, 0.1)
    system_prompt = st.text_area(
        "System prompt (optional)",
        placeholder="e.g. You are a concise, friendly assistant.",
        height=110,
    )

    st.divider()
    st.button("➕ New chat", on_click=new_chat, use_container_width=True)

graph = build_graph(model, temperature, system_prompt)
config = {"configurable": {"thread_id": st.session_state.thread_id}}


# ----------------------------------------------------------------------------
# Load history from the graph's checkpoint (single source of truth)
# ----------------------------------------------------------------------------
def get_history() -> list[BaseMessage]:
    snapshot = graph.get_state(config)
    return snapshot.values.get("messages", []) if snapshot.values else []


history = get_history()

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
    st.caption(f"Thread: `{st.session_state.thread_id[:8]}` · {len(history)} messages")


# ----------------------------------------------------------------------------
# Main UI
# ----------------------------------------------------------------------------
st.markdown('<p class="app-title">LangGraph Chat</p>', unsafe_allow_html=True)
st.markdown(
    f'<p class="app-sub">Powered by Groq · {model}</p>', unsafe_allow_html=True
)

if not history:
    st.info("👋 Say something to get started. I remember our conversation within a chat.")

for msg in history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user", avatar="🧑"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage) and msg.content:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg.content)


def stream_reply(user_input: str):
    """Yield tokens from the graph as they arrive."""
    for chunk, metadata in graph.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config,
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") != "chat":
            continue
        if isinstance(chunk.content, str) and chunk.content:
            yield chunk.content


if prompt := st.chat_input("Type your message..."):
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🤖"):
        try:
            st.write_stream(stream_reply(prompt))
        except Exception as e:
            st.error(f"Something went wrong: {e}")