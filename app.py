import sqlite3

import streamlit as st

from config import APP_ICON, APP_TITLE
from database.repositories.conversation_repo import get_conversation, list_conversations
from knowledge.knowledge_manager import KnowledgeManager
from services.chat_service import ChatService
from ui import chat, conversations, knowledge, learning, memory, settings
from ui.styles import apply_custom_styles

st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout="wide")
apply_custom_styles()
st.session_state.setdefault("active_page", "Dashboard")
if "chat_service" not in st.session_state:
    try:
        st.session_state.chat_service = ChatService()
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        st.error(f"Service initialization failed: {error}")
        st.stop()

service = st.session_state.chat_service
engine = service.chat_engine

if "knowledge_manager" not in st.session_state:
    st.session_state.knowledge_manager = KnowledgeManager(
        db_path=service.db_path,
    )

knowledge_manager = st.session_state.knowledge_manager

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = None


def navigate(destination, chat_id=None):
    st.session_state.active_page = destination
    if chat_id is not None:
        st.session_state.active_conversation_id = chat_id


def new_chat():
    navigate("Dashboard", engine.create_new_conversation())


with st.sidebar:
    st.html('<div class="noir-logo">✦ &nbsp;Nexus</div>')
    st.button("New chat", icon=":material/add:", key="new_chat", width="stretch", on_click=new_chat)
    st.caption("WORKSPACE")
    for destination, label, icon in [
        ("Dashboard", "Chat", "chat_bubble"),
        ("Conversations", "Conversations", "search"),
        ("Long-term Memory", "Memory", "layers"),
        ("Learning Suggestions", "Learning", "lightbulb"),
        ("Knowledge Base", "Knowledge", "folder"),
    ]:
        st.button(
            label, icon=f":material/{icon}:", width="stretch",
            type="primary" if st.session_state.active_page == destination else "secondary",
            on_click=navigate, args=(destination,),
        )
    st.caption("RECENT CHATS")
    for recent_chat in list_conversations(limit=6):
        chat_id = recent_chat["conversation_id"]
        selected = (
            st.session_state.active_page == "Dashboard"
            and st.session_state.active_conversation_id == chat_id
        )
        st.button(
            recent_chat["title"], key=f"recent_{chat_id}", width="stretch",
            type="primary" if selected else "secondary",
            on_click=navigate, args=("Dashboard", chat_id),
        )
    st.divider()
    st.button("Settings", icon=":material/tune:", width="stretch", on_click=navigate,
              args=("Settings",), type="primary" if st.session_state.active_page == "Settings" else "secondary")


page = st.session_state.active_page
if page == "Dashboard":
    active_id = st.session_state.active_conversation_id
    current = get_conversation(active_id) if active_id else None
    if not current or current["is_archived"]:
        recent = list_conversations(limit=1)
        active_id = recent[0]["conversation_id"] if recent else engine.create_new_conversation()
        st.session_state.active_conversation_id = active_id
    chat.render(service, knowledge_manager, active_id, navigate, new_chat)
elif page == "Knowledge Base":
    knowledge.render(knowledge_manager)
elif page == "Conversations":
    conversations.render()
elif page == "Settings":
    settings.render(service)
elif page == "Learning Suggestions":
    learning.render(engine)
elif page == "Long-term Memory":
    memory.render(service)
