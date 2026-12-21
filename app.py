
import sqlite3

import streamlit as st

from database.repositories.conversation_repo import (
    archive_conversation,
    delete_conversation,
    list_conversations,
    update_conversation,
)
from database.repositories.memory_repo import (
    delete_memory,
    list_memories,
    update_memory,
)
from database.repositories.settings_repo import (
    set_setting,
)
from services.chat_service import ChatService

# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Personal Learning AI Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Personal Learning AI Assistant")
st.caption(
    "A local AI assistant powered by Ollama, RAG, "
    "conversational learning, and long-term memory."
)


# =========================================================
# SERVICE INITIALIZATION
# =========================================================

if "chat_service" not in st.session_state:
    try:
        st.session_state.chat_service = ChatService()
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as error:
        st.error(f"Service initialization failed: {error}")
        st.stop()

service = st.session_state.chat_service
engine = service.chat_engine


# =========================================================
# SESSION STATE
# =========================================================

if "active_conversation_id" not in st.session_state:
    st.session_state.active_conversation_id = None

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "last_sources_message_id" not in st.session_state:
    st.session_state.last_sources_message_id = None


# =========================================================
# SIDEBAR - CONVERSATIONS
# =========================================================

with st.sidebar:

    st.title("💬 Conversations")

    if st.button("➕ New Chat", use_container_width=True):
        conversation_id = engine.create_new_conversation()

        st.session_state.active_conversation_id = conversation_id
        st.session_state.last_sources = []
        st.session_state.last_sources_message_id = None

        st.rerun()

    conversations = list_conversations()

    conversation_ids = [
        item["conversation_id"]
        for item in conversations
    ]

    if not conversations:
        conversation_id = engine.create_new_conversation()
        st.session_state.active_conversation_id = conversation_id
        st.rerun()

    if (
        st.session_state.active_conversation_id
        not in conversation_ids
    ):
        st.session_state.active_conversation_id = conversation_ids[0]

    conversation_titles = {
        item["conversation_id"]: item["title"]
        for item in conversations
    }

    st.selectbox(
        "Select conversation",
        options=conversation_ids,
        format_func=lambda conversation_id: (
            conversation_titles.get(
                conversation_id,
                f"Conversation {conversation_id}",
            )
        ),
        key="active_conversation_id",
    )

    active_id = st.session_state.active_conversation_id

    with st.expander("Manage conversation"):

        new_title = st.text_input(
            "Conversation title",
            value=conversation_titles.get(active_id, "New Chat"),
            key=f"title_input_{active_id}",
        )

        if st.button("Rename", key=f"rename_{active_id}"):
            if new_title.strip():
                update_conversation(
                    active_id,
                    title=new_title,
                )
                st.success("Conversation renamed.")
                st.rerun()
            else:
                st.warning("Title cannot be empty.")

        if st.button(
            "📦 Archive conversation",
            key=f"archive_{active_id}",
        ):
            archive_conversation(active_id, archived=True)
            st.session_state.active_conversation_id = None
            st.rerun()

        if st.button(
            "🗑️ Delete conversation",
            key=f"delete_{active_id}",
        ):
            delete_conversation(active_id)
            st.session_state.active_conversation_id = None
            st.session_state.last_sources = []
            st.session_state.last_sources_message_id = None
            st.rerun()

    st.divider()

    # =====================================================
    # SIDEBAR - SETTINGS
    # =====================================================

    st.subheader("⚙️ Settings")

    current_settings = service.refresh_settings()

    with st.form("settings_form"):

        model_name = st.text_input(
            "Ollama model",
            value=current_settings["model_name"],
        )

        temperature = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=2.0,
            value=float(current_settings["temperature"]),
            step=0.1,
        )

        max_tokens = st.number_input(
            "Maximum tokens",
            min_value=128,
            max_value=8192,
            value=int(current_settings["max_tokens"]),
            step=128,
        )

        memory_enabled = st.checkbox(
            "Enable long-term memory",
            value=bool(current_settings["memory_enabled"]),
        )

        cross_chat_context_enabled = st.checkbox(
            "Enable cross-chat context",
            value=bool(current_settings["cross_chat_context_enabled"]),
            help=(
                "Allow the chatbot to retrieve relevant messages from "
                "previous conversations."
            ),
        )

        knowledge_enabled = st.checkbox(
            "Enable Knowledge Base (RAG)",
            value=bool(current_settings["knowledge_enabled"]),
        )

        top_k = st.number_input(
            "RAG top-k",
            min_value=1,
            max_value=20,
            value=int(current_settings["top_k"]),
        )

        settings_submitted = st.form_submit_button(
            "Save settings",
            use_container_width=True,
        )

    if settings_submitted:

        if not model_name.strip():
            st.error("Model name cannot be empty.")

        else:
            set_setting("model_name", model_name.strip())
            set_setting("temperature", float(temperature))
            set_setting("max_tokens", int(max_tokens))
            set_setting("memory_enabled", bool(memory_enabled))
            set_setting(
                "cross_chat_context_enabled",
                bool(cross_chat_context_enabled),
            )
            set_setting("knowledge_enabled", bool(knowledge_enabled))
            set_setting("top_k", int(top_k))

            service.close()
            del st.session_state.chat_service

            st.success("Settings saved.")
            st.rerun()

    st.divider()

    # =====================================================
    # SIDEBAR - LONG-TERM MEMORY
    # =====================================================

    st.subheader("🧠 Long-term Memory")

    memories = list_memories(limit=100)

    st.caption(f"Stored memories: {len(memories)}")

    with st.expander("Manage memories", expanded=False):

        if not memories:
            st.info("No memories stored yet.")

        for memory in memories:

            memory_id = memory["memory_id"]

            with st.container(border=True):

                st.markdown(
                    f"**Memory #{memory_id} — "
                    f"{memory['memory_type']}**"
                )

                with st.form(f"memory_form_{memory_id}"):

                    edited_content = st.text_area(
                        "Content",
                        value=memory["content"],
                        key=f"memory_content_{memory_id}",
                    )

                    edited_importance = st.slider(
                        "Importance",
                        min_value=0.0,
                        max_value=1.0,
                        value=float(memory["importance"]),
                        step=0.05,
                        key=f"memory_importance_{memory_id}",
                    )

                    save_memory = st.form_submit_button(
                        "Save changes"
                    )

                if save_memory:

                    update_memory(
                        memory_id,
                        content=edited_content,
                        importance=edited_importance,
                    )

                    st.success("Memory updated.")
                    st.rerun()

                if st.button(
                    "Delete memory",
                    key=f"delete_memory_{memory_id}",
                ):

                    delete_memory(memory_id)
                    st.rerun()

    # =====================================================
    # SIDEBAR - LEARNING SUGGESTIONS
    # =====================================================

    st.divider()

    st.subheader("🎓 Learning Suggestions")

    suggestions = engine.get_pending_learning_suggestions()

    st.caption(f"Pending suggestions: {len(suggestions)}")

    if not suggestions:
        st.info("No pending learning suggestions.")

    for suggestion in suggestions:

        suggestion_id = suggestion["suggestion_id"]

        with st.container(border=True):

            st.markdown(
                f"**{suggestion['memory_type']}**"
            )

            st.write(suggestion["content"])

            st.caption(
                f"Importance: {suggestion['importance']:.2f}"
            )

            col1, col2 = st.columns(2)

            with col1:

                if st.button(
                    "✅ Confirm",
                    key=f"confirm_{suggestion_id}",
                    use_container_width=True,
                ):

                    memory_id = engine.confirm_learning(
                        suggestion_id
                    )

                    if memory_id is not None:
                        st.success("Memory saved.")

                    st.rerun()

            with col2:

                if st.button(
                    "❌ Reject",
                    key=f"reject_{suggestion_id}",
                    use_container_width=True,
                ):

                    engine.reject_learning(suggestion_id)
                    st.rerun()


# =========================================================
# MAIN CHAT AREA
# =========================================================

active_id = st.session_state.active_conversation_id

history = engine.get_history(
    active_id,
    limit=100,
)


# =========================================================
# DISPLAY CHAT HISTORY
# =========================================================

for message in history:

    role = message["role"]

    if role not in {"user", "assistant"}:
        continue

    with st.chat_message(role):

        st.markdown(message["content"])

        if (
            role == "assistant"
            and message["message_id"]
            == st.session_state.last_sources_message_id
            and st.session_state.last_sources
        ):

            with st.expander("📚 Retrieved Sources"):

                for source in st.session_state.last_sources:

                    st.markdown(
                        f"**{source['source_title']}**"
                    )

                    if source.get("file_name"):
                        st.caption(
                            f"File: {source['file_name']}"
                        )

                    if source.get("similarity") is not None:
                        st.caption(
                            f"Similarity: "
                            f"{source['similarity']:.4f}"
                        )

                    st.caption(
                        f"Chunks: {source['chunk_ids']}"
                    )


# =========================================================
# CHAT CONTROLS
# =========================================================

st.divider()

response_mode = st.radio(
    "Response mode",
    options=["Streaming", "Show sources"],
    horizontal=True,
    help=(
        "Streaming displays the response progressively. "
        "Show sources displays the response with retrieved "
        "Knowledge Base references."
    ),
)

prompt = st.chat_input("Ask your question...")


# =========================================================
# SEND MESSAGE
# =========================================================

if prompt:

    with st.chat_message("user"):
        st.markdown(prompt)

    try:

        with st.chat_message("assistant"):

            if response_mode == "Streaming":

                response = st.write_stream(
                    engine.send_message_stream(
                        conversation_id=active_id,
                        content=prompt,
                        temperature=float(temperature)
                        if "temperature" in locals()
                        else float(service.settings["temperature"]),
                        max_tokens=int(service.settings["max_tokens"]),
                    )
                )

                st.session_state.last_sources = []
                st.session_state.last_sources_message_id = None

            else:

                with st.spinner("Thinking..."):

                    result = engine.send_message_with_sources(
                        conversation_id=active_id,
                        content=prompt,
                        temperature=float(service.settings["temperature"]),
                        max_tokens=int(service.settings["max_tokens"]),
                    )

                response = result["response"]

                st.markdown(response)

                sources = result["sources"]

                st.session_state.last_sources = sources

                if sources:

                    with st.expander("📚 Retrieved Sources"):

                        for source in sources:

                            st.markdown(
                                f"**{source['source_title']}**"
                            )

                            if source.get("file_name"):
                                st.caption(
                                    f"File: {source['file_name']}"
                                )

                            if source.get("similarity") is not None:
                                st.caption(
                                    f"Similarity: "
                                    f"{source['similarity']:.4f}"
                                )

                            st.caption(
                                f"Chunks: {source['chunk_ids']}"
                            )

                else:
                    st.info(
                        "No Knowledge Base sources were retrieved."
                    )

        # Refresh history to identify the saved assistant message.
        updated_history = engine.get_history(
            active_id,
            limit=100,
        )

        assistant_messages = [
            message
            for message in updated_history
            if message["role"] == "assistant"
        ]

        if assistant_messages and response_mode == "Show sources":
            st.session_state.last_sources_message_id = (
                assistant_messages[-1]["message_id"]
            )

        # Automatically title the first conversation message.
        conversation = next(
            (
                item
                for item in list_conversations()
                if item["conversation_id"] == active_id
            ),
            None,
        )

        if (
            conversation
            and conversation["title"] == "New Chat"
        ):
            update_conversation(
                active_id,
                title=prompt[:50].strip(),
            )

        st.rerun()

    except (
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
    ) as error:

        st.error(f"Message processing failed: {error}")
