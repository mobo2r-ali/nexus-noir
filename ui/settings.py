import sqlite3

import streamlit as st

from database.repositories.settings_repo import DEFAULT_SETTINGS, set_settings


def render(service):
    st.title("Settings")
    st.caption("Configure your local AI assistant.")

    current_settings = service.settings

    st.markdown("### Model Configuration")

    with st.form("settings_form"):
        model_name = st.text_input(
            "Ollama Model",
            value=str(current_settings.get("model_name", DEFAULT_SETTINGS["model_name"])),
            help="Enter the name of an installed Ollama model.",
        )

        col1, col2 = st.columns(2)

        with col1:
            temperature = st.slider(
                "Temperature",
                min_value=0.0,
                max_value=2.0,
                value=float(current_settings.get("temperature", DEFAULT_SETTINGS["temperature"])),
                step=0.1,
                help="Higher values produce more creative responses.",
            )

        with col2:
            max_tokens = st.number_input(
                "Maximum Tokens",
                min_value=128,
                max_value=8192,
                value=int(current_settings.get("max_tokens", DEFAULT_SETTINGS["max_tokens"])),
                step=128,
            )

        st.divider()
        st.markdown("### AI Capabilities")

        memory_enabled = st.checkbox(
            "Long-term Memory",
            value=bool(current_settings.get("memory_enabled", DEFAULT_SETTINGS["memory_enabled"])),
            help="Enable persistent user memory.",
        )

        cross_chat_context_enabled = st.checkbox(
            "Cross-chat Context",
            value=bool(
                current_settings.get("cross_chat_context_enabled", DEFAULT_SETTINGS["cross_chat_context_enabled"])
            ),
            help=(
                "Allow the assistant to use context from previous "
                "conversations."
            ),
        )

        knowledge_enabled = st.checkbox(
            "Knowledge Base (RAG)",
            value=bool(current_settings.get("knowledge_enabled", DEFAULT_SETTINGS["knowledge_enabled"])),
            help="Enable document retrieval and knowledge-based answers.",
        )

        st.divider()
        st.markdown("### Retrieval Configuration")

        top_k = st.slider(
            "Retrieved Chunks",
            min_value=1,
            max_value=20,
            value=int(current_settings.get("top_k", DEFAULT_SETTINGS["top_k"])),
            help="Number of knowledge chunks retrieved for each query.",
        )

        submitted = st.form_submit_button(
            "💾 Save Settings",
            width="stretch",
        )

        if submitted:
            if not model_name.strip():
                st.error("Model name cannot be empty.")
            else:
                updated_settings = {
                    "model_name": model_name.strip(),
                    "temperature": temperature,
                    "max_tokens": int(max_tokens),
                    "memory_enabled": memory_enabled,
                    "cross_chat_context_enabled": cross_chat_context_enabled,
                    "knowledge_enabled": knowledge_enabled,
                    "top_k": top_k,
                }

                try:
                    set_settings(updated_settings, db_path=service.db_path)
                except sqlite3.Error as error:
                    st.error(f"Settings were not saved: {error}")
                    return
                service.refresh_settings()

                st.success("Settings saved and applied successfully!")
                st.rerun()
