import json
import sqlite3
import time
from datetime import UTC, datetime
from html import escape

import streamlit as st

from core.ollama_client import OllamaError
from database.repositories.conversation_repo import (
    get_conversation,
    update_conversation,
)
from database.repositories.generation_metrics_repo import get_generation_performance
from database.repositories.memory_repo import count_memories
from database.repositories.message_repo import count_messages
from ui.eta import estimate_remaining_time


def format_message_time(created_at: str) -> str:
    """Format a database timestamp for chat display."""

    try:
        message_time = datetime.fromisoformat(created_at)
        if message_time.tzinfo is None:
            message_time = message_time.replace(tzinfo=UTC)
        return message_time.astimezone().strftime("%b %d, %Y · %H:%M")
    except (TypeError, ValueError):
        return "Time unavailable"

def render_chat_message(content: str) -> None:
    st.markdown(content)


def render_eta(
    remaining_seconds: float | None,
    status: str = "Generating response...",
) -> None:
    """Render the estimated remaining generation time."""

    if status == "Response ready":
        eta_text = ""
    elif remaining_seconds is None:
        if status.startswith("Longer than usual"):
            eta_text = "No reliable estimate"
        else:
            eta_text = "Estimating..."
    elif remaining_seconds <= 0:
        eta_text = ""
    else:
        eta_text = f"~{max(1, round(remaining_seconds))} sec remaining"

    st.markdown(
        f"""
        <div style="
            display:flex;
            align-items:center;
            justify-content:space-between;
            padding:10px 14px;
            background:#161719;
            border:1px solid #303134;
            border-radius:10px;
            color:#dadce0;
            font-family:sans-serif;
            font-size:13px;
        ">
            <span>● NEXUS AI · {status}</span>
            <span style="
                font-weight:700;
                font-variant-numeric:tabular-nums;
            ">{eta_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_copy_button(content: str) -> None:
    safe_content = json.dumps(
        content,
        ensure_ascii=False,
    ).replace("<", "\\u003c")

    html = f"""
    <style>html, body {{ margin:0; overflow:hidden; }}</style>
    <div style="
        display:flex;
        justify-content:flex-end;
        align-items:center;
        height:40px;
    ">
        <button id="copy-btn" aria-label="Copy message" title="Copy message" style="
            width:40px;
            height:40px;
            display:flex;
            align-items:center;
            justify-content:center;
            background:transparent;
            border:1px solid transparent;
            border-radius:8px;
            color:#a5ad9b;
            cursor:pointer;
        ">
            <svg width="17" height="17" viewBox="0 0 24 24"
                 fill="none" stroke="currentColor"
                 stroke-width="1.8">
                <rect x="8" y="8" width="13" height="13" rx="2"/>
                <path
                    d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3"
                />
            </svg>
        </button>
    </div>

    <script>
    const message = {safe_content};
    const button = document.getElementById("copy-btn");

    button.addEventListener("click", async () => {{
        try {{
            try {{
                await navigator.clipboard.writeText(message);
            }} catch (error) {{
                const area = document.createElement("textarea");
                area.value = message;
                area.style.position = "fixed";
                area.style.opacity = "0";
                document.body.appendChild(area);
                area.select();

                const copied = document.execCommand("copy");
                area.remove();

                if (!copied) throw new Error("Copy failed");
            }}

            button.innerHTML = "✓";
            button.style.color = "#dadce0";
            button.title = "Copied!";
        }} catch (error) {{
            button.title = "Copy failed";
        }}
    }});
    </script>
    """

    st.iframe(
        html,
        height=40,
        alt="Copy message",
    )

def render_sources(sources):
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            for source in sources:
                st.write(source["source_title"])
                if source.get("file_name"):
                    st.caption(source["file_name"])
                st.caption(f"Chunks: {source['chunk_ids']}")
                if source.get("similarity") is not None:
                    st.caption(f"Similarity: {source['similarity']:.4f}")

@st.fragment(run_every=30)
def connection_status(model):
    try:
        model.check_connection()
    except OllamaError:
        st.warning("Ollama is offline. Check the local service and retry.")
    else:
        st.caption(f"{model.model}")

def toggle_studio():
    st.session_state.studio_open = not st.session_state.get("studio_open", False)


def render(service, knowledge_manager, active_id, navigate, new_chat):
    engine = service.chat_engine
    conversation = get_conversation(active_id)
    with st.container(horizontal=True, vertical_alignment="center", key="noir_bar", wrap=False):
        st.html('<span class="noir-logo">Nexus</span>')
        connection_status(service.client)
        st.button("", icon=":material/add:", help="New chat", on_click=new_chat, key="quick_new")
        st.button("", icon=":material/tune:", help="Studio", on_click=toggle_studio, key="studio_toggle")

    presets = {"Precise": 0.2, "Balanced": float(service.settings["temperature"]), "Creative": 1.0}
    if st.session_state.get("studio_open", False):
        with st.container(key="noir_studio"):
            with st.container(horizontal=True, vertical_alignment="center"):
                st.subheader("Studio")
                st.button("", icon=":material/close:", help="Close studio", on_click=toggle_studio)
            st.caption("RESPONSE STYLE")
            for style in presets:
                selected = style == st.session_state.get("response_style", "Balanced")
                if st.button(style, type="primary" if selected else "secondary", width="stretch"):
                    st.session_state.response_style = style
                    st.rerun()
            st.caption("CONTEXT")
            st.button(f"{count_memories()} memories", icon=":material/layers:", width="stretch",
                      on_click=navigate, args=("Long-term Memory",))
            ready = knowledge_manager.count_sources(status="completed")
            st.button(f"{ready} documents", icon=":material/folder:", width="stretch",
                      on_click=navigate, args=("Knowledge Base",))
            modes = ["Streaming", "Show sources"]
            st.session_state.response_mode = st.radio(
                "Response mode", modes, index=modes.index(st.session_state.get("response_mode", modes[0])),
            )
            st.button("Settings", icon=":material/settings:", on_click=navigate, args=("Settings",))
    response_mode = st.session_state.get("response_mode", "Streaming")
    temperature = presets[st.session_state.get("response_style", "Balanced")]
    title_placeholder = st.empty()
    title_placeholder.html(f'<h1 class="chapter" dir="auto">{escape(conversation["title"])}</h1>')

    total = count_messages(active_id)
    limit_key = f"history_limit_{active_id}"
    limit = st.session_state.setdefault(limit_key, 100)
    if total > limit and st.button(f"Load earlier messages ({total-limit})"):
        st.session_state[limit_key] += 100
        st.rerun()
    if not total:
        st.subheader("What would you like to learn?")
        st.caption("Ask a question or add a document in Knowledge Base.")
    history = engine.get_history(
        active_id,
        limit=limit,
    )

    for message in history:

        role = message["role"]

        if role not in {"user", "assistant"}:
            continue

        with st.chat_message(role, avatar=":material/auto_awesome:" if role == "assistant" else None):

            render_chat_message(message["content"])
            message_time = format_message_time(
                message.get("created_at")
            )

            with st.container(horizontal=True, vertical_alignment="center", wrap=False):
                st.caption(message_time)
                with st.container(width=44):
                    render_copy_button(message["content"])

            if message.get("sources_json"):
                render_sources(json.loads(message["sources_json"]))

    with st.bottom, st.container(key="noir_composer"):
        prompt = st.chat_input("Ask Nexus anything…", key=f"ask_{active_id}")
        with st.container(horizontal=True, vertical_alignment="center", wrap=False):
            st.button("", icon=":material/add:", help="Knowledge Base", key="attach",
                      on_click=navigate, args=("Knowledge Base",))
            st.button("Memory" if service.settings["memory_enabled"] else "Memory off",
                      icon=":material/layers:", key="memory_link",
                      type="primary" if service.settings["memory_enabled"] else "secondary",
                      on_click=navigate, args=("Long-term Memory",))
            st.button("", key="wave", help="Response studio", on_click=toggle_studio)

    if prompt and prompt.strip():

        with st.chat_message("user"):
            render_chat_message(prompt)

        try:

            with st.chat_message("assistant", avatar=":material/auto_awesome:"):

                timer_placeholder = st.empty()

                with timer_placeholder.container():
                    render_eta(None, "Preparing response...")

                if response_mode == "Streaming":

                    performance = get_generation_performance(
                        model_name=engine.client.model,
                        db_path=engine.db_path,
                    )

                    response_parts = []
                    response_placeholder = st.empty()

                    max_tokens = int(service.settings["max_tokens"])

                    done_reason = None

                    generation_start = time.perf_counter()

                    speed_samples = []

                    smoothed_speed = 0.0

                    for event in engine.send_message_stream_with_metrics(
                        conversation_id=active_id,
                        content=prompt,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    ):

                        if event["type"] == "content":

                            response_parts.append(event["content"])
                            response = "".join(response_parts)

                            elapsed_seconds = (
                                time.perf_counter() - generation_start
                            )

                            speed_samples.append(
                                (elapsed_seconds, len(response))
                            )

                            while (
                                len(speed_samples) > 1
                                and elapsed_seconds - speed_samples[0][0] > 5
                            ):
                                speed_samples.pop(0)

                            current_speed = 0.0

                            if len(speed_samples) >= 2:
                                time_delta = (
                                    speed_samples[-1][0] - speed_samples[0][0]
                                )

                                chars_delta = (
                                    speed_samples[-1][1] - speed_samples[0][1]
                                )

                                if time_delta >= 1.0:
                                    current_speed = (
                                        chars_delta
                                        / max(
                                            performance[
                                                "avg_wall_chars_per_token"
                                            ],
                                            1,
                                        )
                                        / time_delta
                                    )

                                    if current_speed > 0:
                                        alpha = 0.25

                                        if smoothed_speed <= 0:
                                            smoothed_speed = current_speed
                                        else:
                                            smoothed_speed = (
                                                alpha * current_speed
                                                + (1 - alpha) * smoothed_speed
                                            )

                            response_placeholder.markdown(response)

                            remaining = estimate_remaining_time(
                                performance=performance,
                                generated_chars=len(response),
                                max_tokens=max_tokens,
                                current_speed=smoothed_speed,
                            )

                            with timer_placeholder.container():
                                if (
                                    remaining is None
                                    and performance["wall_sample_count"] > 0
                                ):
                                    render_eta(
                                        None,
                                        "Longer than usual · "
                                        "Still generating...",
                                    )
                                else:
                                    render_eta(remaining)

                        elif event["type"] == "complete":

                            done_reason = (
                                (event.get("metrics") or {}).get("done_reason")
                            )

                    response = "".join(response_parts)

                    with timer_placeholder.container():
                        render_eta(0, "Response ready")

                    if done_reason == "length":
                        st.warning(
                            "⚠️ The response may be incomplete "
                            "because the model reached its maximum "
                            "token limit."
                        )

                    render_sources(event.get("sources", []))
                else:

                    with st.spinner("NEXUS AI is thinking..."):

                        result = engine.send_message_with_sources(
                            conversation_id=active_id,
                            content=prompt,
                            temperature=temperature,
                            max_tokens=int(service.settings["max_tokens"]),
                        )

                    response = result["response"]

                    render_chat_message(response)

                    sources = result["sources"]

                    render_sources(sources)
                    if not sources:
                        st.caption("No matching documents.")
                    timer_placeholder.empty()
                render_copy_button(response)

            if conversation["title"] == "New Chat":
                title = " ".join(prompt.split())[:50]
                update_conversation(active_id, title=title)
                title_placeholder.html(f'<h1 class="chapter" dir="auto">{escape(title)}</h1>')
        except (OllamaError, OSError, RuntimeError, ValueError, sqlite3.Error) as error:
            timer_placeholder.empty()
            st.error(f"Message processing failed: {error}")
            st.code(prompt, language=None)
