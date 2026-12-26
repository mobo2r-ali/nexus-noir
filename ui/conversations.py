import streamlit as st

from database.repositories.conversation_repo import (
    archive_conversation,
    count_conversations,
    delete_conversation,
    list_conversations,
    update_conversation,
)


def open_conversation(conversation_id):
    st.session_state.active_conversation_id = conversation_id
    st.session_state.active_page = "Dashboard"

def render():
    st.title("Conversations")
    archived = st.radio("View", ["Active", "Archived"], horizontal=True, label_visibility="collapsed") == "Archived"
    total = count_conversations(archived)
    if not total:
        st.info("No archived conversations." if archived else "Start a new chat from the sidebar.")
        return

    pages = (total + 19) // 20
    page = st.number_input("Page", 1, pages, key=f"page_{archived}_{pages}") if pages > 1 else 1
    st.caption(f"{total} conversations · Page {page} of {pages}")
    for chat in list_conversations(archived_only=archived, limit=20, offset=(page-1)*20):
        chat_id = chat["conversation_id"]
        title = chat["title"] or "New Chat"
        with st.container(border=True):
            label, action = st.columns([4, 1])
            label.markdown("**" + title + "**")
            label.caption(chat["updated_at"] + " UTC")
            if archived:
                if action.button("Restore", width="stretch", key=f"restore_{chat_id}"):
                    archive_conversation(chat_id, archived=False)
                    st.rerun()
            else:
                action.button("Open", width="stretch", key=f"open_{chat_id}", on_click=open_conversation, args=(chat_id,))
            with st.expander("Manage conversation"):
                new_title = st.text_input("Title", value=title, key=f"title_{chat_id}")
                rename, archive, remove = st.columns(3)
                if rename.button("Rename", key=f"rename_{chat_id}", disabled=not new_title.strip()):
                    update_conversation(chat_id, title=new_title.strip())
                    st.rerun()
                if not archived and archive.button("Archive", key=f"archive_{chat_id}"):
                    archive_conversation(chat_id)
                    st.rerun()
                with remove.popover("Delete"):
                    st.write("Permanently delete this conversation and its pending suggestions?")
                    if st.button("Confirm delete", key=f"delete_{chat_id}"):
                        delete_conversation(chat_id)
                        st.rerun()
