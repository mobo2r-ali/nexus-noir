import sqlite3

import streamlit as st

from knowledge.document_loader import (
    MAX_FILE_MIB,
    MAX_PDF_PAGES,
    MAX_TEXT_CHARS,
    DocumentLoaderError,
)


def render(knowledge_manager):

    st.title("Knowledge Base")

    st.caption(
        "Upload, organize, search, and manage your knowledge documents."
    )

    total_sources = knowledge_manager.count_sources()
    completed_sources = knowledge_manager.count_sources(
        status="completed"
    )
    processing_sources = knowledge_manager.count_sources(
        status="processing"
    )
    failed_sources = knowledge_manager.count_sources(
        status="failed"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Sources", total_sources)

    with col2:
        st.metric("Completed", completed_sources)

    with col3:
        st.metric("Processing", processing_sources)

    with col4:
        st.metric("Failed", failed_sources)

    st.divider()

    st.markdown("### Upload Documents")

    with st.container(border=True):

        uploaded_file = st.file_uploader(
            "Choose a document",
            type=["txt", "pdf"],
            max_upload_size=MAX_FILE_MIB,
            help=f"PDF (up to {MAX_PDF_PAGES} pages) or UTF-8 TXT. Up to {MAX_TEXT_CHARS:,} characters.",
            key="knowledge_file_uploader",
        )

        category = st.selectbox(
            "Document category",
            options=[
                "Programming",
                "Artificial Intelligence",
                "Data Science",
                "Machine Learning",
                "Research",
                "Other",
            ],
            key="knowledge_upload_category",
        )

        if st.button(
            "➕ Add to Knowledge Base",
            width="stretch",
            disabled=uploaded_file is None,
        ):

            try:
                source_id = knowledge_manager.add_upload(
                    uploaded_file.name, uploaded_file.getvalue(), category=category,
                )

                st.success(
                    f"Document added successfully. Source ID: {source_id}"
                )

                st.rerun()

            except (
                OSError,
                ValueError,
                RuntimeError,
                DocumentLoaderError,
                sqlite3.Error,
            ) as error:
                st.error(f"Document processing failed: {error}")

    st.divider()
    st.markdown("### Document Library")

    search_query = st.text_input(
        "Search documents",
        placeholder="Search by file name or category...",
        key="knowledge_search",
    )

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        status_filter = st.selectbox(
            "Status",
            options=[
                "All",
                "completed",
                "processing",
                "failed",
                "pending",
            ],
            key="knowledge_status_filter",
        )

    with filter_col2:
        category_filter = st.selectbox(
            "Category",
            options=["All", "Programming", "Artificial Intelligence",
                     "Data Science", "Machine Learning", "Research",
                     "Other"],
            key="knowledge_category_filter",
        )

    sources = knowledge_manager.list_sources(
        status=None if status_filter == "All" else status_filter,
        category=None if category_filter == "All" else category_filter,
        limit=max(1, total_sources),
    )

    if search_query.strip():
        query = search_query.strip().casefold()

        sources = [
            source
            for source in sources
            if query in str(source.get("file_name", "")).casefold()
            or query in str(source.get("category", "")).casefold()
        ]

    st.caption(f"{len(sources)} document(s) found.")

    if not sources:
        st.info("No documents found. Upload your first document.")

    else:
        for source in sources:

            source_id = source["source_id"]
            title = source.get("title") or "Untitled Document"
            file_name = source.get("file_name") or "Unknown file"
            file_type = source.get("file_type") or "Unknown"
            category = source.get("category") or "Uncategorized"
            status = source.get("status", "unknown")
            created_at = source.get("created_at", "Unknown")

            status_icons = {
                "completed": "🟢",
                "processing": "🟡",
                "pending": "⚪",
                "failed": "🔴",
            }

            with st.container(border=True):

                col1, col2 = st.columns([4, 1])

                with col1:
                    st.markdown(f"#### 📄 {title}")
                    st.caption(file_name)

                with col2:
                    st.markdown(
                        f"**{status_icons.get(status, '⚪')} "
                        f"{status.title()}**"
                    )

                st.caption(
                    f"Category: {category}  |  "
                    f"Type: {file_type.upper()}  |  "
                    f"Added: {created_at}"
                )

                with st.expander("🔍 View Details"):
                    st.markdown("**Document Information**")

                    detail_col1, detail_col2 = st.columns(2)

                    with detail_col1:
                        st.write(f"Source ID: {source_id}")
                        st.write(f"File Name: {file_name}")
                        st.write(f"File Type: {file_type}")

                    with detail_col2:
                        st.write(f"Category: {category}")
                        st.write(f"Status: {status.title()}")
                        st.write(f"Created: {created_at}")

                    chunks = knowledge_manager.get_chunks(source_id)

                    st.divider()

                    st.markdown(
                        f"**Document Chunks ({len(chunks)})**"
                    )

                    if not chunks:
                        st.info("No chunks available for this document.")

                    else:
                        for chunk in chunks:

                            chunk_index = chunk["chunk_index"]
                            token_count = chunk.get("token_count") or 0
                            content = chunk.get("content", "")

                            with st.expander(
                                f"Chunk {chunk_index + 1} · "
                                f"{token_count} tokens"
                            ):
                                st.text(content)

                    if st.button(
                        "🗑️ Delete Document",
                        key=f"delete_source_{source_id}",
                        type="secondary",
                        width="stretch",
                    ):
                        st.session_state[
                            f"confirm_delete_source_{source_id}"
                        ] = True

                    if st.session_state.get(
                        f"confirm_delete_source_{source_id}",
                        False,
                    ):
                        st.warning(
                            f"Are you sure you want to delete '{title}'? "
                            "This action cannot be undone."
                        )

                        confirm_col1, confirm_col2 = st.columns(2)

                        with confirm_col1:
                            if st.button(
                                "Confirm Delete",
                                key=f"confirm_source_{source_id}",
                                type="primary",
                                width="stretch",
                            ):
                                try:
                                    knowledge_manager.delete_source(source_id)
                                except (OSError, sqlite3.Error) as error:
                                    st.error(f"Could not delete document: {error}")
                                    return

                                del st.session_state[
                                    f"confirm_delete_source_{source_id}"
                                ]

                                st.success("Document deleted successfully.")
                                st.rerun()

                        with confirm_col2:
                            if st.button(
                                "Cancel",
                                key=f"cancel_source_{source_id}",
                                width="stretch",
                            ):
                                del st.session_state[
                                    f"confirm_delete_source_{source_id}"
                                ]
                                st.rerun()
