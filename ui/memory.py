import streamlit as st

from database.repositories.memory_repo import (
    count_memories,
    delete_memory,
    list_memories,
    update_memory,
)


def render(service):
    st.title("Long-term Memory")
    st.caption(
        "View, search, edit, and manage your chatbot's stored memories."
    )

    memories = list_memories(
        limit=max(1, count_memories(db_path=service.db_path)),
        db_path=service.db_path,
    )

    if not memories:
        st.info("No memories have been stored yet.")
    else:

        total_memories = len(memories)
        memory_types = sorted({
            memory["memory_type"] for memory in memories
        })
        average_importance = sum(
            float(memory["importance"]) for memory in memories
        ) / total_memories

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Memories", total_memories)
        col2.metric("Memory Types", len(memory_types))
        col3.metric(
            "Average Importance",
            f"{average_importance:.2f}",
        )

        st.divider()

        st.markdown("### Search & Filter")

        filter_col1, filter_col2, filter_col3 = st.columns(
            [2, 1, 1]
        )

        with filter_col1:
            search_query = st.text_input(
                "Search memories",
                placeholder="Search by memory content...",
            )

        with filter_col2:
            selected_type = st.selectbox(
                "Memory Type",
                options=["All"] + memory_types,
            )

        with filter_col3:
            min_importance = st.slider(
                "Minimum Importance",
                min_value=0.0,
                max_value=1.0,
                value=0.0,
                step=0.1,
            )

        filtered_memories = []

        for memory in memories:
            if (
                selected_type != "All"
                and memory["memory_type"] != selected_type
            ):
                continue

            if float(memory["importance"]) < min_importance:
                continue

            if (
                search_query.strip()
                and search_query.lower() not in memory["content"].lower()
            ):
                continue

            filtered_memories.append(memory)

        st.caption(
            f"Showing {len(filtered_memories)} of {total_memories} memories"
        )

        st.divider()

        if not filtered_memories:
            st.info("No memories match your filters.")

        for memory in filtered_memories:
            memory_id = memory["memory_id"]
            importance = float(memory["importance"])

            with st.container(border=True):
                header_col1, header_col2 = st.columns([4, 1])

                with header_col1:
                    st.markdown(
                        f"**Memory #{memory_id}** · "
                        f"`{memory['memory_type']}`"
                    )

                with header_col2:
                    st.caption(f"Importance: {importance:.2f}")

                st.write(memory["content"])
                st.progress(importance)

                source_id = memory.get("source_conversation_id")

                if source_id:
                    st.caption(f"Source conversation: {source_id}")

                with st.expander("✏️ Edit Memory"), st.form(
                    key=f"edit_memory_form_{memory_id}"
                ):
                    edited_content = st.text_area(
                        "Content",
                        value=memory["content"],
                        key=f"edit_content_{memory_id}",
                    )

                    edited_type = st.text_input(
                        "Memory Type",
                        value=memory["memory_type"],
                        key=f"edit_type_{memory_id}",
                    )

                    edited_importance = st.slider(
                        "Importance",
                        min_value=0.0,
                        max_value=1.0,
                        value=importance,
                        step=0.05,
                        key=f"edit_importance_{memory_id}",
                    )

                    submitted = st.form_submit_button(
                        "💾 Save Changes",
                        width="stretch",
                    )

                    if submitted:
                        if not edited_content.strip():
                            st.error("Memory content cannot be empty.")
                        elif not edited_type.strip():
                            st.error("Memory type cannot be empty.")
                        else:
                            success = update_memory(
                                memory_id=memory_id,
                                content=edited_content.strip(),
                                memory_type=edited_type.strip(),
                                importance=edited_importance,
                                db_path=service.db_path,
                            )

                            if success:
                                st.success("Memory updated successfully!")
                                st.rerun()
                            else:
                                st.error("Could not update this memory.")

                with st.expander("🗑️ Delete Memory"):
                    confirmed = st.checkbox(
                        "I confirm that I want to delete this memory.",
                        key=f"confirm_delete_{memory_id}",
                    )

                    if st.button(
                        "Delete Memory",
                        key=f"delete_memory_{memory_id}",
                        disabled=not confirmed,
                    ):
                        success = delete_memory(
                            memory_id,
                            db_path=service.db_path,
                        )

                        if success:
                            st.success("Memory deleted successfully!")
                            st.rerun()
                        else:
                            st.error("Could not delete this memory.")
