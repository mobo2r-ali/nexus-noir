
import streamlit as st


def render(engine):

    st.title("Learning Suggestions")

    st.caption(
        "Review information extracted from your conversations "
        "and decide what your AI should remember."
    )

    if "learning_action_message" in st.session_state:

        message = st.session_state.pop(
            "learning_action_message"
        )

        status = st.session_state.pop(
            "learning_action_status",
            "success",
        )

        if status == "success":
            st.success(message)
        else:
            st.warning(message)

    suggestions = engine.get_pending_learning_suggestions()

    if not suggestions:

        st.info("You're all caught up. New suggestions will appear here as you chat.")
        st.markdown("### How it works")
        st.write(
            "When you mention a goal or preference, your assistant may suggest "
            "remembering it. Review each suggestion here. Only approved items "
            "go into long-term memory."
        )

    else:

        st.subheader(f"Ready for review ({len(suggestions)})")

        for suggestion in suggestions:

            suggestion_id = suggestion["suggestion_id"]
            memory_type = suggestion["memory_type"]
            content = suggestion["content"]
            importance = float(suggestion["importance"])
            conversation_id = suggestion.get(
                "source_conversation_id"
            )

            with st.container(border=True):

                header_col1, header_col2 = st.columns([3, 1])

                with header_col1:
                    st.markdown(
                        f"**{memory_type.replace('_', ' ').title()}**"
                    )

                with header_col2:
                    st.caption(
                        f"Importance: {importance:.2f}"
                    )

                st.write(content)

                st.progress(importance)

                if conversation_id is not None:
                    st.caption(
                        f"Source conversation: {conversation_id}"
                    )

                st.divider()

                approve_col, reject_col = st.columns(2)

                with approve_col:

                    if st.button(
                        "✅ Approve & Save",
                        key=f"approve_suggestion_{suggestion_id}",
                        width="stretch",
                    ):

                        memory_id = engine.confirm_learning(
                            suggestion_id
                        )

                        if memory_id is not None:
                            st.session_state.learning_action_message = (
                                f"Memory #{memory_id} saved successfully!"
                            )
                            st.session_state.learning_action_status = "success"
                        else:
                            st.session_state.learning_action_message = (
                                "This suggestion is no longer available."
                            )
                            st.session_state.learning_action_status = "warning"

                        st.rerun()

                with reject_col:

                    if st.button(
                        "❌ Reject",
                        key=f"reject_suggestion_{suggestion_id}",
                        width="stretch",
                    ):

                        success = engine.reject_learning(
                            suggestion_id
                        )

                        if success:
                            st.session_state.learning_action_message = (
                                "Learning suggestion rejected successfully!"
                            )
                            st.session_state.learning_action_status = "success"
                        else:
                            st.session_state.learning_action_message = (
                                "This suggestion is no longer available."
                            )
                            st.session_state.learning_action_status = "warning"

                        st.rerun()
