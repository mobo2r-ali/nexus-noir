

import pytest

from core.chat_engine import ChatEngine
from database.migrations import apply_migrations
from database.repositories.embedding_repo import count_embeddings
from knowledge.knowledge_manager import KnowledgeManager
from knowledge.retriever import Retriever


@pytest.mark.integration
def test_real_rag_pipeline(tmp_path):
    """Test the complete RAG pipeline with real embeddings and Ollama."""

    db_path = tmp_path / "rag_integration.db"
    apply_migrations(db_path)

    # Step 1: Create a temporary knowledge document.
    document_path = tmp_path / "python_knowledge.txt"

    document_path.write_text(
        """
        Python is a high-level programming language.

        Python was created by Guido van Rossum and was first released in 1991.

        Python supports object-oriented programming, functional programming,
        and procedural programming.

        Python is widely used in artificial intelligence, data science,
        web development, and automation.
        """,
        encoding="utf-8",
    )

    # Step 2: Ingest the document and generate real embeddings.
    knowledge_manager = KnowledgeManager(db_path=db_path)
    source_id = knowledge_manager.add_file(
        document_path,
        category="programming",
    )

    source = knowledge_manager.get_source(source_id)
    chunks = knowledge_manager.get_chunks(source_id)

    assert source["status"] == "completed"
    assert len(chunks) > 0
    assert count_embeddings(
        knowledge_manager.embedding_service.model_name,
        db_path=db_path,
    ) >= len(chunks)

    # Step 3: Create a real Retriever.
    retriever = Retriever(
        model_name=knowledge_manager.embedding_service.model_name,
        db_path=db_path,
    )

    retrieved = retriever.retrieve(
        "Who created Python?",
        top_k=3,
    )

    assert len(retrieved) > 0
    assert any(
        "Guido van Rossum" in item["content"]
        for item in retrieved
    )

    # Step 4: Connect Retriever to the real Ollama client.
    engine = ChatEngine(
        db_path=db_path,
        retriever=retriever,
    )

    try:
        conversation_id = engine.create_new_conversation(
            title="Real RAG Integration Test"
        )

        result = engine.send_message_with_sources(
            conversation_id,
            "Who created Python? Answer briefly using the knowledge base.",
            temperature=0.1,
            max_tokens=200,
        )

        assert isinstance(result, dict)
        assert "response" in result
        assert "sources" in result

        response = result["response"]
        sources = result["sources"]

        assert isinstance(response, str)
        assert response.strip()

        assert isinstance(sources, list)
        assert len(sources) == 1

        attributed_source = sources[0]

        assert attributed_source["source_id"] == source_id
        assert (
            attributed_source["source_title"]
            == retrieved[0]["source_title"]
        )
        assert attributed_source["file_name"] == retrieved[0]["file_name"]
        assert len(attributed_source["chunk_ids"]) > 0
        assert isinstance(attributed_source["similarity"], (int, float))

        print("\nSource Attribution:")
        print(sources)

        print("\nRetrieved chunks:")
        for item in retrieved:
            print(
                f"- Similarity: {item['similarity']:.3f} | "
                f"Source: {item['source_title']}"
            )

        print("\nOllama response:")
        print(response)

        # Step 5: Verify original messages were stored.
        history = engine.get_history(conversation_id)

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == (
            "Who created Python? Answer briefly using the knowledge base."
        )
        assert history[1]["role"] == "assistant"
        assert history[1]["content"] == response

    finally:
        engine.close()
