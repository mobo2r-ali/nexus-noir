
SCHEMA_VERSION = 7

CREATE_TABLES = [
    """
    CREATE TABLE IF NOT EXISTS conversations (
        conversation_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL DEFAULT 'New Chat',
        model_name TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        is_archived INTEGER NOT NULL DEFAULT 0
            CHECK (is_archived IN (0, 1))
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS messages (
        message_id INTEGER PRIMARY KEY AUTOINCREMENT,
        conversation_id INTEGER NOT NULL,
        role TEXT NOT NULL
            CHECK (role IN ('user', 'assistant', 'system')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        token_count INTEGER,
        FOREIGN KEY (conversation_id)
            REFERENCES conversations(conversation_id)
            ON DELETE CASCADE
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS app_settings (
        setting_key TEXT PRIMARY KEY,
        setting_value TEXT NOT NULL,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS knowledge_sources (
        source_id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        file_name TEXT,
        file_type TEXT,
        file_path TEXT,
        source_type TEXT NOT NULL
            CHECK (source_type IN ('file', 'conversation', 'manual', 'web')),
        category TEXT,
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS knowledge_chunks (
        chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_id INTEGER NOT NULL,
        chunk_index INTEGER NOT NULL,
        content TEXT NOT NULL,
        token_count INTEGER,
        embedding_id TEXT,
        metadata TEXT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (source_id)
            REFERENCES knowledge_sources(source_id)
            ON DELETE CASCADE,
        UNIQUE (source_id, chunk_index)
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS memories (
        memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
        memory_type TEXT NOT NULL,
        content TEXT NOT NULL,
        importance REAL NOT NULL DEFAULT 0.5
            CHECK (importance BETWEEN 0 AND 1),
        source_conversation_id INTEGER,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (source_conversation_id)
            REFERENCES conversations(conversation_id)
            ON DELETE SET NULL
    )
    """,

    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )
    """
]


CREATE_INDEXES = [
    """
    CREATE INDEX IF NOT EXISTS idx_messages_conversation
    ON messages(conversation_id, created_at)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_source
    ON knowledge_chunks(source_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_sources_category
    ON knowledge_sources(category)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_memories_type
    ON memories(memory_type)
    """
]


CREATE_EMBEDDING_TABLE = """
CREATE TABLE IF NOT EXISTS knowledge_embeddings (
    embedding_id INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id INTEGER NOT NULL,
    model_name TEXT NOT NULL,
    dimensions INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (chunk_id)
        REFERENCES knowledge_chunks(chunk_id)
        ON DELETE CASCADE,

    UNIQUE (chunk_id, model_name),

    CHECK (dimensions > 0)
)
"""

CREATE_GENERATION_METRICS_TABLE = """
CREATE TABLE IF NOT EXISTS generation_metrics (
    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    prompt_chars INTEGER NOT NULL,
    output_chars INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    eval_duration_ns INTEGER NOT NULL,
    total_duration_ns INTEGER NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CHECK (prompt_chars >= 0),
    CHECK (output_chars >= 0),
    CHECK (output_tokens >= 0),
    CHECK (eval_duration_ns >= 0),
    CHECK (total_duration_ns >= 0)
)
"""


CREATE_EMBEDDING_INDEXES = [
    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_embeddings_chunk
    ON knowledge_embeddings(chunk_id)
    """,

    """
    CREATE INDEX IF NOT EXISTS idx_knowledge_embeddings_model
    ON knowledge_embeddings(model_name)
    """,
]
