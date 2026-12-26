
from sqlite3 import Connection

from database.connection import database_connection
from database.schema import (
    CREATE_EMBEDDING_INDEXES,
    CREATE_EMBEDDING_TABLE,
    CREATE_GENERATION_METRICS_TABLE,
    CREATE_INDEXES,
    CREATE_TABLES,
    SCHEMA_VERSION,
)


def get_database_version(connection: Connection) -> int:
    """Return the currently applied database version."""

    result = connection.execute(
        """
        SELECT version
        FROM schema_migrations
        ORDER BY version DESC
        LIMIT 1
        """
    ).fetchone()

    return result["version"] if result else 0


def initialize_migration_table(connection: Connection) -> None:
    """Create the migration tracking table if needed."""

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def apply_migrations(db_path=None) -> int:
    """Apply pending database migrations safely."""

    with database_connection(db_path) as connection:

        connection.execute("BEGIN IMMEDIATE")
        initialize_migration_table(connection)

        current_version = get_database_version(connection)

        if current_version > SCHEMA_VERSION:
            raise RuntimeError(
                "Database version is newer than the application version."
            )

        if current_version < 1:
            for statement in CREATE_TABLES:
                connection.execute(statement)

            for statement in CREATE_INDEXES:
                connection.execute(statement)

            connection.execute(
                """
                INSERT INTO schema_migrations (version)
                VALUES (1)
                """
            )

            current_version = 1

        if current_version < 2:
            connection.execute(CREATE_EMBEDDING_TABLE)

            for statement in CREATE_EMBEDDING_INDEXES:
                connection.execute(statement)

            connection.execute(
                """
                INSERT INTO schema_migrations (version)
                VALUES (2)
                """
            )

        if current_version < 3:
            connection.execute(CREATE_GENERATION_METRICS_TABLE)

            connection.execute(
                """
                INSERT INTO schema_migrations (version)
                VALUES (3)
                """
            )

        if current_version < 4:
            connection.execute(
                """
                ALTER TABLE generation_metrics
                ADD COLUMN wall_duration_ns INTEGER NOT NULL DEFAULT 0
                CHECK (wall_duration_ns >= 0)
                """
            )

            connection.execute(
                """
                INSERT INTO schema_migrations (version)
                VALUES (4)
                """
            )

        if current_version < 5:
            connection.execute(
                """
                ALTER TABLE generation_metrics
                ADD COLUMN done_reason TEXT
                """
            )

            connection.execute(
                """
                INSERT INTO schema_migrations (version)
                VALUES (5)
                """
            )
        if current_version < 6:
            connection.execute("ALTER TABLE messages ADD COLUMN sources_json TEXT")
            connection.execute("""
                CREATE TABLE pending_suggestions (
                    suggestion_id TEXT PRIMARY KEY,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL,
                    source_conversation_id INTEGER REFERENCES conversations(conversation_id)
                        ON DELETE CASCADE
                )
            """)
            connection.execute("INSERT INTO schema_migrations (version) VALUES (6)")

        if current_version < 7:
            connection.execute(
                'CREATE INDEX IF NOT EXISTS idx_messages_recent '
                'ON messages(conversation_id, message_id)'
            )
            connection.execute('INSERT INTO schema_migrations (version) VALUES (7)')

        return get_database_version(connection)
