
from sqlite3 import Connection

from database.connection import database_connection
from database.schema import (
    CREATE_EMBEDDING_INDEXES,
    CREATE_EMBEDDING_TABLE,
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

        return get_database_version(connection)
