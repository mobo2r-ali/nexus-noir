
import json

from config import MODEL_MAX_TOKENS, MODEL_TEMPERATURE, OLLAMA_MODEL
from database.connection import database_connection

DEFAULT_SETTINGS = {
    "model_name": OLLAMA_MODEL,
    "temperature": MODEL_TEMPERATURE,
    "max_tokens": MODEL_MAX_TOKENS,
    "memory_enabled": True,
    "cross_chat_context_enabled": True,
    "knowledge_enabled": True,
    "top_k": 5,
}


def get_setting(
    key: str,
    default=None,
    db_path=None,
):
    """Retrieve a setting and deserialize its value."""

    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT setting_value
            FROM app_settings
            WHERE setting_key = ?
            """,
            (key,),
        ).fetchone()

        if row is None:
            return default

        return json.loads(row["setting_value"])


def set_setting(
    key: str,
    value,
    db_path=None,
) -> None:
    """Insert or update a setting."""

    set_settings({key: value}, db_path=db_path)


def set_settings(values: dict, db_path=None) -> None:
    """Commit a group of related settings in a single transaction."""
    if any(not key.strip() for key in values):
        raise ValueError("Setting key cannot be empty.")
    rows = [(key, json.dumps(value, ensure_ascii=False)) for key, value in values.items()]
    with database_connection(db_path) as connection:
        connection.executemany(
            """
            INSERT INTO app_settings (
                setting_key,
                setting_value,
                updated_at
            )
            VALUES (?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(setting_key)
            DO UPDATE SET
                setting_value = excluded.setting_value,
                updated_at = CURRENT_TIMESTAMP
            """,
            rows,
        )


def get_all_settings(db_path=None) -> dict:
    """Retrieve all application settings."""

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT setting_key, setting_value
            FROM app_settings
            ORDER BY setting_key
            """
        ).fetchall()

        return {
            row["setting_key"]: json.loads(
                row["setting_value"]
            )
            for row in rows
        }


def initialize_default_settings(db_path=None) -> None:
    """Insert default settings without overwriting existing values."""

    with database_connection(db_path) as connection:
        for key, value in DEFAULT_SETTINGS.items():
            connection.execute(
                """
                INSERT INTO app_settings (
                    setting_key,
                    setting_value
                )
                VALUES (?, ?)
                ON CONFLICT(setting_key) DO NOTHING
                """,
                (
                    key,
                    json.dumps(value, ensure_ascii=False),
                ),
            )


def delete_setting(
    key: str,
    db_path=None,
) -> bool:
    """Delete a setting."""

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM app_settings
            WHERE setting_key = ?
            """,
            (key,),
        )

        return cursor.rowcount > 0
