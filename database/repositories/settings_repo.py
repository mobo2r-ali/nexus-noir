
import json

from database.connection import database_connection

DEFAULT_SETTINGS = {
    "model_name": "qwen3.5:0.8b",
    "temperature": 0.7,
    "max_tokens": 2048,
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

    if not key.strip():
        raise ValueError("Setting key cannot be empty.")

    serialized_value = json.dumps(
        value,
        ensure_ascii=False,
    )

    with database_connection(db_path) as connection:
        connection.execute(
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
            (key, serialized_value),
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
