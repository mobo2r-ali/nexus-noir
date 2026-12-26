
from database.connection import database_connection


def add_generation_metric(
    model_name: str,
    prompt_chars: int,
    output_chars: int,
    output_tokens: int,
    eval_duration_ns: int,
    total_duration_ns: int,
    wall_duration_ns: int = 0,
    done_reason: str | None = None,
    db_path=None,
) -> int:
    """Save performance metrics for a completed generation."""

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name cannot be empty.")

    values = {
        "prompt_chars": prompt_chars,
        "output_chars": output_chars,
        "output_tokens": output_tokens,
        "eval_duration_ns": eval_duration_ns,
        "total_duration_ns": total_duration_ns,
        "wall_duration_ns": wall_duration_ns,
    }

    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
        if value < 0:
            raise ValueError(f"{name} cannot be negative.")

    if done_reason is not None:
        if not isinstance(done_reason, str):
            raise TypeError("done_reason must be a string or None.")
        done_reason = done_reason.strip() or None
    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO generation_metrics (
                model_name,
                prompt_chars,
                output_chars,
                output_tokens,
                eval_duration_ns,
                total_duration_ns,
                wall_duration_ns,
                done_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                model_name.strip(),
                prompt_chars,
                output_chars,
                output_tokens,
                eval_duration_ns,
                total_duration_ns,
                wall_duration_ns,
                done_reason,
            ),
        )

        return cursor.lastrowid


def get_recent_generation_metrics(
    model_name: str,
    limit: int = 20,
    db_path=None,
) -> list[dict]:
    """Retrieve recent generation metrics for a model."""

    if not model_name.strip():
        raise ValueError("Model name cannot be empty.")

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM generation_metrics
            WHERE model_name = ?
            ORDER BY metric_id DESC
            LIMIT ?
            """,
            (model_name.strip(), limit),
        ).fetchall()

        return [dict(row) for row in rows]


def get_generation_performance(
    model_name: str,
    limit: int = 20,
    db_path=None,
) -> dict:
    """Calculate average generation performance for a model."""

    metrics = get_recent_generation_metrics(
        model_name=model_name,
        limit=limit,
        db_path=db_path,
    )

    valid_metrics = [
        item for item in metrics
        if item["eval_duration_ns"] > 0
    ]

    wall_metrics = [
        item for item in valid_metrics
        if item["wall_duration_ns"] > 0
    ]

    completed_metrics = [
        item for item in wall_metrics
        if item["done_reason"] == "stop"
        and item["output_tokens"] > 0
    ]

    completed_tokens = sorted(
        item["output_tokens"] for item in completed_metrics
    )

    median_wall_output_tokens = (
        float(completed_tokens[len(completed_tokens) // 2])
        if completed_tokens
        else 0.0
    )

    total_tokens = sum(
        item["output_tokens"] for item in valid_metrics
    )
    total_eval_seconds = sum(
        item["eval_duration_ns"] for item in valid_metrics
    ) / 1_000_000_000

    total_duration = sum(
        item["total_duration_ns"] for item in valid_metrics
    ) / 1_000_000_000

    wall_seconds = sum(
        item["wall_duration_ns"] for item in wall_metrics
    ) / 1_000_000_000

    completed_wall_tokens = sum(
        item["output_tokens"] for item in completed_metrics
    )
    completed_wall_seconds = sum(
        item["wall_duration_ns"] for item in completed_metrics
    ) / 1_000_000_000

    return {
        "sample_count": len(valid_metrics),
        "wall_sample_count": len(wall_metrics),
        "avg_output_tokens": (
            total_tokens / len(valid_metrics)
            if valid_metrics else 0.0
        ),
        "median_wall_output_tokens": median_wall_output_tokens,
        "avg_tokens_per_second": (
            total_tokens / total_eval_seconds
            if total_eval_seconds > 0 else 0.0
        ),
        "avg_total_duration_seconds": (
            total_duration / len(valid_metrics)
            if valid_metrics else 0.0
        ),
        "avg_chars_per_token": (
            sum(item["output_chars"] for item in valid_metrics)
            / total_tokens
            if total_tokens > 0 else 0.0
        ),
        "avg_wall_duration_seconds": (
            wall_seconds / len(wall_metrics)
            if wall_metrics else 0.0
        ),
        "avg_wall_output_tokens": (
            completed_wall_tokens / len(completed_metrics)
            if completed_metrics else 0.0
        ),
        "avg_wall_tokens_per_second": (
            completed_wall_tokens / completed_wall_seconds
            if completed_wall_seconds > 0 else 0.0
        ),
        "avg_wall_chars_per_token": (
            sum(item["output_chars"] for item in completed_metrics)
            / completed_wall_tokens
            if completed_wall_tokens > 0 else 0.0
        ),
    }
