import pytest

from database.migrations import apply_migrations
from database.repositories.generation_metrics_repo import (
    add_generation_metric,
    get_generation_performance,
    get_recent_generation_metrics,
)
from ui.eta import estimate_remaining_time


def test_add_and_get_generation_metric(tmp_path):
    db_path = str(tmp_path / "metrics.db")
    apply_migrations(db_path)

    metric_id = add_generation_metric(
        model_name="qwen3.5:0.8b",
        prompt_chars=100,
        output_chars=500,
        output_tokens=120,
        eval_duration_ns=4_000_000_000,
        total_duration_ns=5_000_000_000,
        done_reason="stop",
        db_path=db_path,
    )

    metrics = get_recent_generation_metrics(
        model_name="qwen3.5:0.8b",
        db_path=db_path,
    )

    assert metric_id == 1
    assert len(metrics) == 1
    assert metrics[0]["output_tokens"] == 120
    assert metrics[0]["output_chars"] == 500
    assert metrics[0]["done_reason"] == "stop"


def test_get_generation_performance(tmp_path):
    db_path = str(tmp_path / "performance.db")
    apply_migrations(db_path)

    add_generation_metric(
        model_name="qwen3.5:0.8b",
        prompt_chars=100,
        output_chars=500,
        output_tokens=100,
        eval_duration_ns=4_000_000_000,
        total_duration_ns=5_000_000_000,
        db_path=db_path,
    )

    performance = get_generation_performance(
        model_name="qwen3.5:0.8b",
        db_path=db_path,
    )

    assert performance["sample_count"] == 1
    assert performance["avg_output_tokens"] == 100
    assert performance["avg_tokens_per_second"] == 25
    assert performance["avg_total_duration_seconds"] == 5
    assert performance["avg_chars_per_token"] == 5


def test_get_generation_performance_without_history(tmp_path):
    db_path = str(tmp_path / "empty.db")
    apply_migrations(db_path)

    performance = get_generation_performance(
        model_name="qwen3.5:0.8b",
        db_path=db_path,
    )

    assert performance["sample_count"] == 0
    assert performance["avg_output_tokens"] == 0
    assert performance["avg_tokens_per_second"] == 0
    assert performance["avg_chars_per_token"] == 0


def test_add_generation_metric_rejects_negative_values(tmp_path):
    db_path = str(tmp_path / "invalid.db")
    apply_migrations(db_path)

    with pytest.raises(ValueError):
        add_generation_metric(
            model_name="qwen3.5:0.8b",
            prompt_chars=100,
            output_chars=-1,
            output_tokens=10,
            eval_duration_ns=1_000_000_000,
            total_duration_ns=2_000_000_000,
            db_path=db_path,
        )


def test_add_generation_metric_rejects_invalid_model(tmp_path):
    db_path = str(tmp_path / "invalid_model.db")
    apply_migrations(db_path)

    with pytest.raises(ValueError):
        add_generation_metric(
            model_name=" ",
            prompt_chars=100,
            output_chars=500,
            output_tokens=100,
            eval_duration_ns=1_000_000_000,
            total_duration_ns=2_000_000_000,
            db_path=db_path,
        )


def test_estimate_remaining_time():
    performance = {
        "wall_sample_count": 5,
        "avg_wall_output_tokens": 100,
        "avg_wall_tokens_per_second": 5,
        "avg_wall_chars_per_token": 5,
        "median_wall_output_tokens": 100,
    }

    remaining = estimate_remaining_time(
        performance=performance,
        generated_chars=250,
        max_tokens=2048,
    )

    assert remaining == pytest.approx(10)


def test_estimate_remaining_time_without_history():
    performance = {
        "wall_sample_count": 0,
        "avg_wall_output_tokens": 0,
        "avg_wall_tokens_per_second": 0,
        "avg_wall_chars_per_token": 0,
    }

    assert estimate_remaining_time(performance) is None


def test_estimate_remaining_time_exceeds_average_output():
    performance = {
        "wall_sample_count": 5,
        "avg_wall_output_tokens": 100,
        "avg_wall_tokens_per_second": 5,
        "avg_wall_chars_per_token": 5,
        "median_wall_output_tokens": 100,
    }

    remaining = estimate_remaining_time(
        performance=performance,
        generated_chars=600,
        max_tokens=2048,
    )

    assert remaining is None


def test_add_generation_metric_with_length_done_reason(tmp_path):
    db_path = str(tmp_path / "length.db")
    apply_migrations(db_path)

    add_generation_metric(
        model_name="qwen3.5:0.8b",
        prompt_chars=100,
        output_chars=500,
        output_tokens=100,
        eval_duration_ns=4_000_000_000,
        total_duration_ns=5_000_000_000,
        done_reason="length",
        db_path=db_path,
    )

    metrics = get_recent_generation_metrics(
        model_name="qwen3.5:0.8b",
        db_path=db_path,
    )

    assert metrics[0]["done_reason"] == "length"


def test_add_generation_metric_rejects_invalid_done_reason(tmp_path):
    db_path = str(tmp_path / "invalid_reason.db")
    apply_migrations(db_path)

    with pytest.raises(TypeError):
        add_generation_metric(
            model_name="qwen3.5:0.8b",
            prompt_chars=100,
            output_chars=500,
            output_tokens=100,
            eval_duration_ns=4_000_000_000,
            total_duration_ns=5_000_000_000,
            done_reason=123,
            db_path=db_path,
        )
