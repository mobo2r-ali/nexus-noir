def estimate_remaining_time(
    performance: dict,
    generated_chars: int = 0,
    max_tokens: int = 2048,
    current_speed: float = 0.0,
) -> float | None:
    """Estimate remaining time using historical and live performance."""

    sample_count = performance["wall_sample_count"]
    tokens_per_second = performance["avg_wall_tokens_per_second"]
    chars_per_token = performance["avg_wall_chars_per_token"]
    expected_tokens = performance.get("median_wall_output_tokens", 0)

    if (
        sample_count < 1
        or tokens_per_second <= 0
        or chars_per_token <= 0
        or expected_tokens <= 0
    ):
        return None

    expected_tokens = min(expected_tokens, max_tokens)
    generated_tokens = generated_chars / chars_per_token

    if generated_tokens >= expected_tokens:
        return None

    remaining_tokens = expected_tokens - generated_tokens

    effective_speed = (
        current_speed if current_speed > 0 else tokens_per_second
    )

    return remaining_tokens / effective_speed
