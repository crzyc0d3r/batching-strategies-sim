"""Workload generation: determinism, bounds, rate parsing."""
from __future__ import annotations

import random

import pytest

from batching.workload import LengthDist, WorkloadConfig, classic_example, generate, parse_rate


def test_generate_is_deterministic_and_bounded() -> None:
    cfg = WorkloadConfig(n=50, seed=3)
    first, second = generate(cfg), generate(cfg)
    assert first == second
    assert len(first) == 50
    assert [r.arrival_ms for r in first] == sorted(r.arrival_ms for r in first) and first[0].arrival_ms == 0.0
    assert all(cfg.prompt.minimum <= r.prompt_len <= cfg.prompt.maximum for r in first)
    assert all(cfg.output.minimum <= r.output_len <= cfg.output.maximum for r in first)
    assert generate(WorkloadConfig(n=50, seed=4)) != first


def test_arrival_rate_controls_spacing() -> None:
    slow = generate(WorkloadConfig(n=200, arrival_rate_per_s=1.0, seed=0))
    fast = generate(WorkloadConfig(n=200, arrival_rate_per_s=10.0, seed=0))
    assert slow[-1].arrival_ms > 5 * fast[-1].arrival_ms


def test_parse_rate() -> None:
    assert parse_rate("2/s") == 2.0
    assert parse_rate("120/min") == pytest.approx(2.0)
    assert parse_rate("3600/h") == pytest.approx(1.0)
    assert parse_rate("0.5") == 0.5
    with pytest.raises(ValueError):
        parse_rate("fast")


def test_length_distributions() -> None:
    rng = random.Random(0)
    assert LengthDist("fixed", 100).sample(rng) == 100
    assert all(10 <= LengthDist("uniform", 0, 0, 10, 20).sample(rng) <= 20 for _ in range(100))
    with pytest.raises(ValueError):
        LengthDist("weird").sample(rng)


def test_classic_example() -> None:
    requests = classic_example()
    assert [r.output_len for r in requests] == [8, 2, 4, 3, 5]
    assert all(r.arrival_ms == 0.0 for r in requests)
