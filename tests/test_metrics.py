"""Metric arithmetic and the CLI."""
from __future__ import annotations

import pytest

from batching.cli import main
from batching.metrics import compute_metrics, percentile
from batching.schedulers import ContinuousBatcher, StaticBatcher
from batching.workload import WorkloadConfig, generate


def test_percentile() -> None:
    assert percentile([5, 1, 4, 2, 3], 50) == 3
    assert percentile([5, 1, 4, 2, 3], 99) == 5
    assert percentile([], 99) == 0.0


def test_utilization_bounds() -> None:
    requests = generate(WorkloadConfig(n=32, seed=5))
    static = compute_metrics(StaticBatcher(batch_size=8).run(requests))
    continuous = compute_metrics(ContinuousBatcher(batch_size=8).run(requests))
    assert 0 < static.utilization < 1
    assert continuous.utilization == pytest.approx(1.0)
    assert static.requests == continuous.requests == 32
    assert static.itl_mean_ms > 0 and continuous.ttft_p50_ms <= continuous.ttft_p99_ms


def test_cli_run_and_timeline(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--n", "24", "--arrival-rate", "3/s", "--chunk-sweep"]) == 0
    out = capsys.readouterr().out
    assert "continuous+chunked(512)" in out and "chunked prefill sweep" in out
    assert main(["run", "--timeline"]) == 0
    out = capsys.readouterr().out
    assert "12 wasted slot(s)" in out and "0 wasted slot(s)" in out
