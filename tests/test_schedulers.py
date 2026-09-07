"""Scheduler behaviour on skewed workloads and the classic example."""
from __future__ import annotations

import pytest

from batching.engine import CostModel
from batching.metrics import compute_metrics
from batching.schedulers import ContinuousBatcher, DynamicBatcher, StaticBatcher
from batching.workload import LengthDist, WorkloadConfig, classic_example, generate

SKEWED = WorkloadConfig(
    n=64,
    arrival_rate_per_s=8.0,
    prompt=LengthDist("lognormal", 512, 1.0, 16, 8192),
    output=LengthDist("lognormal", 128, 1.0, 1, 1024),
    seed=0,
)


def test_continuous_beats_static_on_skewed_workload() -> None:
    requests = generate(SKEWED)
    static = compute_metrics(StaticBatcher(batch_size=16).run(requests))
    continuous = compute_metrics(ContinuousBatcher(batch_size=16).run(requests))
    assert continuous.throughput_tok_s >= static.throughput_tok_s
    assert continuous.e2e_mean_s < static.e2e_mean_s
    assert continuous.ttft_mean_ms < static.ttft_mean_ms
    assert continuous.utilization > static.utilization


def test_chunked_prefill_lowers_itl_spikes_but_raises_ttft() -> None:
    requests = generate(SKEWED)
    plain = compute_metrics(ContinuousBatcher(batch_size=16).run(requests))
    chunked = compute_metrics(ContinuousBatcher(batch_size=16, chunked_prefill=256).run(requests))
    assert chunked.itl_p99_ms < plain.itl_p99_ms
    assert chunked.itl_max_ms < plain.itl_max_ms
    assert chunked.ttft_p99_ms >= plain.ttft_p99_ms
    assert chunked.throughput_tok_s == pytest.approx(plain.throughput_tok_s, rel=0.05)


def test_static_batch_returns_everyone_when_the_longest_member_finishes() -> None:
    result = StaticBatcher(batch_size=3).run(classic_example())
    by_id = {s.id: s for s in result.sequences}
    first_batch = [by_id[0], by_id[1], by_id[2]]
    assert len({s.finish_ms for s in first_batch}) == 1  # returned together
    assert by_id[1].token_times[-1] < by_id[1].finish_ms  # r1 was done long before it was returned
    assert by_id[3].admitted_ms == by_id[0].finish_ms  # r3 could only start after batch 1 ended
    waste = sum(1 for record in result.iterations for symbol in record.cells.values() if symbol == ".")
    assert waste == 12


def test_continuous_replaces_finished_rows_immediately() -> None:
    result = ContinuousBatcher(batch_size=3).run(classic_example())
    by_id = {s.id: s for s in result.sequences}
    assert by_id[1].finish_ms == by_id[1].token_times[-1]
    assert by_id[3].admitted_ms == by_id[1].finish_ms  # r3 takes r1's slot
    assert len(result.iterations) == 9
    assert all("." not in record.cells.values() for record in result.iterations)


def test_kv_budget_limits_residency_for_every_scheduler() -> None:
    requests = generate(WorkloadConfig(n=40, arrival_rate_per_s=20.0, seed=1))
    budget = 6000
    schedulers = [
        StaticBatcher(kv_budget=budget, batch_size=16),
        DynamicBatcher(kv_budget=budget, batch_size=16),
        ContinuousBatcher(kv_budget=budget, batch_size=16),
        ContinuousBatcher(kv_budget=budget, batch_size=16, chunked_prefill=512),
    ]
    for scheduler in schedulers:
        result = scheduler.run(requests)
        assert max(record.kv_used for record in result.iterations) <= budget
        assert all(s.finish_ms is not None and s.generated == s.spec.output_len for s in result.sequences)
        assert sum(s.reservation for s in result.sequences) > budget  # the budget was binding


def test_dynamic_batcher_fires_on_queue_delay() -> None:
    requests = generate(WorkloadConfig(n=24, arrival_rate_per_s=0.5, output=LengthDist("fixed", 16), seed=2))
    static = compute_metrics(StaticBatcher(batch_size=8).run(requests))
    dynamic = compute_metrics(DynamicBatcher(batch_size=8, max_queue_delay_ms=100.0).run(requests))
    assert dynamic.ttft_mean_ms < static.ttft_mean_ms / 4


def test_cost_model_regimes() -> None:
    cost = CostModel(overhead_ms=1, weight_read_ms=8, decode_token_ms=0.05, knee=4, decode_token_ms_above_knee=1.0, prefill_token_ms=0.1)
    assert cost.iteration_ms(4, 0) == pytest.approx(9.2)
    assert cost.iteration_ms(6, 0) == pytest.approx(11.2)  # beyond the knee each row costs much more
    assert cost.iteration_ms(0, 100) == pytest.approx(19.0)


def test_chunk_must_cover_batch() -> None:
    with pytest.raises(ValueError):
        ContinuousBatcher(batch_size=16, chunked_prefill=8)
