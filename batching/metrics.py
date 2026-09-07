"""Serving metrics computed from a :class:`~batching.engine.SimResult`.

* throughput: generated tokens per second over the makespan
* TTFT: first token time minus arrival (mean / p50 / p99)
* ITL: gap between consecutive tokens of one request (mean / p99 / max)
* E2E: result returned minus arrival (mean); under static batching this is
  the batch's end, not the request's last token
* utilization: useful token-slots / total token-slots across iterations
  (padding and finished-but-resident rows count as waste)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean

from .engine import SimResult


@dataclass(frozen=True)
class Metrics:
    """Summary numbers for one simulated configuration."""

    name: str
    requests: int
    makespan_s: float
    throughput_tok_s: float
    ttft_mean_ms: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    itl_mean_ms: float
    itl_p99_ms: float
    itl_max_ms: float
    e2e_mean_s: float
    utilization: float
    iterations: int


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; 0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def compute_metrics(result: SimResult) -> Metrics:
    """Reduce per-request timings to a :class:`Metrics` record."""
    seqs = result.sequences
    ttft = [s.token_times[0] - s.spec.arrival_ms for s in seqs if s.token_times]
    itl = [b - a for s in seqs for a, b in zip(s.token_times, s.token_times[1:])]
    e2e = [(s.finish_ms - s.spec.arrival_ms) / 1000.0 for s in seqs if s.finish_ms is not None]
    generated = sum(s.generated for s in seqs)
    useful = sum(i.useful_slots for i in result.iterations)
    total = sum(i.total_slots for i in result.iterations)
    makespan_s = result.makespan_ms / 1000.0
    return Metrics(
        name=result.name,
        requests=len(seqs),
        makespan_s=makespan_s,
        throughput_tok_s=generated / makespan_s if makespan_s else 0.0,
        ttft_mean_ms=mean(ttft) if ttft else 0.0,
        ttft_p50_ms=percentile(ttft, 50),
        ttft_p99_ms=percentile(ttft, 99),
        itl_mean_ms=mean(itl) if itl else 0.0,
        itl_p99_ms=percentile(itl, 99),
        itl_max_ms=max(itl) if itl else 0.0,
        e2e_mean_s=mean(e2e) if e2e else 0.0,
        utilization=useful / total if total else 0.0,
        iterations=len(result.iterations),
    )


def metrics_table(rows: list[Metrics]) -> str:
    """Fixed-width comparison table."""
    headers = ["config", "tok/s", "TTFT mean", "p50", "p99 (ms)", "ITL mean", "p99", "max (ms)", "E2E mean (s)", "util", "iters"]
    body = [
        [
            m.name,
            f"{m.throughput_tok_s:,.0f}",
            f"{m.ttft_mean_ms:,.0f}",
            f"{m.ttft_p50_ms:,.0f}",
            f"{m.ttft_p99_ms:,.0f}",
            f"{m.itl_mean_ms:.1f}",
            f"{m.itl_p99_ms:.1f}",
            f"{m.itl_max_ms:.1f}",
            f"{m.e2e_mean_s:.2f}",
            f"{m.utilization:.0%}",
            f"{m.iterations:,}",
        ]
        for m in rows
    ]
    widths = [max(len(r[i]) for r in [headers, *body]) for i in range(len(headers))]
    lines = ["  ".join(h.ljust(w) if i == 0 else h.rjust(w) for i, (h, w) in enumerate(zip(headers, widths)))]
    lines.append("  ".join("-" * w for w in widths))
    for row in body:
        lines.append("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))))
    return "\n".join(lines)
