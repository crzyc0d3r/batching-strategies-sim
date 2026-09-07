"""The discrete-time simulator core.

The engine advances one *iteration* (one forward pass of the model) at a
time. A scheduler decides which sequences take part and how many prompt
tokens each one prefills; the cost model turns that plan into a duration::

    iteration_ms = overhead
                 + weight_read                      # memory-bound floor
                 + decode_token_ms * rows            # near-flat below the knee ...
                 + decode_token_ms_above_knee * max(0, rows - knee)   # ... compute-bound beyond it
                 + prefill_token_ms * prompt tokens processed         # prefill is compute-bound

A KV-memory budget (in tokens) limits how many sequences can be resident:
each admitted sequence reserves ``prompt_len + output_len`` tokens (the
equivalent of a ``max_tokens`` reservation); requests that do not fit wait.

The prefill of the last prompt token produces the first output token, so a
request with ``output_len == 1`` finishes in its prefill iteration.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .workload import RequestSpec


@dataclass(frozen=True)
class CostModel:
    """Per-iteration timing parameters (milliseconds)."""

    overhead_ms: float = 1.0
    weight_read_ms: float = 8.0
    decode_token_ms: float = 0.05
    knee: int = 128
    decode_token_ms_above_knee: float = 0.4
    prefill_token_ms: float = 0.04

    def iteration_ms(self, decode_rows: int, prefill_tokens: int) -> float:
        """Duration of one forward pass over ``decode_rows`` plus ``prefill_tokens``."""
        below = min(decode_rows, self.knee)
        above = max(0, decode_rows - self.knee)
        return (
            self.overhead_ms
            + self.weight_read_ms
            + self.decode_token_ms * below
            + self.decode_token_ms_above_knee * above
            + self.prefill_token_ms * prefill_tokens
        )


@dataclass
class Sequence:
    """Mutable simulation state of one request."""

    spec: RequestSpec
    prefilled: int = 0
    generated: int = 0
    admitted_ms: float | None = None
    finish_ms: float | None = None
    token_times: list[float] = field(default_factory=list)

    @property
    def id(self) -> int:
        return self.spec.id

    @property
    def prompt_remaining(self) -> int:
        return self.spec.prompt_len - self.prefilled

    @property
    def done_generating(self) -> bool:
        return self.generated >= self.spec.output_len

    @property
    def reservation(self) -> int:
        """KV tokens reserved while resident."""
        return self.spec.prompt_len + self.spec.output_len


@dataclass(frozen=True)
class RowWork:
    """What one batch row does in an iteration."""

    seq: Sequence
    prefill_tokens: int = 0  # real prompt tokens processed
    padding_tokens: int = 0  # wasted prompt slots (static padding)
    decode: bool = False  # produces a real token
    idle: bool = False  # occupies a slot but is finished (static batch)


@dataclass
class IterationPlan:
    """The rows of one iteration plus the KV tokens they occupy."""

    rows: list[RowWork]
    kv_used: int

    @property
    def decode_rows(self) -> int:
        return sum(1 for r in self.rows if r.decode or r.idle)

    @property
    def prefill_tokens(self) -> int:
        return sum(r.prefill_tokens + r.padding_tokens for r in self.rows)

    @property
    def useful_slots(self) -> int:
        return sum(r.prefill_tokens + (1 if r.decode else 0) for r in self.rows)

    @property
    def total_slots(self) -> int:
        return sum(r.prefill_tokens + r.padding_tokens + (1 if (r.decode or r.idle) else 0) for r in self.rows)


@dataclass(frozen=True)
class IterationRecord:
    """What happened in one iteration (for metrics and the timeline)."""

    start_ms: float
    end_ms: float
    decode_rows: int
    prefill_tokens: int
    useful_slots: int
    total_slots: int
    kv_used: int
    cells: dict[int, str]  # request id -> timeline symbol


@dataclass
class SimResult:
    """Output of :meth:`Engine.run`."""

    name: str
    sequences: list[Sequence]
    iterations: list[IterationRecord]

    @property
    def makespan_ms(self) -> float:
        if not self.iterations:
            return 0.0
        return self.iterations[-1].end_ms - min(s.spec.arrival_ms for s in self.sequences)


class Engine(ABC):
    """Shared simulation loop; subclasses implement the scheduling policy."""

    name = "abstract"

    def __init__(self, cost: CostModel | None = None, kv_budget: int = 32768, batch_size: int = 16) -> None:
        self.cost = cost or CostModel()
        self.kv_budget = kv_budget
        self.batch_size = batch_size
        self.pending: list[Sequence] = []  # not yet arrived (sorted by arrival)
        self.queue: list[Sequence] = []  # arrived, waiting for admission

    # -- policy hooks -----------------------------------------------------------
    @abstractmethod
    def plan(self, now_ms: float) -> IterationPlan | None:
        """Admit sequences and describe the next iteration, or None if idle."""

    @abstractmethod
    def release(self, now_ms: float) -> None:
        """Mark sequences that leave the batch at ``now_ms``."""

    def next_wakeup(self, now_ms: float) -> float | None:
        """When to look again while idle (default: next arrival)."""
        return self.pending[0].spec.arrival_ms if self.pending else None

    # -- helpers for subclasses -------------------------------------------------
    def next_arrival(self) -> float | None:
        return self.pending[0].spec.arrival_ms if self.pending else None

    def fits(self, tokens: int, used: int) -> bool:
        return used + tokens <= self.kv_budget

    # -- main loop --------------------------------------------------------------
    def run(self, specs: list[RequestSpec]) -> SimResult:
        """Simulate ``specs`` from scratch and return per-request timings."""
        sequences = [Sequence(spec) for spec in sorted(specs, key=lambda s: (s.arrival_ms, s.id))]
        self.pending = list(sequences)
        self.queue = []
        self._reset()
        now = 0.0
        records: list[IterationRecord] = []
        while self.pending or self.queue or self._resident_count():
            self._admit_arrivals(now)
            plan = self.plan(now)
            if plan is None:
                wakeup = self.next_wakeup(now)
                if wakeup is None:
                    raise RuntimeError("scheduler is stuck: nothing runnable and no future arrivals")
                now = max(wakeup, now)
                continue
            if plan.kv_used > self.kv_budget:
                raise RuntimeError(f"{self.name}: KV budget exceeded ({plan.kv_used} > {self.kv_budget})")
            end = now + self.cost.iteration_ms(plan.decode_rows, plan.prefill_tokens)
            cells = self._apply(plan, end)
            self.release(end)
            records.append(
                IterationRecord(now, end, plan.decode_rows, plan.prefill_tokens, plan.useful_slots, plan.total_slots, plan.kv_used, cells)
            )
            now = end
        return SimResult(self.name, sequences, records)

    def _reset(self) -> None:
        """Clear scheduler state before a run (subclasses extend)."""

    @abstractmethod
    def _resident_count(self) -> int:
        """Number of sequences currently holding a batch slot."""

    def _admit_arrivals(self, now_ms: float) -> None:
        while self.pending and self.pending[0].spec.arrival_ms <= now_ms:
            self.queue.append(self.pending.pop(0))

    @staticmethod
    def _apply(plan: IterationPlan, end_ms: float) -> dict[int, str]:
        """Advance every row's state; return timeline symbols."""
        cells: dict[int, str] = {}
        for row in plan.rows:
            seq = row.seq
            if row.prefill_tokens:
                seq.prefilled += row.prefill_tokens
                if seq.prompt_remaining == 0:
                    seq.generated += 1
                    seq.token_times.append(end_ms)
                    cells[seq.id] = "E" if seq.done_generating else "P"
                else:
                    cells[seq.id] = "p"
            elif row.decode:
                seq.generated += 1
                seq.token_times.append(end_ms)
                cells[seq.id] = "E" if seq.done_generating else "d"
            elif row.idle:
                cells[seq.id] = "."
        return cells
