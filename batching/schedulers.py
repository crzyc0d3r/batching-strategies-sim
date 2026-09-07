"""The scheduling policies.

* :class:`StaticBatcher` waits until ``batch_size`` requests are queued (or
  no more will arrive), pads them to the longest prompt, and runs the batch
  until its *last* member finishes. Finished rows keep their slot and every
  member is returned together.
* :class:`DynamicBatcher` forms the batch when the size limit is reached
  **or** the oldest queued request has waited ``max_queue_delay_ms`` (the
  Triton-style ``dynamic_batching`` knob), then behaves like the static one.
* :class:`ContinuousBatcher` schedules at iteration level: finished
  sequences leave after every iteration and queued ones join whenever a
  slot and KV budget are free. With ``chunked_prefill=N`` at most ``N``
  tokens are processed per iteration (decode tokens first, then prompt
  chunks), so a long prompt no longer stalls everyone else's next token.
"""
from __future__ import annotations

from abc import abstractmethod

from .engine import CostModel, Engine, IterationPlan, RowWork, Sequence


class _RunToCompletion(Engine):
    """Padded batch that returns when its last member finishes."""

    def __init__(self, cost: CostModel | None = None, kv_budget: int = 32768, batch_size: int = 16) -> None:
        super().__init__(cost, kv_budget, batch_size)
        self.batch: list[Sequence] = []

    @abstractmethod
    def should_fire(self, now_ms: float) -> bool:
        """Whether a new batch should be formed from the (non-empty) queue."""

    def _reset(self) -> None:
        self.batch = []

    def _resident_count(self) -> int:
        return len(self.batch)

    @staticmethod
    def padded_kv(batch: list[Sequence]) -> int:
        """KV tokens of a padded batch: rows x (longest prompt + longest output)."""
        if not batch:
            return 0
        return len(batch) * (max(s.spec.prompt_len for s in batch) + max(s.spec.output_len for s in batch))

    def plan(self, now_ms: float) -> IterationPlan | None:
        if not self.batch:
            if not self.queue or not self.should_fire(now_ms):
                return None
            self._form_batch(now_ms)
            return self._prefill_plan()
        return self._decode_plan()

    def _form_batch(self, now_ms: float) -> None:
        chosen: list[Sequence] = []
        for seq in self.queue[: self.batch_size]:
            if chosen and self.padded_kv(chosen + [seq]) > self.kv_budget:
                break
            chosen.append(seq)
        for seq in chosen:
            self.queue.remove(seq)
            seq.admitted_ms = now_ms
        self.batch = chosen

    def _prefill_plan(self) -> IterationPlan:
        longest = max(s.spec.prompt_len for s in self.batch)
        rows = [RowWork(s, prefill_tokens=s.spec.prompt_len, padding_tokens=longest - s.spec.prompt_len) for s in self.batch]
        return IterationPlan(rows, self.padded_kv(self.batch))

    def _decode_plan(self) -> IterationPlan:
        rows = [RowWork(s, decode=not s.done_generating, idle=s.done_generating) for s in self.batch]
        return IterationPlan(rows, self.padded_kv(self.batch))

    def release(self, now_ms: float) -> None:
        if self.batch and all(s.done_generating for s in self.batch):
            for seq in self.batch:
                seq.finish_ms = now_ms
            self.batch = []


class StaticBatcher(_RunToCompletion):
    """Fixed-size batches, formed only when full (or when the stream ends)."""

    name = "static"

    def should_fire(self, now_ms: float) -> bool:
        return len(self.queue) >= self.batch_size or not self.pending

    def next_wakeup(self, now_ms: float) -> float | None:
        if not self.queue:
            return self.next_arrival()
        missing = self.batch_size - len(self.queue)
        index = min(missing, len(self.pending)) - 1
        return self.pending[index].spec.arrival_ms if index >= 0 else None


class DynamicBatcher(_RunToCompletion):
    """Static batches that also fire when the oldest request waited too long."""

    name = "dynamic"

    def __init__(
        self,
        cost: CostModel | None = None,
        kv_budget: int = 32768,
        batch_size: int = 16,
        max_queue_delay_ms: float = 100.0,
    ) -> None:
        super().__init__(cost, kv_budget, batch_size)
        self.max_queue_delay_ms = max_queue_delay_ms

    def should_fire(self, now_ms: float) -> bool:
        oldest_wait = now_ms - self.queue[0].spec.arrival_ms
        return len(self.queue) >= self.batch_size or oldest_wait >= self.max_queue_delay_ms or not self.pending

    def next_wakeup(self, now_ms: float) -> float | None:
        candidates = [t for t in (self.next_arrival(),) if t is not None]
        if self.queue:
            candidates.append(self.queue[0].spec.arrival_ms + self.max_queue_delay_ms)
        return min(candidates) if candidates else None


class ContinuousBatcher(Engine):
    """Iteration-level scheduling with optional chunked prefill."""

    def __init__(
        self,
        cost: CostModel | None = None,
        kv_budget: int = 32768,
        batch_size: int = 16,
        chunked_prefill: int | None = None,
    ) -> None:
        super().__init__(cost, kv_budget, batch_size)
        if chunked_prefill is not None and chunked_prefill < batch_size:
            raise ValueError("chunked_prefill (tokens per iteration) must be >= batch_size")
        self.chunked_prefill = chunked_prefill
        self.resident: list[Sequence] = []
        self.name = "continuous" if chunked_prefill is None else f"continuous+chunked({chunked_prefill})"

    def _reset(self) -> None:
        self.resident = []

    def _resident_count(self) -> int:
        return len(self.resident)

    def plan(self, now_ms: float) -> IterationPlan | None:
        used = sum(s.reservation for s in self.resident)
        while self.queue and len(self.resident) < self.batch_size and self.fits(self.queue[0].reservation, used):
            seq = self.queue.pop(0)
            seq.admitted_ms = now_ms
            self.resident.append(seq)
            used += seq.reservation
        if not self.resident:
            return None
        decoding = [s for s in self.resident if s.prompt_remaining == 0 and not s.done_generating]
        prefilling = [s for s in self.resident if s.prompt_remaining > 0]
        rows = [RowWork(s, decode=True) for s in decoding]
        budget = None if self.chunked_prefill is None else self.chunked_prefill - len(decoding)
        for seq in prefilling:
            take = seq.prompt_remaining if budget is None else min(seq.prompt_remaining, budget)
            if take <= 0:
                break
            rows.append(RowWork(seq, prefill_tokens=take))
            if budget is not None:
                budget -= take
        return IterationPlan(rows, used)

    def release(self, now_ms: float) -> None:
        for seq in [s for s in self.resident if s.done_generating]:
            seq.finish_ms = now_ms
            self.resident.remove(seq)
