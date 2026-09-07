"""ASCII timeline: one row per request, one column per iteration.

Symbols: ``p`` prompt chunk, ``P`` prompt finished (first token), ``d``
decode token, ``E`` last token, ``.`` finished but still occupying a batch
slot (waste), ``w`` waiting in the queue, blank = not arrived / gone.
"""
from __future__ import annotations

from .engine import SimResult


def render_timeline(result: SimResult, title: str) -> str:
    """Grid of per-iteration symbols plus a short summary line."""
    columns = len(result.iterations)
    header = "".join(f"{i + 1:>3}" for i in range(columns))
    lines = [title, f"{'request':<18}{header}"]
    waste = 0
    for seq in result.sequences:
        cells = []
        for record in result.iterations:
            symbol = record.cells.get(seq.id)
            if symbol is None:
                waiting = seq.spec.arrival_ms <= record.start_ms and (seq.admitted_ms is None or seq.admitted_ms > record.start_ms)
                symbol = "w" if waiting else " "
            waste += symbol == "."
            cells.append(f"{symbol:>3}")
        label = f"r{seq.id} (out {seq.spec.output_len:>2})"
        returned = f"returned iter {_iteration_index(result, seq.finish_ms)}" if seq.finish_ms is not None else ""
        lines.append(f"{label:<18}{''.join(cells)}   {returned}")
    lines.append(f"{columns} iterations, {result.makespan_ms:.0f} ms, {waste} wasted slot(s)")
    return "\n".join(lines)


def _iteration_index(result: SimResult, end_ms: float) -> int:
    for index, record in enumerate(result.iterations, start=1):
        if record.end_ms >= end_ms:
            return index
    return len(result.iterations)
