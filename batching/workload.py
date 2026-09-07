"""Synthetic request streams: arrival times, prompt and output lengths.

Arrivals follow a Poisson process (exponential inter-arrival gaps). Lengths
are drawn from a log-normal (the usual heavy-tailed shape of real traffic),
a uniform range, or a fixed value. Everything is seedable.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass

_RATE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*(?:/\s*(s|sec|second|min|minute|m|h|hour))?\s*$")


@dataclass(frozen=True)
class RequestSpec:
    """An immutable request description; timing is in milliseconds."""

    id: int
    arrival_ms: float
    prompt_len: int
    output_len: int


@dataclass(frozen=True)
class LengthDist:
    """Distribution of a token count."""

    kind: str = "lognormal"  # lognormal | uniform | fixed
    median: int = 256
    sigma: float = 0.8
    minimum: int = 16
    maximum: int = 4096

    def sample(self, rng: random.Random) -> int:
        if self.kind == "fixed":
            value = float(self.median)
        elif self.kind == "uniform":
            value = rng.uniform(self.minimum, self.maximum)
        elif self.kind == "lognormal":
            value = math.exp(rng.gauss(math.log(self.median), self.sigma))
        else:
            raise ValueError(f"unknown distribution {self.kind!r}")
        return int(min(self.maximum, max(self.minimum, round(value))))


@dataclass(frozen=True)
class WorkloadConfig:
    """Knobs of :func:`generate`."""

    n: int = 64
    arrival_rate_per_s: float = 4.0
    prompt: LengthDist = LengthDist("lognormal", 512, 1.0, 16, 8192)
    output: LengthDist = LengthDist("lognormal", 128, 1.0, 1, 1024)
    seed: int = 0


def parse_rate(text: str) -> float:
    """``"2/s"`` -> 2.0, ``"120/min"`` -> 2.0, ``"0.5"`` -> 0.5 (per second)."""
    match = _RATE.match(text)
    if not match:
        raise ValueError(f"cannot parse arrival rate {text!r}; use e.g. '2/s' or '120/min'")
    value, unit = float(match.group(1)), match.group(2) or "s"
    divisor = {"s": 1.0, "sec": 1.0, "second": 1.0, "min": 60.0, "minute": 60.0, "m": 60.0, "h": 3600.0, "hour": 3600.0}[unit]
    return value / divisor


def generate(cfg: WorkloadConfig) -> list[RequestSpec]:
    """Deterministic request list for ``cfg``."""
    rng = random.Random(cfg.seed)
    now = 0.0
    requests = []
    for index in range(cfg.n):
        if index > 0:
            now += rng.expovariate(cfg.arrival_rate_per_s) * 1000.0
        requests.append(RequestSpec(index, now, cfg.prompt.sample(rng), cfg.output.sample(rng)))
    return requests


def classic_example() -> list[RequestSpec]:
    """Five simultaneous requests with very different output lengths."""
    outputs = [8, 2, 4, 3, 5]
    return [RequestSpec(i, 0.0, 32, out) for i, out in enumerate(outputs)]
