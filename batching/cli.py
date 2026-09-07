"""Command-line interface: ``python -m batching run``."""
from __future__ import annotations

import argparse
from typing import Sequence

from .engine import CostModel, Engine
from .metrics import compute_metrics, metrics_table
from .schedulers import ContinuousBatcher, DynamicBatcher, StaticBatcher
from .timeline import render_timeline
from .workload import LengthDist, WorkloadConfig, classic_example, generate, parse_rate


def build_cost(args: argparse.Namespace) -> CostModel:
    return CostModel(
        overhead_ms=args.overhead_ms,
        weight_read_ms=args.weight_read_ms,
        decode_token_ms=args.decode_token_ms,
        knee=args.knee,
        prefill_token_ms=args.prefill_token_ms,
    )


def build_schedulers(args: argparse.Namespace) -> list[Engine]:
    """The four configurations compared by ``run``."""
    cost = build_cost(args)
    return [
        StaticBatcher(cost, args.kv_budget, args.batch_size),
        DynamicBatcher(cost, args.kv_budget, args.batch_size, args.queue_delay_ms),
        ContinuousBatcher(cost, args.kv_budget, args.batch_size),
        ContinuousBatcher(cost, args.kv_budget, args.batch_size, chunked_prefill=args.chunk),
    ]


def build_workload(args: argparse.Namespace) -> WorkloadConfig:
    return WorkloadConfig(
        n=args.n,
        arrival_rate_per_s=parse_rate(args.arrival_rate),
        prompt=LengthDist(args.prompt_dist, args.prompt_median, args.prompt_sigma, args.prompt_min, args.prompt_max),
        output=LengthDist(args.output_dist, args.output_median, args.output_sigma, args.output_min, args.output_max),
        seed=args.seed,
    )


def cmd_run(args: argparse.Namespace) -> int:
    if args.timeline:
        return cmd_timeline(args)
    cfg = build_workload(args)
    requests = generate(cfg)
    prompts = sum(r.prompt_len for r in requests)
    outputs = sum(r.output_len for r in requests)
    print(
        f"workload: {cfg.n} requests at {cfg.arrival_rate_per_s:g}/s, prompt tokens {prompts:,} "
        f"(max {max(r.prompt_len for r in requests):,}), output tokens {outputs:,} "
        f"(max {max(r.output_len for r in requests):,}), seed {cfg.seed}"
    )
    print(
        f"engine: batch size {args.batch_size}, KV budget {args.kv_budget:,} tokens, "
        f"queue delay {args.queue_delay_ms:g} ms, chunk {args.chunk} tokens"
    )
    print()
    results = [compute_metrics(engine.run(requests)) for engine in build_schedulers(args)]
    print(metrics_table(results))
    if args.chunk_sweep:
        print()
        print(f"chunked prefill sweep (batch size {args.batch_size}): smaller chunks -> lower ITL spikes, larger -> better TTFT")
        sweep = [ContinuousBatcher(build_cost(args), args.kv_budget, args.batch_size)]
        sweep += [
            ContinuousBatcher(build_cost(args), args.kv_budget, args.batch_size, chunked_prefill=chunk)
            for chunk in (128, 256, 512, 1024, 2048, 8192)
            if chunk >= args.batch_size
        ]
        print(metrics_table([compute_metrics(engine.run(requests)) for engine in sweep]))
    return 0


def cmd_timeline(args: argparse.Namespace) -> int:
    """The classic five-request illustration."""
    cost = CostModel(prefill_token_ms=0.1)
    requests = classic_example()
    static = StaticBatcher(cost, kv_budget=args.kv_budget, batch_size=3).run(requests)
    continuous = ContinuousBatcher(cost, kv_budget=args.kv_budget, batch_size=3).run(requests)
    print(render_timeline(static, "static batching (batch size 3): everyone waits for the longest member"))
    print()
    print(render_timeline(continuous, "continuous batching (3 slots): finished rows are replaced immediately"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="batching", description="Simulate static, dynamic and continuous batching for LLM decoding.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compare the four configurations on a synthetic workload")
    run.add_argument("--timeline", action="store_true", help="print the 5-request ASCII timeline instead")
    run.add_argument("--chunk-sweep", action="store_true", help="also compare several chunked-prefill sizes")
    workload = run.add_argument_group("workload")
    workload.add_argument("--n", type=int, default=64)
    workload.add_argument("--arrival-rate", default="4/s", help="e.g. 4/s, 120/min")
    workload.add_argument("--prompt-dist", choices=("lognormal", "uniform", "fixed"), default="lognormal")
    workload.add_argument("--prompt-median", type=int, default=512)
    workload.add_argument("--prompt-sigma", type=float, default=1.0)
    workload.add_argument("--prompt-min", type=int, default=16)
    workload.add_argument("--prompt-max", type=int, default=8192)
    workload.add_argument("--output-dist", choices=("lognormal", "uniform", "fixed"), default="lognormal")
    workload.add_argument("--output-median", type=int, default=128)
    workload.add_argument("--output-sigma", type=float, default=1.0)
    workload.add_argument("--output-min", type=int, default=1)
    workload.add_argument("--output-max", type=int, default=1024)
    workload.add_argument("--seed", type=int, default=0)
    engine = run.add_argument_group("engine")
    engine.add_argument("--batch-size", type=int, default=16, help="static batch / dynamic trigger / continuous max resident")
    engine.add_argument("--kv-budget", type=int, default=32768, help="resident KV tokens")
    engine.add_argument("--queue-delay-ms", type=float, default=100.0, help="dynamic batcher max queue delay")
    engine.add_argument("--chunk", type=int, default=512, help="chunked prefill tokens per iteration")
    cost = run.add_argument_group("cost model (ms)")
    cost.add_argument("--overhead-ms", type=float, default=1.0)
    cost.add_argument("--weight-read-ms", type=float, default=8.0)
    cost.add_argument("--decode-token-ms", type=float, default=0.05)
    cost.add_argument("--knee", type=int, default=128)
    cost.add_argument("--prefill-token-ms", type=float, default=0.04)
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point used by ``python -m batching``."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))
