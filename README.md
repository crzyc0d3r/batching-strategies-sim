# batching-strategies-sim

A discrete-time simulator that compares **static**, **dynamic
(timer-based)** and **continuous (iteration-level)** batching for LLM
decoding, plus **chunked prefill**. No GPU and no model: a small per-iteration
cost model stands in for the hardware, so the scheduling policies can be
compared on the same synthetic request stream in a fraction of a second.

```text
$ python -m batching run --n 64 --arrival-rate 4/s
workload: 64 requests at 4/s, prompt tokens 42,825 (max 2,814), output tokens 13,688 (max 1,024), seed 0
engine: batch size 16, KV budget 32,768 tokens, queue delay 100 ms, chunk 512 tokens

config                   tok/s  TTFT mean     p50  p99 (ms)  ITL mean   p99  max (ms)  E2E mean (s)  util  iters
-----------------------  -----  ---------  ------  --------  --------  ----  --------  ------------  ----  -----
static                     259     15,854  18,304    28,983       9.6   9.7       9.7         23.33   37%  4,691
dynamic                    302     11,536  11,234    21,952       9.6   9.7       9.7         18.88   37%  4,284
continuous                 571         44      38       128      10.2  41.3     121.8          2.22  100%  2,397
continuous+chunked(512)    571         54      48       174      10.2  29.6      29.6          2.23  100%  2,398
```

## Background

### Why decode is memory-bound, and why batching helps

Generating one token requires streaming every weight of the model through
the GPU once (plus the sequence's KV cache) to produce a single vector of
logits. The arithmetic per weight is tiny, so a decode step is limited by
memory bandwidth, not by compute: on a modern accelerator the step takes
about the same time whether it produces one token or sixty-four. Batching
several sequences into one step spreads that fixed weight-read cost over
many tokens. The cost model in `batching/engine.py` captures exactly this:

```text
iteration_ms = overhead + weight_read                       # paid once per step
             + decode_token_ms * rows                       # tiny per row (KV reads) ...
             + decode_token_ms_above_knee * max(0, rows - knee)   # ... until compute takes over
             + prefill_token_ms * prompt_tokens_this_step   # prefill is compute-bound
```

With the defaults a step with 16 rows costs 9.8 ms and one with 1 row costs
9.05 ms, so the 16-row step delivers almost 16x the tokens per second.

### Why padding-based batching fails for LLMs

Classic inference servers batch requests like images: pad every input to the
same shape, run one forward pass, return the batch. Three properties of
autoregressive decoding break that model:

1. **One token per pass.** A request is not one forward pass but
   `output_len` of them. The batch has to be *re-run* hundreds of times.
2. **Per-row KV cache.** Every row carries its own growing KV cache; padded
   rows reserve memory for the longest prompt *and* the longest possible
   output, which shrinks the number of rows that fit.
3. **Unknown output length.** Nobody knows in advance when a row will emit
   its end-of-sequence token. A padded batch can only return when the
   longest member finishes, so the short ones sit idle (their slot is wasted
   and their result is delayed).

`--timeline` reproduces the standard illustration with five requests and
three slots:

```text
$ python -m batching run --timeline
static batching (batch size 3): everyone waits for the longest member
request             1  2  3  4  5  6  7  8  9 10 11 12 13
r0 (out  8)         P  d  d  d  d  d  d  E                  returned iter 8
r1 (out  2)         P  E  .  .  .  .  .  .                  returned iter 8
r2 (out  4)         P  d  d  E  .  .  .  .                  returned iter 8
r3 (out  3)         w  w  w  w  w  w  w  w  P  d  E  .  .   returned iter 13
r4 (out  5)         w  w  w  w  w  w  w  w  P  d  d  d  E   returned iter 13
13 iterations, 134 ms, 12 wasted slot(s)

continuous batching (3 slots): finished rows are replaced immediately
request             1  2  3  4  5  6  7  8  9
r0 (out  8)         P  d  d  d  d  d  d  E      returned iter 8
r1 (out  2)         P  E                        returned iter 2
r2 (out  4)         P  d  d  E                  returned iter 4
r3 (out  3)         w  w  P  d  E               returned iter 5
r4 (out  5)         w  w  w  w  P  d  d  d  E   returned iter 9
9 iterations, 98 ms, 0 wasted slot(s)
```

`P` prompt processed (first token), `d` decode token, `E` last token,
`.` finished but stuck in the batch, `w` waiting. Request `r1` is done after
two iterations but is returned after eight; `r3` and `r4` cannot even start
until the first batch drains.

### The three strategies

| Strategy | Forms a batch when... | Members leave... | Failure mode |
|---|---|---|---|
| **Static** (`StaticBatcher`) | `batch_size` requests are queued (or the stream ends) | all together, when the longest output finishes | waits for arrivals at low load; wastes slots and delays results at any load |
| **Dynamic** (`DynamicBatcher`) | the size limit is hit **or** the oldest request has waited `max_queue_delay` | all together (run to completion) | fixes the wait-to-fill problem, not the padding/unknown-length problem; a running batch blocks newcomers for the whole generation |
| **Continuous** (`ContinuousBatcher`) | every iteration: finished rows leave, queued requests join if a slot and KV budget are free | individually, the iteration their last token is produced | a newly admitted long prompt is prefilled in one step and stalls everyone's next token (ITL spike) |
| **Continuous + chunked prefill** (`ContinuousBatcher(chunked_prefill=N)`) | as above, but at most `N` tokens per iteration: decode tokens first, then prompt chunks | individually | trades some TTFT for smooth ITL |

In the run above static and dynamic batching reach ~35% slot utilization
and multi-second latencies because every batch runs for as long as its
longest member (up to 1,024 iterations) while new requests queue up.
Continuous batching keeps every slot busy (100%) and doubles throughput at
saturation.

The KV budget is modelled as a token pool: an admitted sequence reserves
`prompt_len + output_len` tokens (the equivalent of a `max_tokens`
reservation); padded batches reserve `rows x (longest prompt + longest
output)`. Requests that do not fit wait in the queue.

### Chunked prefill trade-offs

Prefill is compute-bound and its cost is proportional to prompt length, so
admitting a 4K-token prompt into a running decode batch makes that iteration
~40x longer than a pure decode step: every other user sees a pause between
two tokens. Chunked prefill caps the tokens processed per iteration and
spreads a long prompt over several steps. Smaller chunks mean fewer and
smaller ITL spikes; larger chunks mean the prompt finishes sooner (better
time to first token). `--chunk-sweep` shows the whole curve:

```text
$ python -m batching run --n 64 --chunk-sweep
chunked prefill sweep (batch size 16): smaller chunks -> lower ITL spikes, larger -> better TTFT
config                    tok/s  TTFT mean  p50  p99 (ms)  ITL mean   p99  max (ms)  E2E mean (s)  util  iters
------------------------  -----  ---------  ---  --------  --------  ----  --------  ------------  ----  -----
continuous                  571         44   38       128      10.2  41.3     121.8          2.22  100%  2,397
continuous+chunked(128)     570        106   89       330      10.2  14.2      14.2          2.28  100%  2,402
continuous+chunked(256)     571         69   58       229      10.2  19.4      19.4          2.25  100%  2,399
continuous+chunked(512)     571         54   48       174      10.2  29.6      29.6          2.23  100%  2,398
continuous+chunked(1024)    571         47   38       146      10.2  42.9      50.0          2.22  100%  2,397
continuous+chunked(2048)    571         45   38       137      10.2  41.3      91.0          2.22  100%  2,397
continuous+chunked(8192)    571         44   38       128      10.2  41.3     121.8          2.22  100%  2,397
```

Note the p99 column at 1024/2048: splitting one 120 ms stall into several
50-90 ms stalls can *raise* the p99 while lowering the maximum, which is why
both are reported.

### Mapping to real engine flags

* **vLLM** ([github.com/vllm-project/vllm](https://github.com/vllm-project/vllm))
  uses continuous batching with chunked prefill; the per-iteration token
  budget is `--max-num-batched-tokens 8192` (the simulator's `--chunk`) and
  the resident-sequence cap is `--max-num-seqs` (`--batch-size`). The KV
  pool corresponds to the paged KV blocks sized by `--gpu-memory-utilization`.
* **SGLang** ([github.com/sgl-project/sglang](https://github.com/sgl-project/sglang))
  exposes the same knob as `--chunked-prefill-size 8192`.
* **Triton Inference Server** dynamic batching is the `DynamicBatcher` of
  this project:

  ```text
  dynamic_batching {
    preferred_batch_size: [4, 8]
    max_queue_delay_microseconds: 100
  }
  ```

  (`--batch-size` and `--queue-delay-ms`). It is the right tool for
  fixed-shape models and the wrong one for autoregressive decoding, for the
  reasons above; LLM backends behind Triton (TensorRT-LLM, vLLM) bring their
  own in-flight batching instead.

### Static batching in practice

Static batching is still the natural choice for *offline* generation, where
all prompts are known up front and only total throughput matters. With
vLLM the whole list is handed over at once and the engine batches
internally (continuously, but the caller sees one static batch):

```python
from vllm import LLM, SamplingParams

llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct")
outputs = llm.generate(prompts, SamplingParams(max_tokens=64))
```

## Code map

```text
batching-strategies-sim/
├── batching/
│   ├── __init__.py      # package marker
│   ├── __main__.py      # `python -m batching`
│   ├── workload.py      # RequestSpec, LengthDist (lognormal/uniform/fixed), WorkloadConfig,
│   │                    #   parse_rate("2/s"), generate(), classic_example() (the 5-request demo)
│   ├── engine.py        # CostModel (per-iteration timing), Sequence (mutable request state),
│   │                    #   RowWork / IterationPlan, IterationRecord, SimResult, abstract Engine
│   │                    #   (arrival handling, main loop, KV budget check, token bookkeeping)
│   ├── schedulers.py    # StaticBatcher, DynamicBatcher (run-to-completion padded batches),
│   │                    #   ContinuousBatcher(chunked_prefill=N)
│   ├── metrics.py       # throughput, TTFT mean/p50/p99, ITL mean/p99/max, E2E, utilization, table
│   ├── timeline.py      # ASCII timeline renderer
│   └── cli.py           # argparse: `run` (comparison table, --chunk-sweep, --timeline)
├── tests/
│   ├── test_workload.py    # determinism, bounds, rate parsing, distributions
│   ├── test_schedulers.py  # continuous >= static on a skewed workload, chunked prefill lowers
│   │                       #   p99/max ITL, static returns together, KV budget respected, dynamic
│   │                       #   fires on delay, cost-model regimes
│   └── test_metrics.py     # percentile, utilization bounds, CLI smoke test
├── pytest.ini
├── requirements.txt        # pytest only
└── .gitignore
```

How the pieces fit: `workload.generate` produces immutable `RequestSpec`s.
`Engine.run` wraps them in `Sequence` state objects and loops: move
arrivals into the queue, ask the scheduler for an `IterationPlan`, price it
with `CostModel.iteration_ms`, advance every row (prefill counters, token
timestamps), let the scheduler release finished rows, and record an
`IterationRecord`. `metrics.compute_metrics` reduces the records and
sequences to numbers; `timeline.render_timeline` draws them.

```mermaid
flowchart LR
    W["workload.py<br/>Poisson arrivals, lognormal lengths"] --> R["RequestSpec list"]
    R --> E["Engine.run loop<br/>(engine.py)"]
    S["scheduler policy<br/>Static / Dynamic / Continuous(+chunked)"] -- "plan(now) → IterationPlan" --> E
    E -- "release(end)" --> S
    C["CostModel<br/>overhead + weights + rows + prefill tokens"] --> E
    K["KV budget<br/>reservations"] --> S
    E --> REC["IterationRecord + Sequence timings"]
    REC --> M["metrics.py<br/>tok/s, TTFT, ITL, E2E, util"]
    REC --> T["timeline.py<br/>ASCII grid"]
    M --> CLI["cli.py run"]
    T --> CLI
```

## Running it

Python 3.10+, no runtime dependencies.

```bash
pip install -r requirements.txt            # pytest only

python -m batching run                     # 64 requests at 4/s, four configurations
python -m batching run --n 128 --arrival-rate 8/s --batch-size 32 --kv-budget 65536
python -m batching run --n 64 --chunk 256 --chunk-sweep
python -m batching run --timeline          # the 5-request illustration
python -m batching run --prompt-dist fixed --prompt-median 2048 --output-dist fixed --output-median 64
python -m batching run --weight-read-ms 20 --prefill-token-ms 0.08 --knee 64   # a slower GPU

python -m pytest -q
```

Workload flags: `--n`, `--arrival-rate` (`2/s`, `120/min`), `--prompt-dist`
/ `--prompt-median` / `--prompt-sigma` / `--prompt-min` / `--prompt-max`, the
same for `--output-*`, `--seed`. Engine flags: `--batch-size` (static batch,
dynamic trigger and continuous residency cap alike, for a fair comparison),
`--kv-budget`, `--queue-delay-ms`, `--chunk`. Cost-model flags:
`--overhead-ms`, `--weight-read-ms`, `--decode-token-ms`, `--knee`,
`--prefill-token-ms`.

## Sample output

```text
$ python -m batching run --n 128 --arrival-rate 4/s --chunk 256
workload: 128 requests at 4/s, prompt tokens 108,386 (max 5,351), output tokens 25,270 (max 1,024), seed 0
engine: batch size 16, KV budget 32,768 tokens, queue delay 100 ms, chunk 256 tokens

config                   tok/s  TTFT mean     p50  p99 (ms)  ITL mean   p99  max (ms)  E2E mean (s)  util  iters
-----------------------  -----  ---------  ------  --------  --------  ----  --------  ------------  ----  -----
static                     286     27,798  27,556    51,444       9.6   9.7       9.7         34.00   36%  7,605
dynamic                    298     23,862  21,952    48,051       9.5   9.7       9.7         29.56   36%  7,698
continuous                 627         56      40       219      10.7  48.9     223.5          2.16  100%  3,855
continuous+chunked(256)    627         94      59       454      10.7  19.4      19.4          2.20  100%  3,855
```

## Caveats

* The cost model is stylised (milliseconds chosen to resemble a mid-sized
  model on a single accelerator). Absolute numbers are not predictions;
  the *ordering* of strategies and the shape of the trade-offs are the point.
* Admission is first-come-first-served with a conservative
  `prompt + output` KV reservation. Real engines allocate KV blocks lazily
  and preempt or swap when they run out, which lets them pack more
  sequences at the cost of occasional recomputation.
* The dynamic batcher fires on size or delay and then runs to completion;
  Triton-style preferred sizes and priority levels are not modelled.
