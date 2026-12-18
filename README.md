# ollama-bench — TTFT & tok/s harness for a local Ollama server

A dependency-free Python benchmark (`bench.py`, stdlib only, Python 3.10+) that measures,
against a locally running [Ollama](https://ollama.com) server:

- **TTFT** — time from request send to the first streamed token
  (and a separate *visible-token* TTFT when the model's `--think` stream is on)
- **Tokens per second** — three flavors: the server's own decode accounting
  (`eval_count / eval_duration`), the client-side *steady* decode rate, and the
  *end-to-end* rate (TTFT included)
- **Inter-token latency** — mean and p95 gap between streamed tokens
- **Prompt-eval (prefill) rate** — `prompt_eval_count / prompt_eval_duration`
- An 8-point **prompt-length ladder** for measuring how TTFT scales with prompt size

Baseline results on this machine are in [Baseline results](#baseline-results) below.

---

## Setup

```bash
# Ollama must be running (menu bar app or `ollama serve`), with your model pulled:
ollama list

# That's it — no pip installs. bench.py uses only the Python standard library.
python3 --version          # 3.10+ (verified on 3.13)
```

## Quick start

```bash
# Single prompt, 5 runs, one warmup (default model gemma4:12b):
python3 bench.py -n 5

# The full 8-size TTFT ladder (default sizes below):
python3 bench.py --sizes "8,32,128,512,1024,2048,3072,3900" -n 3 --json-out results/baseline.json
```

Each run prints one trace line; the run ends with a markdown summary table.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `http://localhost:11434` | Ollama base URL |
| `--model` | `gemma4:12b` | Model tag to benchmark |
| `--prompt` | fixed default | Prompt for single-prompt mode (ignored with `--sizes`) |
| `--endpoint` | `generate` | `generate` (\`/api/generate\`) or `chat` (\`/api/chat\`) |
| `-n` | 5 | Measured runs per prompt/size |
| `--warmup` | 1 | Unmeasured runs first, to pay the model-load cost |
| `--temperature` | 0.0 | Sampling temperature (0 = stable, repeatable runs) |
| `--num-predict` | 128 | Max output tokens per run |
| `--think` | off | Keep the model's reasoning stream on (see below) |
| `--num-ctx` | server default | Override the context window (see below) |
| `--sizes` | unset | Comma-separated ladder of approximate prompt sizes in **tokens** |
| `--json-out` | unset | Write raw per-run results + summary to a JSON file |
| `--no-stream` | off | Benchmark a single non-streaming request (no TTFT possible) |
| `--prompt-cache` | `vary` | `vary`: unique run id → server prefix-cache never hits. `fixed`: identical prompt each run → runs 2+ hit the cache |
| `-v` | off | Per-run output text snippets |

### The size ladder

```bash
python3 bench.py --sizes "8,32,128,512,1024,2048,3072,3900" -n 3
```

Each size builds a prompt of filler sentences (varied vocabulary, so the tokenizer
spread is realistic) plus a fixed listing task at the end. Because the task is the
same at every size, generation length is comparable — the listing task fills the
`--num-predict` cap (`done=length`), so the decode rate is measured over a
consistent 128 tokens.

Sizes are **approximate tokens**; the true count depends on the model's tokenizer.
That's fine: every run records Ollama's own `prompt_eval_count`, and the summary
table reports the **measured** token count next to the target.

### Reading the summary table

| column | meaning |
|---|---|
| `target tok` | the size you asked for |
| `measured tok` | median real prompt tokens per Ollama's count |
| `TTFT med / p95` | request→first token; p95 across runs |
| `tok/s server` | Ollama's accounting: eval_count / eval_duration |
| `tok/s steady` | client-side: (tokens−1) ÷ (last token − first token) |
| `p-eval tok/s` | prefill rate: prompt_eval_count / prompt_eval_duration |
| `gap mean / p95` | inter-token arrival spacing |
| `p-eval med` | median prompt-eval (prefill) duration |
| `wall` | total time spent on this row's runs |

Sanity rule of thumb: TTFT ≈ p-eval + ~100–200 ms of fixed overhead.

## Gotchas the harness handles (or that you should know)

- **Model load skews the first request.** A cold server pays 5–10 s loading the
  model before the first token. `--warmup 1` (default) pays that cost in an
  unmeasured run. If the model has been evicted (Ollama unloads after
  `OLLAMA_KEEP_ALIVE`, default 5 min), TTFT for the *first* request includes the
  reload — that's real user experience, but not decode performance, so warm up first.
- **Ollama caches prompt prefixes (KV).** Sending the identical prompt twice makes
  the second prompt-eval nearly free → artificially low TTFT. The harness prepends
  a unique id to every run (`--prompt-cache vary`) so each run pays the true cost.
  Use `--prompt-cache fixed` if you want to *study* the cache effect.
- **`cache 4–6` in the trace is normal.** The chat template's opening tokens are
  always cached across requests; that's the template header, not your prompt.
- **Context window.** This server defaults to a 4096-token context
  (VRAM-based: 24 GB machine). The ladder's top size (3900) fits, barely.
  For larger prompts pass `--num-ctx 8192` (or higher — the model supports up to
  256K) and watch memory; the server *silently truncates* prompts that don't fit,
  and bench.py prints a warning when a size won't fit.
- **Thinking models.** `gemma4:12b` streams reasoning tokens by default. For clean
  numbers the harness sends `think: false` unless you pass `--think`. With `--think`,
  TTFT includes the first *thinking* token, and a separate *visible* TTFT (first
  user-visible token) is recorded.
- **Bursty token delivery.** GPU batching delivers tokens in clumps: gaps of 0.1 ms
  followed by ~150 ms hiccups. That's why the table reports gap **mean** (matches
  1/tok-s) and **p95** (worst-case spacing) rather than the median.

## Reproducing / extending

```bash
# Compare endpoints:
python3 bench.py --endpoint chat -n 3
# Compare streaming vs not:
python3 bench.py --no-stream -n 3
# Higher context ladder (bigger VRAM footprint):
python3 bench.py --sizes "1024,2048,4096,8192" --num-ctx 16384 -n 3
# With thinking on (TTFT now includes first reasoning token):
python3 bench.py -n 3 --think
# Another model:
python3 bench.py --model qwen3.8:27b --sizes "8,32,128,512,1024,2048,3072,3900" -n 3
```

Raw per-run data (every trace field, every gap) is in the `--json-out` file;
`results/baseline_summary.json` holds the aggregated summary rows.

---

# Baseline results

Machine: **Apple M4, 24 GB RAM** · Ollama with VRAM-based default context **4096** ·
model `gemma4:12b` (12.4B, nvfp4 quant, 7.7 GB, max context 256K) · `think: false`,
`temperature 0`, `num_predict 128`, streaming, prefix-cache defeated, 1 warmup.
2026-12-18.

8 sizes × 3 runs = 24 measured runs:

| target tok | measured tok | n | TTFT med (ms) | TTFT p95 (ms) | tok/s server | tok/s steady | p-eval tok/s | gap mean (ms) | gap p95 (ms) | p-eval med (ms) | wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 43 | 3 | 599.2 | 628.4 | 19.4 | 19.7 | 95.2 | 49.9 | 144.7 | 451.7 | 20.9 |
| 32 | 54 | 3 | 624.1 | 651.3 | 18.6 | 18.8 | 110.3 | 52.4 | 141.0 | 483.0 | 21.9 |
| 128 | 143 | 3 | 1289.9 | 1492.2 | 21.7 | 22.1 | 124.9 | 45.0 | 132.9 | 1145.0 | 21.2 |
| 512 | 500 | 3 | 3692.3 | 3845.6 | 18.9 | 19.3 | 148.0 | 50.0 | 145.3 | 3379.2 | 30.2 |
| 1024 | 974 | 3 | 7447.3 | 7471.2 | 20.0 | 20.8 | 136.6 | 49.6 | 138.6 | 7144.4 | 41.3 |
| 2048 | 1930 | 3 | 15372.4 | 15465.5 | 19.6 | 21.2 | 131.0 | 48.1 | 129.0 | 14727.8 | 64.4 |
| 3072 | 2882 | 3 | 21790.7 | 21959.9 | 21.1 | 22.0 | 134.4 | 45.6 | 120.6 | 21443.9 | 82.1 |
| 3900 | 3653 | 3 | 27299.1 | 27924.3 | 19.9 | 21.5 | 136.4 | 46.4 | 124.9 | 26780.0 | 100.2 |

### How TTFT scaled with prompt length

- **Linear once past the small sizes**: from 143 → 3653 measured tokens, TTFT grows
  almost exactly linearly at **≈ 7.5 ms per prompt token** — the reciprocal of the
  prefill rate (≈ 130–150 tok/s).
- **Small prompts are dominated by a fixed ~450 ms floor**: request RTT, chat
  template processing, and the first decode tick. Sizes 8→54 tokens differ by only
  25 ms of TTFT.
- **Decode speed is unaffected by prompt length** at this context size: steady
  tok/s stays 19–22 tok/s from 43-token to 3653-token prompts. (Expect degradation
  only when the *context* grows enough to stress KV-cache memory — not tested here
  since the server caps at 4096 by default.)
- **Prefill rate dips at very small sizes** (95–110 tok/s) — fixed overheads are
  spread over few tokens; the stable prefill rate is ~135 tok/s.
- Practical takeaway: on this machine, **prompt size, not output, is what moves
  first-token latency** — a 1K-token prompt costs ~7.5 s before the first token at
  the default context, while each extra output token costs ~50 ms.

Raw data: `results/baseline.json` (per-run), `results/baseline_summary.json` (aggregated).