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

**Contents:** [Setup](#setup) · [Quick start](#quick-start) · [Flags](#flags) ·
[Size ladder](#the-size-ladder) · [Corpus mode](#real-text-corpus-mode) ·
[Reading the summary table](#reading-the-summary-table) ·
[Prompt design](#prompt-design-for-speed-testing) · [Plots](#plots) ·
[Hardware (M4/MLX/ANE)](#hardware-what-runs-prefill-and-decode-on-this-m4) ·
[Gotchas](#gotchas-the-harness-handles-or-that-you-should-know) ·
[Reproducing](#reproducing--extending) · [Baseline results](#baseline-results)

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
python3 bench.py --sizes "64,128,256,512,1024,2048,3072,3900" -n 3 --json-out results/baseline.json
```

Each run prints one trace line; the run ends with a markdown summary table.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--host` | `http://localhost:11434` | Ollama base URL |
| `--model` | `gemma4:12b` | Model tag to benchmark |
| `--prompt` | fixed default | Prompt for single-prompt mode (ignored with `--sizes`) |
| `--endpoint` | `generate` | `generate` — `/api/generate`, or `chat` — `/api/chat` |
| `-n` | 5 | Measured runs per prompt/size |
| `--warmup` | 1 | Unmeasured runs first, to pay the model-load cost |
| `--temperature` | 0.0 | Sampling temperature (0 = stable, repeatable runs) |
| `--num-predict` | 128 | Max output tokens per run |
| `--think` | off | Keep the model's reasoning stream on (see below) |
| `--num-ctx` | server default | Override the context window (see below) |
| `--sizes` | unset | Comma-separated ladder of prompt sizes in **exact tokens** (calibrated via the tokenizer oracle) |
| `--corpus` | unset | File to build prompts from real text instead of the synthetic filler (see corpus mode) |
| `--json-out` | unset | Write raw per-run results + summary to a JSON file |
| `--no-stream` | off | Benchmark a single non-streaming request (no TTFT possible) |
| `--prompt-cache` | `vary` | `vary`: unique run id → server prefix-cache never hits. `fixed`: identical prompt each run → runs 2+ hit the cache |
| `-v` | off | Per-run output text snippets |

### The size ladder

```bash
python3 bench.py --sizes "64,128,256,512,1024,2048,3072,3900" -n 3
```

Each size builds a prompt of filler sentences (varied vocabulary, so the tokenizer
spread is realistic) plus a fixed listing task at the end. Because the task is the
same at every size, generation length is comparable — the listing task fills the
`--num-predict` cap (`done=length`), so the decode rate is measured over a
consistent 128 tokens.

**Sizes are exact tokens (±1).** Before measuring, the harness calibrates each rung
against the *server's own tokenizer*: the Ollama server acts as a tokenizer oracle
(a probe with `num_predict: 1` returns `prompt_eval_count` for any text). The
calibrator finds the filler word count whose measured count lands on the target,
then pads with one-token words to land exactly. Probes share the prompt-prefix
cache with each other, so calibrating a rung costs roughly one prefill, not many.

### Real-text corpus mode

```bash
python3 bench.py --corpus path/to/file.txt --sizes "128,512,2048" -n 3
```

Builds prompts by sampling a contiguous prefix of your own text (still ending in
the fixed task, so decode length stays comparable) and calibrates it to the exact
same token targets with the same oracle — prefill/TTFT measured on *real* content
rather than synthetic filler. (`--corpus` alone runs the default ladder over the
file.)

### Reading the summary table

| column | meaning |
|---|---|
| `target tok` | the size you asked for |
| `measured tok` | median real prompt tokens per Ollama's count (with exact calibration: == target) |
| `TTFT med / p95` | request→first token; p95 across runs |
| `tok/s server` | Ollama's accounting: eval_count / eval_duration |
| `tok/s steady` | client-side: (tokens−1) ÷ (last token − first token) |
| `p-eval tok/s` | prefill rate: prompt_eval_count / prompt_eval_duration |
| `gap mean / p95` | inter-token arrival spacing |
| `p-eval med` | median prompt-eval (prefill) duration |
| `wall` | total time spent on this row's runs |

Sanity rule of thumb: TTFT ≈ p-eval + ~100–200 ms of fixed overhead.

## Prompt design for speed testing

For *speed* benchmarking the prompt is an instrument, not a question — everything
about it exists to control exactly one variable. The principles this harness
implements, and why:

1. **Size in tokens, counted by the server.** Never "1,000 words" — token counts
   are what the compute cost follows, and they're tokenizer-specific. The harness
   calibrates every rung against Ollama's own `prompt_eval_count` (a
   `num_predict: 1` probe acts as a tokenizer oracle), so targets are exact
   (±1 token; the baseline lands 0 tokens off across 24 runs).
2. **Filler must be natural, varied-vocabulary text.** Repeated single words
   degenerate (the tokenizer merges runs into long tokens, so "1,000 words" may
   be ~100 tokens, and attention patterns are unrealistic); lorem ipsum clusters
   words into atypical sizes. Repeating a natural sentence spreads across the
   vocabulary like real text — and repeating it makes token count linear in
   repeats, which is what the calibrator solves against.
3. **A fixed task at the tail separates prefill from decode.** The same short
   instruction ends every prompt, and a *listing* task is chosen deliberately:
   it reliably fills the `--num-predict` cap (`done=length`), so every run
   decodes the same number of tokens. TTFT then isolates prompt size, and tok/s
   is measured over a constant decode budget. (A "what color is the sky?" task
   was rejected — it stopped after 9 tokens, too few to average a rate over.)
4. **Defeat the prefix cache deliberately — and know its failure modes.** Ollama
   reuses KV for prompt prefixes, so repeated identical prompts get nearly-free
   prompt evals. Every measured run gets a unique mixed-hex buster with pad-count
   compensation (see the gotcha below — the new engine's matcher can *skip*
   short divergent regions). Cache states are also legitimate subjects of
   measurement: `--prompt-cache fixed` measures the warm path, `ollama stop`
   before a run measures cold.
5. **Prefer real text to be sure, verify the proxy otherwise.** The synthetic
   ladder was cross-checked against real code (`--corpus bench.py`): prefill
   within ~2% at equal token counts. If your production prompts are prose vs
   code, spot-check with `--corpus` — the cost of being wrong is small but
   non-zero.
6. **Hygiene beats cleverness.** temperature 0 (or fixed seed), a warmup run,
   ≥3–5 measured runs reported as median + p95, one invocation per clean
   environment (back-to-back invocations can cache-hit on the previous one), and
   no other clients sharing the server while benchmarking.

### Plots

Per-run scatter points with least-squares trendlines (R² in the legend), with the
best simple model per plot chosen by R² comparison. Regenerate all figures with
`python3 make_plots.py`; the annotated page is `results/plots.html`.

The prompt-size plots include three series: **gemma4:12b (dense, blue)**,
the real-code corpus (orange), and **qwen3-coder:30b (3.3B-active MoE, green)** —
the MoE sits below the dense model on TTFT and above it on decode/prefill
everywhere.

**TTFT vs prompt size** — quadratic (R² 0.9997) ≈ linear (0.9997) in practice:
≈ 7.8 ms/token with mild upward curvature. Small rungs sit slightly above the
line on the fixed-overhead floor. The MoE tracks the same shape at ~2.9 ms/token:

![TTFT vs prompt size: linear fit ≈ 7.8 ms per prompt token](results/plot-ttft-vs-prompt.svg)

**Prefill rate vs prompt size** — the quadratic genuinely wins here (R² 0.965 vs
0.876 linear): the rate declines from ~157 to ~131 tok/s as context grows. Log,
exponential, and amortized-overhead models fit worse (R² 0.56–0.93), and an
asymptote model (a + b/x) loses too (0.60) — the decline is slow and linear in
tokens, not a 1/x overhead effect:

![Prefill rate vs prompt size: nearly flat above 150 tokens](results/plot-prefill-vs-prompt.svg)

**Decode rate vs prompt size** — small linear drift (−0.001 tok/s per token ≈
−4 tok/s across the full 64→3900 range): prompt length taxes TTFT far more than
throughput. Higher-order fits score similar R² (0.49–0.66) by fitting run-order
jitter — on a nearly-flat line R² measures noise, not signal. The MoE series is
likewise flat, at ~32–40 tok/s:

![Decode rate vs prompt size: no trend](results/plot-decode-vs-prompt.svg)

**Decode rate vs response size** — slight positive linear slope (+0.019 tok/s
per token, bootstrap 95% CI [+0.002, +0.034], n=12): longer generations amortize
per-run overhead better. Everywhere else response length is held fixed at 128
tokens by design:

![Decode rate vs response size: slight positive slope](results/plot-decode-vs-response.svg)

## Hardware: what runs prefill and decode on this M4

- **Both stages run on the M4's GPU** (Metal compute over unified memory). This
  Ollama (0.31) serves `gemma4:12b` through its **MLX engine** on Apple Silicon —
  the server log shows `MLX request scheduler` at load — with tokenization, the
  chat template, and host-side sampling on the CPU. `ollama ps` reports `100% GPU`
  (all layers offloaded; the fallback would be partial CPU layers, never another
  accelerator).
- **Prefill is compute-bound** — the whole prompt is a batched matrix product —
  which is why its rate (≈130–157 tok/s) barely cares about request size.
- **Decode is memory-bandwidth-bound** — every step streams the model weights
  from unified memory. A base M4 has ~120 GB/s, giving a naive single-stream
  roofline of 120 ÷ 7.7 GB ≈ **15.6 tok/s** for this 7.7 GB model — yet we
  measured 17.9–24.4 tok/s, because the server log shows **speculative decoding
  running** (gemma4 ships embedded draft weights; Ollama uses shared
  verification: ~5.6 tokens drafted per step, ~3 accepted, acceptance 0.54 —
  several tokens per weight-streaming pass beats the roofline by ~1.5×).

### The Neural Engine (ANE): not used — and unlikely to help here

Neither Ollama, llama.cpp, nor MLX touches the M4's 16-core ANE. llama.cpp has no
ANE backend (tracking issue ggml-org/llama.cpp#10453, open since Nov 2024);
Ollama's Core ML request (#3898) has been open since 2024; MLX explicitly refuses
ANE support ("closed source API" — ml-explore/mlx#18). Structurally, the ANE is
not reachable by op-dispatch at all: it executes only Core ML *compiled graphs*
(static shapes, context length baked in at conversion, FP16 compute, ~2 GB
per-program weight cap), so there is no "low-level" hook for an inference runtime
to grab.

Could a fork still use it? Measured reality says it wouldn't win decode: the ANE
shares unified memory with the GPU but reaches only ~44–70% of the GPU's
effective bandwidth, and decode is exactly the bandwidth-bound phase — measured
ANE decode is roughly **half** GPU decode on Apple Silicon (e.g. Qwen3-8B 4-bit:
15 tok/s ANE vs 30 tok/s GPU). ANE *prefill* can beat the GPU (batching amortizes
weight reads — one study shows ~25% faster prefill at batch 256), and hybrid
ANE+GPU inference raises total achieved bandwidth slightly — but this harness's
single-stream chat workload is the ANE's losing case. Apple's own research PR on
the llama.cpp repo concluded: "on mac, ANE is slower than Metal; on iPhone, ANE
can speed up prefill while reducing power usage."

### Raising the working-set cap temporarily

The budget that refused the 27B model comes from Metal's
`recommendedMaxWorkingSetSize` — ~66–75% of physical RAM (here: 15.5 GiB usable of
24 GB after Ollama's 512 MiB reserve; that's the "only 15.5 GiB" in the load
error). It is *recommended*, not hard-wired, and macOS exposes a runtime tunable
for exactly it (macOS 14+; key was `debug.iogpu.wired_limit` on Ventura):

```bash
sudo sysctl iogpu.wired_limit_mb=20480   # MiB; raises the cap to ~20 GiB
sysctl iogpu.wired_limit_mb              # verify (0 = system default heuristic)
sudo sysctl iogpu.wired_limit_mb=0       # revert immediately (also reset by reboot)
```

Raising it *does* raise the value Ollama reads (its budget = that minus its 512 MiB
reserve), so the 18.1 GiB qwen3.8:27b passes the load check on this 24 GB machine
at 20480 — reload the model afterward (`ollama stop qwen3.8:27b`; next load
re-queries the device). The setting is **not persistent**: it resets at reboot.
Safety notes: stay at ≤ 21504 on a 24 GB machine (22000+ has produced GPU-driver
panics with large models); leave ~4 GiB for macOS; while raised, the machine has
less headroom against memory pressure — expect sluggishness during a benchmark.
Free-RAM still matters at load: the scheduler bounds by *available* memory too,
so keep big apps closed while the cap is raised.

### More optimized builds / forks — what would actually move the numbers

Already present in this build (no fork needed):
- **Speculative decoding with the embedded draft** (above) — the biggest lever,
  already on; `PARAMETER draft_num_predict` tunes it (0 disables).
- **Flash attention** (`OLLAMA_FLASH_ATTENTION`) and **KV-cache quantization**
  (`OLLAMA_KV_CACHE_TYPE=q8_0`, needs FA): halve KV memory → mainly helps
  long-context prefill/decode and bigger `num_ctx`; our baseline ran defaults.
- **The MLX engine itself**: independent M4 benchmarks (M4 Pro, Qwen 7B-class
  4-bit) put MLX ~15–25% ahead of llama.cpp-Metal on decode, sometimes behind on
  TTFT — Ollama now ships MLX on Apple Silicon by default, which this install
  uses. LM Studio hot-swaps both engines and can compare on your exact model.

Where a fork could plausibly gain more:
- **GPU kernel work**: shape-specialized/fused Metal kernels (llama.cpp ships
  these continuously; Ollama's fused-MLX-ops work measured ~11% on gemma4-class
  models).
- **Hybrid ANE+GPU**: running both devices together measurably raises aggregate
  bandwidth (164 vs 156 GB/s GPU-only in one study) — research-grade today via
  Core ML conversion projects (ANEMLL), not something to build from Ollama.
- The practical ceiling to keep in mind: decode is bandwidth-bound, so on a base
  M4 the gains from any fork cap at roughly what speculative decoding already
  buys — the chip's 120 GB/s, not the silicon's 38-TOPS figure, is what limits
  tokens per second.

## Gotchas the harness handles (or that you should know)

- **Model load skews the first request.** A cold server pays 5–10 s loading the
  model before the first token. `--warmup 1` (default) pays that cost in an
  unmeasured run. If the model has been evicted (Ollama unloads after
  `OLLAMA_KEEP_ALIVE`, default 5 min), TTFT for the *first* request includes the
  reload — that's real user experience, but not decode performance, so warm up first.
  For a fully clean run, `ollama stop <model>` first (evicts model *and* prompt cache).
- **Ollama caches prompt prefixes (KV).** Sending the identical prompt twice makes
  the second prompt-eval nearly free → artificially low TTFT. Every measured run is
  given a unique buster (`--prompt-cache vary`), so each pays the true cost; use
  `--prompt-cache fixed` to *study* the cache. Two more traps the harness navigates:
  back-to-back invocations can cache-hit on the *previous* invocation's prompts
  (wait out the 5-min keep-alive or `ollama stop` first), and other clients using
  the same server corrupt in-flight benchmarks — the harness retries transient
  5xx, but check `~/.ollama/logs/server.log` for `/v1/*` traffic from other
  processes when numbers look odd.
- **The engine's prefix matcher skips divergent tokens.** On Ollama 0.31, prompts
  differing only in a *short* head region (a single common letter, or even 8
  same-category digits) are reported as ~fully cached even though their token
  sequences differ there — the matcher absorbs the divergence. That's why the
  busters are mixed hex (genuinely diverges) with pad-count compensation to keep
  exact totals, and why the per-run `cached` count in the trace is worth a glance:
  it should sit near the template level (~4–12).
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
# Another model (the MoE needs the raised wired-limit cap on 24 GB — §Hardware):
python3 bench.py --model qwen3-coder:30b -n 3
# Real-text prefill measurement:
python3 bench.py --corpus some_doc.txt --sizes "128,512,2048" -n 3
```

Raw per-run data (every trace field, every gap) is in the `--json-out` file, with
aggregated summary rows included in the same JSON; `results/plots.html` renders
the per-run scatter plots, and `python3 make_plots.py` regenerates it from the
JSON files in `results/`.

---

# Baseline results

Machine: **Apple M4, 24 GB RAM** · Ollama 0.31 with VRAM-based default context **4096**, MLX engine on Metal GPU ·
model `gemma4:12b` (12.4B, nvfp4 quant, 7.7 GB, max context 256K) · `think: false`,
`temperature 0`, `num_predict 128`, streaming, prefix-cache defeated (unique hex
busters, pad-compensated), model freshly unloaded + 1 warmup. 2026-12-18.

8 sizes × 3 runs = 24 measured runs, every rung calibrated to land on its target
token count exactly:

| target tok | measured tok | n | TTFT med (ms) | TTFT p95 (ms) | tok/s server | tok/s steady | p-eval tok/s | gap mean (ms) | gap p95 (ms) | p-eval med (ms) | wall (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 64 | 3 | 510.5 | 511.3 | 24.4 | 24.6 | 157.2 | 39.3 | 102.8 | 407.1 | 16.5 |
| 128 | 128 | 3 | 976.0 | 986.7 | 21.4 | 21.6 | 152.3 | 46.3 | 128.8 | 840.2 | 20.5 |
| 256 | 256 | 3 | 1854.2 | 1855.8 | 22.0 | 22.4 | 150.8 | 44.6 | 123.2 | 1697.8 | 22.6 |
| 512 | 512 | 3 | 3632.3 | 3924.4 | 20.4 | 20.8 | 149.2 | 47.4 | 128.7 | 3432.6 | 29.2 |
| 1024 | 1024 | 3 | 7501.6 | 7840.6 | 21.1 | 22.3 | 143.6 | 44.8 | 119.8 | 7130.5 | 39.9 |
| 2048 | 2048 | 3 | 15903.9 | 16014.0 | 19.9 | 21.6 | 134.2 | 45.2 | 128.3 | 15260.1 | 64.7 |
| 3072 | 3072 | 3 | 23944.1 | 24063.2 | 20.0 | 21.2 | 130.5 | 47.6 | 133.1 | 23541.4 | 90.0 |
| 3900 | 3900 | 3 | 30287.4 | 30825.5 | 17.9 | 19.4 | 131.3 | 50.4 | 134.5 | 29712.7 | 110.6 |

Max deviation from target across all 24 runs: **0 tokens** (each run lands exactly
on its target per Ollama's own `prompt_eval_count`).

Same run against **real code text** (`--corpus bench.py` — this repo's own source,
~430 lines of Python), 3 sizes × 3 runs:

| target tok | measured tok | TTFT med (ms) | tok/s steady | p-eval tok/s | p-eval med (ms) |
|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 973.0 | 21.3 | 151.0 | 847.5 |
| 512 | 512 | 3669.6 | 20.6 | 148.4 | 3450.6 |
| 2048 | 2048 | 15486.1 | 17.5 | 136.7 | 14987.1 |

Real code prefills within ~2% of the synthetic filler at the same token count —
the synthetic ladder is a fair proxy for TTFT on this tokenizer.

### Second model: qwen3-coder:30b (MoE) — same ladder, same methodology

`qwen3-coder:30b` (30.5B total / **3.3B active** per token, 18 GB nvfp4, MoE)
benchmarked identically (8 rungs × n=3, exact calibration, think handling via the
`/api/show` preflight — this model exposes no thinking capability, so no `think`
field is sent). Memory caveat: all 30B params stay resident (18 GB), so it only
fits under the raised cap — measured while the machine held **~0.2 GiB free**,
i.e. under worse memory pressure than the dense baseline, and still faster
everywhere:

| target tok | TTFT med (ms) | vs dense baseline | tok/s steady | p-eval tok/s |
|---:|---:|---:|---:|---:|
| 64 | 267 | 1.9× faster | 39.4 | 243 |
| 128 | 394 | 2.5× faster | 39.1 | 329 |
| 256 | 660 | 2.8× faster | 38.3 | 393 |
| 512 | 1,173 | 3.1× faster | 37.6 | 439 |
| 1024 | 2,527 | 3.0× faster | 37.0 | 406 |
| 2048 | 5,303 | 3.0× faster | 35.3 | 387 |
| 3072 | 8,321 | 2.9× faster | 32.8 | 370 |
| 3900 | 11,039 | 2.7× faster | 32.1 | 354 |

- Max deviation from target across all 24 runs: **0 tokens** (exact calibration
  transfers to other models via the server-oracle).
- **The active-parameter story, measured**: per-token weight streaming is ~3.3B
  params, not 30B, so decode runs 32–40 tok/s (dense gemma4: 18–25) and TTFT
  lands 2.7–3.1× lower at every rung — with identical memory residency cost
  (18 GB vs 7.7 GB weights; both must stay wired, only raised caps admit the MoE).
- **Prefill rate is non-monotonic for the MoE** — it *rises* from 243 to 439
  tok/s up to ~512 tokens (routing overhead amortizes over bigger batches)
  before the usual context-size decline to ~354. Dense models only decline.
- TTFT still scales ~linearly at ≈ **2.9 ms per prompt token** — the MoE
  bandwidth saving applies to prompt processing too.
- The plots now include the qwen3-coder series (`python3 make_plots.py`).

Raw data: `results/qwen3coder30b_ladder.json` (per-run).

### Second model at the edge: qwen3.8:27b (raised cap)

After `sudo sysctl iogpu.wired_limit_mb=20480` (cap → 20 GiB, server restarted to
re-query), the 29.7B nvfp4 model (~19 GB) **loads 100% GPU** and the harness
benchmarks it — calibration exact (`Δ+0`), preflight, retries, all paths proven
multi-model. But wiring ~19 GB on a 24 GB machine leaves ~0.1 GiB free, and the
numbers are **memory-thrash dominated**, not model speed:

| model | target tok | TTFT (ms) | p-eval tok/s | decode tok/s |
|---|---:|---:|---:|---:|
| qwen3.8:27b (64-tok rung, run 1 after load) | 64 | 14,267 | 26 | 0.4 |
| qwen3.8:27b (steady state) | 64 | 4,224 | 67 | 0.4 |

Decode at 0.4 tok/s is system thrash (weights re-streamed while macOS pages out
under 0.1 GiB free), not the model's speed — representative 27B numbers need a
machine whose working-set budget comfortably exceeds the model (M4 Pro/Max, or
≥32 GB RAM). The sysctl is runtime-only: revert with
`sudo sysctl iogpu.wired_limit_mb=0` or reboot.

Raw data: `results/qwen38_smoke.json` (per-run).

### Results at a glance

Same exact-token ladder, n=3, think off, one invocation each:

| model | params total/active | weights | TTFT @64 | TTFT @3900 | decode | prefill |
|---|---|---:|---:|---:|---:|---:|
| **qwen3-coder:30b** (MoE) | 30.5B / **3.3B** | 18 GB¹ | **267 ms** | **11.0 s** | **32–40 tok/s** | **243–439 tok/s** |
| gemma4:12b (dense) | 12.4B / dense | 7.7 GB | 511 ms | 30.3 s | 18–25 tok/s | 131–157 tok/s |
| qwen3.8:27b (dense, at the memory edge) | 29.7B / dense | 19 GB | 4.2–14 s | not measurable | 0.4 tok/s (thrash) | 26–67 tok/s |

¹ only fits under the raised wired-limit cap (§Hardware). The dense 27B's strong
community reputation assumes machines with ≥32 GB — on this 24 GB base M4 the
MoE wins on every axis, measured.

### Model comparison — eight ladders, one methodology

Every model below ran the same exact-token ladder (n=3, think off via the
`/api/show` preflight, prefix-cache defeated) on this 24 GB base M4:

| model | arch / active | weights | TTFT @64 | TTFT @3900 | decode tok/s | prefill tok/s | notes |
|---|---|---:|---:|---:|---:|---:|---|
| **qwen3-coder:30b** | MoE 30.5B / **3.3B** | 18 GB¹ | **267 ms** | **11.0 s** | **31–40** | **242–439** | best all-round |
| **gpt-oss:20b** | MoE 20B / **3.6B** | 13 GB | —² | 10.7 s | 21–26 | 289–424 | robust tool caller |
| **qwen3.5:9b** | dense 9B / dense | 7.6 GB | 449 ms | 18.9 s | 17–27 | 176–240 | best small dense |
| qwen3:8b | dense 8B / dense | 5.2 GB | 301 ms | 20.7 s | 15–19 | 174–216 | smallest |
| gemma4:12b | dense 12.4B / dense | 7.7 GB | 511 ms | 30.3 s | 18–25 | 131–157 | this repo's baseline |
| gemma3:12b | dense 12.2B / dense | 8.2 GB | 577 ms | 31.0 s | 10–13 | 110–127 | older arch |
| qwen2.5-coder:14b | dense 14B / dense | 9.0 GB | 306 ms | 37.9 s | 10–12 | 103–214 | legacy coder, slow decode |
| deepseek-r1:14b | dense 14B / dense | 9.0 GB | 574 ms | 40.2 s | 9–11 | 94–115 | reasoning distill; slowest |

¹ MoE weights are all-resident (only the *reads* are per-token) — qwen3-coder
and gpt-oss need the raised wired-limit cap on 24 GB (§Hardware). ² gpt-oss's
harmony template alone measures ~91 tokens, so its ladder starts at 128
(the harness skips rungs below a model's template floor and says so).

**What the table says:**
- **MoE wins on speed at similar-or-better capability.** The two A3B-class MoEs
  deliver the fastest TTFT at every rung and 22–40 tok/s decode — roughly
  matching community reports of their agentic quality — while dense 14B-class
  models crawl at 9–12 tok/s (each output token streams the full 9 GB).
- **TTFT at 3900 tokens ranks identically to decode** — prefill is per-token
  work too, so bandwidth-bound decode and compute-bound prefill both scale with
  *active* (MoE) or *total* (dense) parameters.
- **gemma3:12b ≈ 40% slower than gemma4:12b** on this engine at equal size —
  architecture, not just size, decides speed.
- **qwen2.5-coder:14b's reputation for coding quality doesn't help throughput**:
  legacy dense 14B at 10–12 tok/s means an agent turn is 3–4× slower than with
  qwen3-coder at better quality.
- **gpt-oss starts at a 91-token template floor** (harmony format) — real-world
  prompts dwarf this, but it's why its smallest rung is 128.

### Why "smaller total" ≠ faster: the per-token byte bill

Decode speed on this bandwidth-bound chip follows the bytes streamed per token —
**active params × quant size**, not total params:

| model | bytes/token | roofline | measured decode |
|---|---:|---:|---:|
| qwen3.5:9b — dense, all 9.7B read | 7.6 GB | ~16 tok/s | 17–27 ✓ |
| qwen3-coder:30b — MoE, 3.3B active read | ~2.0 GB | ~60 tok/s | 31–40 ✓ |

Every weight stays resident either way (total params set the *memory* bill), but
each generated token only *reads* the routed experts — so the 30B MoE does ~3.7×
less memory traffic per token than the 9B dense model, and prefill gets the same
discount (each prompt token also flows through the active experts only). Among
*dense* models the ordering does track file size, with two modifiers: quantization
(qwen3.5:9b's larger embedding share costs it 7.6 GB/token — the same as gemma4's
7.7 despite fewer params) and speculative decoding (gemma4's embedded MTP draft
lifts it ~1.5× past its roofline). MoE rooflines are loose (shared experts and
routing granularity add traffic) but the measured ordering holds.

Raw data: `results/*_ladder.json` (per-run, one file per model);
`python3 make_plots.py` renders every model as a series.

### How TTFT scaled with prompt length

- **Linear above ~150 tokens, with mild curvature**: TTFT grows at **≈ 7.8 ms
  per prompt token** (quadratic R² 0.99973 vs linear 0.99966) — the reciprocal of
  the prefill rate, which itself declines from ~157 to ~131 tok/s as the context
  grows.
- **Small prompts sit on a ~430 ms fixed floor**: request RTT, chat template
  processing, and the first decode tick (64 tokens: 510 ms TTFT, of which 407 ms
  is prompt eval).
- **Decode speed is unaffected by prompt length** at this context size: steady
  tok/s stays 17–25 tok/s from 64-token to 3900-token prompts. (Expect degradation
  only when the *context* grows enough to stress KV-cache memory — not tested here
  since the server caps at 4096 by default.)
- Practical takeaway: on this machine, **prompt size, not output, is what moves
  first-token latency** — a 1K-token prompt costs ~7.5 s before the first token at
  the default context, while each extra output token costs ~45 ms.

Raw data: `results/baseline.json`, `results/qwen3coder30b_ladder.json`,
`results/corpus_benchpy.json`, and `results/qwen38_smoke.json` (per-run).