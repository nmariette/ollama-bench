#!/usr/bin/env python3
"""Benchmark harness for a local Ollama server.

Measures time-to-first-token (TTFT), tokens per second, and inter-token
latency against a locally running Ollama instance (/api/generate or /api/chat),
with an optional prompt-length ladder for TTFT scaling tests.

Definitions:
  ttft            request send -> first streamed token (thinking or visible)
  ttft_visible    request send -> first *visible* (non-thinking) token
  server tps      Ollama's own accounting: eval_count / eval_duration
  client steady   decode-only rate: (tokens-1) / (last_token - first_token)
  client e2e      tokens / total wall time, TTFT included
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import random
import uuid
from collections import Counter
from dataclasses import asdict, dataclass

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:12b"
DEFAULT_PROMPT = "Summarize the water cycle in three sentences."
DEFAULT_SIZES = "64,128,256,512,1024,2048,3072,3900"

# Ladder filler: natural, varied-vocabulary sentences (better spread across the
# tokenizer than lorem ipsum or a single repeated word). Calibrated per rung
# against the server's own tokenizer, so ladder prompts hit their target token
# count exactly (see TokenOracle).
FILLER = (
    "The archive clerk catalogued every shipment on the manifest, noting dates, "
    "weights, and final destinations before the harbor lights came on."
)
# Fixed task appended at the end of every ladder/corpus prompt, so the
# generation task is identical at every prompt size. A listing task reliably
# fills the --num-predict cap (done=length) so the decode rate is measured over
# a consistent number of tokens; keep --num-predict meaningful.
TASK = "Then list as many distinct animals as you can, one per line, no commentary."

API = {"generate": "/api/generate", "chat": "/api/chat"}


def model_show(cfg: "Config") -> dict:
    """Query /api/show: capabilities list and the model's max context length."""
    req = urllib.request.Request(
        cfg.host + "/api/show",
        data=json.dumps({"model": cfg.model}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = _urlopen_with_retry(req, what="model preflight")
    with resp:
        d = json.loads(resp.read())
    caps = d.get("capabilities") or []
    max_ctx = None
    for k, v in (d.get("model_info") or {}).items():
        if k.endswith("context_length"):
            max_ctx = v
    return caps, max_ctx

LETTERS = "abcdefghijklmnopqrstuvwxyz"  # cache-buster building blocks
PAD_WORD = "a"  # pad words appended before TASK; each must be exactly one token

# Cache busters must (a) cost a KNOWN number of tokens and (b) genuinely
# diverge from every other request in the server's prefix cache. Ollama
# 0.31's new engine matcher skips up to ~8 divergent tokens when the
# surrounding prefix matches, so short busters get absorbed: single letters
# (1 token) and even same-category digit strings were reported as cached
# despite differing. A mixed hex uuid buster always genuinely diverges
# (verified: prompt_eval_cached_count stays at template level), but its
# token count varies 6-8. Design: calibrate with a fixed ALL-DIGIT buster U0
# (digits cost exactly one token each, so B0 is constant at 8),
# and for each measured run compensate with pads: pads_run = pads0 + B0 -
# B_u where B_u is the run buster's count, premeasured with a tiny probe.
# All-digit calibration buster: digits cost ~1 token each in every tokenizer
# seen so far, and it must cost MORE than any run buster (mixed hex up to ~10)
# so pad compensation never goes negative. Shares prefixes with probes.
CAL_BUSTER = "0000000000000000"

RETRY_ATTEMPTS = 8
RETRY_BACKOFF_S = 3


@dataclass
class Config:
    host: str = DEFAULT_HOST
    model: str = DEFAULT_MODEL
    prompt: str = DEFAULT_PROMPT
    endpoint: str = "generate"
    n: int = 5
    warmup: int = 1
    temperature: float = 0.0
    num_predict: int = 128
    think: bool = False
    num_ctx: int | None = None
    sizes: str | None = None
    corpus: str | None = None
    json_out: str | None = None
    no_stream: bool = False
    prompt_cache: str = "vary"  # vary | fixed
    think_supported: bool = False
    verbose: bool = False


@dataclass
class RunResult:
    prompt: str
    stream: bool
    ttft_ms: float | None
    ttft_visible_ms: float | None
    tokens_thinking: int
    tokens_response: int
    token_gaps_ms: list[float]
    total_time_ms: float
    eval_count: int
    eval_duration_s: float
    prompt_eval_count: int
    prompt_eval_cached_count: int
    prompt_eval_duration_s: float
    load_duration_s: float
    done_reason: str
    text: str
    thinking_text: str
    target_tokens: int | None = None  # ladder position when using --sizes

    @property
    def n_tokens(self):
        return self.eval_count or (self.tokens_thinking + self.tokens_response)

    @property
    def server_tps(self):
        if self.eval_count and self.eval_duration_s > 0:
            return self.eval_count / self.eval_duration_s
        return None

    @property
    def prefill_tps(self):
        if self.prompt_eval_count and self.prompt_eval_duration_s > 0:
            return self.prompt_eval_count / self.prompt_eval_duration_s
        return None

    @property
    def client_steady_tps(self):
        if self.ttft_ms is None or not self.token_gaps_ms:
            return None
        return (self.n_tokens - 1) / (sum(self.token_gaps_ms) / 1000)

    @property
    def client_e2e_tps(self):
        if self.ttft_ms is None or self.total_time_ms <= 0:
            return None
        return self.n_tokens / (self.total_time_ms / 1000)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="bench.py",
        description="Measure TTFT and tokens/sec against a local Ollama server.",
    )
    p.add_argument("--host", default=DEFAULT_HOST, help="Ollama base URL (default: %(default)s)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model tag (default: %(default)s)")
    p.add_argument("--prompt", default=DEFAULT_PROMPT, help="Prompt when not using the size ladder")
    p.add_argument("--endpoint", choices=("generate", "chat"), default="generate",
                   help="Which API endpoint to benchmark (default: %(default)s)")
    p.add_argument("-n", "--n", type=int, default=5, help="Runs per measured request (default: %(default)s)")
    p.add_argument("--warmup", type=int, default=1,
                   help="Unmeasured warmup runs first, to pay model load cost (default: %(default)s)")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="Sampling temperature (default: 0 for stable runs)")
    p.add_argument("--num-predict", type=int, default=128, help="Max output tokens per run (default: %(default)s)")
    p.add_argument("--think", action="store_true",
                   help="Leave the model's thinking/reasoning stream on (off by default)")
    p.add_argument("--num-ctx", type=int, default=None,
                   help="Override the server context window (default: server's own)")
    p.add_argument("--sizes", default=None,
                   help=f"Prompt-length ladder in exact tokens, comma-separated (default: {DEFAULT_SIZES})")
    p.add_argument("--corpus", default=None, metavar="FILE",
                   help="Build prompts from this text file instead of the synthetic filler "
                        "(still exact-token calibrated; use with --sizes)")
    p.add_argument("--json-out", default=None, help="Write raw per-run results to this JSON file")
    p.add_argument("--no-stream", action="store_true", help="Benchmark a non-streaming request instead")
    p.add_argument("--prompt-cache", choices=("vary", "fixed"), default="vary",
                   help="vary: rotate a unique marker into the prompt so the server's prefix cache never hits "
                        "(default). fixed: send the identical prompt every run (runs 2+ show cached prompt eval)")
    p.add_argument("-v", "--verbose", action="store_true", help="Per-run trace lines")
    args = p.parse_args(argv)
    return Config(**vars(args))


def build_payload(cfg: Config, prompt: str, stream: bool):
    options = {
        "temperature": cfg.temperature,
        "num_predict": cfg.num_predict,
    }
    if cfg.num_ctx is not None:
        options["num_ctx"] = cfg.num_ctx
    payload = {"model": cfg.model, "stream": stream, "options": options}
    if cfg.think or cfg.think_supported:
        payload["think"] = cfg.think  # models without thinking capability get no field
    if cfg.endpoint == "generate":
        payload["prompt"] = prompt
    else:
        payload["messages"] = [{"role": "user", "content": prompt}]
    return payload


def timed_request(cfg: Config, prompt: str) -> RunResult:
    """Run one request and time it. Streams NDJSON unless cfg.no_stream."""
    stream = not cfg.no_stream
    url = cfg.host + API[cfg.endpoint]
    payload = build_payload(cfg, prompt, stream)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    think_buf, text_buf = [], []

    if stream:
        t0 = time.perf_counter()
        prev_t = None
        ttft = None
        ttft_visible = None
        tokens_thinking = 0
        tokens_response = 0
        gaps = []
        try:
            resp = urllib.request.urlopen(req, timeout=None)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(f"{cfg.endpoint} returned HTTP {e.code}: {body}") from e
        with resp:
            meta = None
            for raw in resp:
                line = raw.strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if cfg.endpoint == "generate":
                    think_txt, vis_txt = chunk.get("thinking") or "", chunk.get("response") or ""
                else:
                    msg = chunk.get("message") or {}
                    think_txt, vis_txt = msg.get("thinking") or "", msg.get("content") or ""
                if chunk.get("done"):
                    meta = chunk
                    break
                now = time.perf_counter()
                if think_txt:
                    tokens_thinking += 1
                    think_buf.append(think_txt)
                    if ttft is None:
                        ttft = now - t0
                    if prev_t is not None:
                        gaps.append((now - prev_t) * 1000)
                    prev_t = now
                if vis_txt:
                    tokens_response += 1
                    text_buf.append(vis_txt)
                    if ttft is None:
                        ttft = now - t0
                    if ttft_visible is None:
                        ttft_visible = now - t0
                    if prev_t is not None:
                        gaps.append((now - prev_t) * 1000)
                    prev_t = now
        if meta is None:
            raise RuntimeError(f"{cfg.endpoint}: stream ended without a done chunk")
        return RunResult(
            prompt=prompt,
            stream=True,
            ttft_ms=ttft * 1000 if ttft is not None else None,
            ttft_visible_ms=ttft_visible * 1000 if ttft_visible is not None else None,
            tokens_thinking=tokens_thinking,
            tokens_response=tokens_response,
            token_gaps_ms=gaps,
            total_time_ms=(time.perf_counter() - t0) * 1000,
            eval_count=meta.get("eval_count", 0),
            eval_duration_s=meta.get("eval_duration", 0) / 1e9,
            prompt_eval_count=meta.get("prompt_eval_count", 0),
            prompt_eval_cached_count=meta.get("prompt_eval_cached_count", 0),
            prompt_eval_duration_s=meta.get("prompt_eval_duration", 0) / 1e9,
            load_duration_s=meta.get("load_duration", 0) / 1e9,
            done_reason=meta.get("done_reason", ""),
            text="".join(text_buf),
            thinking_text="".join(think_buf),
        )

    # Non-streaming: single JSON blob, token-level timing unavailable.
    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(req, timeout=None)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"{cfg.endpoint} returned HTTP {e.code}: {body}") from e
    with resp:
        meta = json.loads(resp.read())
    total_ms = (time.perf_counter() - t0) * 1000
    return RunResult(
        prompt=prompt,
        stream=False,
        ttft_ms=None,
        ttft_visible_ms=None,
        tokens_thinking=0,
        tokens_response=len(meta.get("response", "")) if cfg.endpoint == "generate" else 0,
        token_gaps_ms=[],
        total_time_ms=total_ms,
        eval_count=meta.get("eval_count", 0),
        eval_duration_s=meta.get("eval_duration", 0) / 1e9,
        prompt_eval_count=meta.get("prompt_eval_count", 0),
        prompt_eval_cached_count=meta.get("prompt_eval_cached_count", 0),
        prompt_eval_duration_s=meta.get("prompt_eval_duration", 0) / 1e9,
        load_duration_s=meta.get("load_duration", 0) / 1e9,
        done_reason=meta.get("done_reason", ""),
        text=meta.get("response", "") if cfg.endpoint == "generate"
        else (meta.get("message") or {}).get("content", ""),
        thinking_text=meta.get("thinking", "") if cfg.endpoint == "generate"
        else (meta.get("message") or {}).get("thinking", ""),
    )


def parse_sizes(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    sizes = []
    for tok in spec.split(","):
        s = int(tok.strip())
        if s <= 0:
            raise ValueError(f"size {s!r} must be a positive integer")
        sizes.append(s)
    return sorted(sizes)


def _urlopen_with_retry(req, what="request"):
    """POST with retries: background clients sharing the server cause transient
    5xx/refusals; back off and slip through the gaps instead of failing."""
    last_err = None
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return urllib.request.urlopen(req, timeout=None)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:200]
            if "requires" in body and "available" in body:
                raise RuntimeError(
                    f"{what}: the model will not load on this server — {body}. "
                    f"Hints: `ollama stop` other models, pass --num-ctx to shrink KV, "
                    f"or benchmark a smaller model/quant.") from e
            if e.code < 500:
                raise RuntimeError(f"{what} returned HTTP {e.code}: {body}") from e
            last_err = f"HTTP {e.code}: {body}"
        except OSError as e:
            last_err = str(e)
        print(f"[bench] {what} failed ({last_err}); retrying in {RETRY_BACKOFF_S}s "
              f"({attempt + 1}/{RETRY_ATTEMPTS})", file=sys.stderr)
        time.sleep(RETRY_BACKOFF_S)
    raise RuntimeError(f"{what} failed after {RETRY_ATTEMPTS} attempts: {last_err}")


class TokenOracle:
    """Uses the Ollama server itself as the tokenizer oracle.

    A probe request (non-streaming, num_predict=1, think off) returns
    prompt_eval_count for arbitrary text: exact token counts under the very
    template and serving stack the benchmark runs against. Probes share
    prompt-prefix cache with each other, so calibrating a run of N tokens
    costs roughly one prefill of N tokens, not N prefills.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.pool: list[str] = []
        self.probes = 0
        self._run_seq = 0

    def count(self, text: str) -> int:
        payload = build_payload(self.cfg, text, stream=False)
        payload["think"] = False
        payload["options"]["num_predict"] = 1
        req = urllib.request.Request(
            self.cfg.host + API[self.cfg.endpoint],
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        resp = _urlopen_with_retry(req, what="oracle probe")
        self.probes += 1
        with resp:
            meta = json.loads(resp.read())
        c = meta.get("prompt_eval_count")
        if not c:
            raise RuntimeError(f"oracle probe returned no prompt_eval_count: {str(meta)[:200]}")
        return c

    def buster_count(self, buster: str) -> int:
        """Token cost of a buster in prompt-initial position, measured with the
        same fixed surrounding context for every buster (cheap: tiny prompt).
        The common template+task overhead cancels in differences."""
        return self.count(f"{buster} {TASK}")


def calibrate_words(oracle: TokenOracle, words: list[str], target: int,
                    cal_buster: str, state: dict) -> tuple[int, int]:
    """Find a prefix length W into `words` plus PAD_WORD padding so that

        f"{cal_buster} {words[:W]} [{pads}] {TASK}"

    measures exactly `target` tokens (± 1; the probes verify and correct).

    `state` carries (W, count, tokens_per_word) across rungs: rungs are
    calibrated in ascending order and share the probe prefix cache, so each
    rung costs roughly one prefill of its own size.

    Returns (W, pads).
    """
    def mk(w: int, pads: int = 0) -> str:
        slice_txt = " ".join(words[:w])
        if pads:
            slice_txt += " " + " ".join([PAD_WORD] * pads)
        return f"{cal_buster} {slice_txt} {TASK}"

    rho = state.get("tokens_per_word", 1.25)
    w = state.get("w")
    if w is None:
        w = max(1, min(len(words), int(target / rho)))
        c = oracle.count(mk(w))
    else:
        c = oracle.count(mk(w))

    # Coarse phase: extrapolate with tokens/word, correct at word granularity.
    # Stop only on undershoot-or-exact (overshoot keeps shrinking, since the
    # fine phase below can only add tokens, never remove them).
    for _ in range(12):
        e = target - c
        if 0 <= e < max(2, rho):
            break
        dw = max(1, int(abs(e) / rho))
        w2 = min(len(words), w + dw) if e > 0 else max(0, w - dw)
        if w2 == w:
            break
        prev_c, prev_w = c, w
        w = w2
        c = oracle.count(mk(w))
        moved = abs(w - prev_w)
        if moved > 0:
            rho = max(0.8, min(2.0, abs(c - prev_c) / moved))
    state["w"], state["tokens_per_word"] = w, rho

    if c > target:
        if w == 0:
            raise RuntimeError(f"target {target} unreachable: the id letter + task alone "
                               f"already measure {c} tokens")
        raise RuntimeError(f"calibration stuck: measured {c} tokens vs target {target}")
    if w == len(words) and target - c > max(4, 0.02 * target):
        raise RuntimeError(f"corpus too small for target {target}: all {len(words)} words "
                           f"measure only {c} tokens")

    # Fine phase: one-token pads to land exactly, then a verifying probe.
    pads = target - c
    if pads:
        c = oracle.count(mk(w, pads))
        pads += target - c
        if pads < 0:
            raise RuntimeError("calibration: pad drift negative; unexpected tokenizer merge")
        c = oracle.count(mk(w, pads))
    if c != target:
        raise RuntimeError(f"calibration failed: measured {c} tokens, wanted {target}")
    return w, pads


def ladder_words(max_target: int) -> list[str]:
    """Enough repeated filler words to cover the largest rung (every word is at
    least one token, so one word per token is a safe upper bound)."""
    fw = FILLER.split()
    return fw * (max_target // len(fw) + 4)


def build_calibrated_prompt(body_words: list[str], w: int, pads: int, buster: str) -> str:
    slice_txt = " ".join(body_words[:w])
    if pads:
        slice_txt += " " + " ".join([PAD_WORD] * pads)
    return f"{buster} {slice_txt} {TASK}"


def run_one(cfg: Config, prompt: str, i) -> RunResult:
    """One measured single-prompt run; uuid prefix unless prompt-cache=fixed."""
    if cfg.prompt_cache == "vary":
        prompt = f"{uuid.uuid4().hex[:8]} [bench r{i}] {prompt}"
    return timed_request(cfg, prompt)


def run_calibrated(oracle: TokenOracle, cfg: Config, body_words: list[str],
                   w: int, cal_pads: int, target: int, i: int) -> RunResult:
    """One measured run of a calibrated prompt.

    Measured runs use a unique mixed-hex buster so no two requests share a
    prefix (the engine matcher otherwise skips divergent same-category tokens;
    mixed hex genuinely diverges). The run buster's token count B_u is
    premeasured cheaply and the pad count compensates: pads_run = cal_pads +
    B0 - B_u, keeping the prompt exactly on target while never going below
    zero pads (B0 is the all-digit maximum, 8).
    """
    if cfg.prompt_cache == "fixed":
        buster = CAL_BUSTER
        pads = cal_pads
    else:
        buster = uuid.uuid4().hex[:8]
        b0 = oracle.buster_count(CAL_BUSTER)
        b_count = oracle.buster_count(buster)
        pads = cal_pads + b0 - b_count
        if pads < 0:
            raise RuntimeError(f"pad compensation went negative ({pads}): run buster costs "
                               f"{b_count} tokens vs calibration buster {b0}; pick a longer "
                               f"all-digit CAL_BUSTER")
    prompt = build_calibrated_prompt(body_words, w, pads, buster)
    r = timed_request(cfg, prompt)
    r.target_tokens = target
    return r


def trace_line(r: RunResult, label: str) -> str:
    parts = [
        label,
        f"ttft {r.ttft_ms:.1f}ms" if r.ttft_ms is not None else "ttft - (non-stream)",
        f"vis {r.ttft_visible_ms:.1f}ms" if r.ttft_visible_ms is not None else "",
        f"tokens {r.n_tokens}" + (f" (+{r.tokens_thinking} think)" if r.tokens_thinking else ""),
        f"srv {r.server_tps:.1f} tok/s" if r.server_tps else "",
        f"steady {r.client_steady_tps:.1f}" if r.client_steady_tps else "",
        f"e2e {r.client_e2e_tps:.1f}" if r.client_e2e_tps else "",
        f"p-eval {r.prompt_eval_duration_s * 1000:.0f}ms" if r.prompt_eval_duration_s else "",
        f"cache {r.prompt_eval_cached_count}" if r.prompt_eval_cached_count else "",  # template header only
        f"Δ{r.prompt_eval_count - r.target_tokens:+d}" if r.target_tokens is not None else "",
        f"done={r.done_reason}",
    ]
    return " | ".join(p for p in parts if p)


def percentile(xs, p):
    """Nearest-rank percentile of a list of numbers."""
    if not xs:
        return None
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round((p / 100) * (len(xs) - 1)))))
    return xs[k]


def summarize(runs, target_tokens=None):
    """Aggregate per-size (or per-prompt) summary statistics."""
    ttfts = [r.ttft_ms for r in runs if r.ttft_ms is not None]
    srv = [r.server_tps for r in runs if r.server_tps]
    steady = [r.client_steady_tps for r in runs if r.client_steady_tps]
    e2e = [r.client_e2e_tps for r in runs if r.client_e2e_tps]
    prefill = [r.prefill_tps for r in runs if r.prefill_tps]
    gaps = [g for r in runs for g in r.token_gaps_ms]
    pevals = [r.prompt_eval_duration_s * 1000 for r in runs if r.prompt_eval_duration_s]
    ptoks = [r.prompt_eval_count for r in runs if r.prompt_eval_count]
    return {
        "target_tokens": target_tokens,
        "n": len(runs),
        "median_ttft_ms": percentile(ttfts, 50) if ttfts else None,
        "p95_ttft_ms": percentile(ttfts, 95) if ttfts else None,
        "median_server_tps": percentile(srv, 50) if srv else None,
        "median_steady_tps": percentile(steady, 50) if steady else None,
        "median_e2e_tps": percentile(e2e, 50) if e2e else None,
        "median_prefill_tps": percentile(prefill, 50) if prefill else None,
        "mean_gap_ms": (sum(gaps) / len(gaps)) if gaps else None,
        "p95_gap_ms": percentile(gaps, 95) if gaps else None,
        "median_prompt_eval_ms": percentile(pevals, 50) if pevals else None,
        "median_prompt_tokens": percentile(ptoks, 50) if ptoks else None,
        "max_target_dev_tokens": (
            max(abs(r.prompt_eval_count - r.target_tokens) for r in runs)
            if all(r.target_tokens is not None for r in runs) else None
        ),
        "total_wall_s": sum(r.total_time_ms for r in runs) / 1000,
    }


def print_summary_table(summaries):
    """Print a markdown summary table, one row per size (or per prompt)."""
    hdr = ("| target tok | measured tok | n | TTFT med (ms) | TTFT p95 (ms) | "
           "tok/s server | tok/s steady | p-eval tok/s | gap mean (ms) | gap p95 (ms) | p-eval med (ms) | wall (s) |")
    sep = "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    print()
    print(hdr)
    print(sep)
    for s in summaries:
        def fmt(v, nd=1):
            if v is None:
                return "-"
            if isinstance(v, float):
                return f"{v:.{nd}f}"
            return str(v)
        target = fmt(s["target_tokens"], 0) if s["target_tokens"] is not None else "-"
        print(f"| {target} | {fmt(s['median_prompt_tokens'], 0)} | {s['n']} "
              f"| {fmt(s['median_ttft_ms'])} | {fmt(s['p95_ttft_ms'])} "
              f"| {fmt(s['median_server_tps'])} | {fmt(s['median_steady_tps'])} "
              f"| {fmt(s['median_prefill_tps'])} "
              f"| {fmt(s['mean_gap_ms'])} | {fmt(s['p95_gap_ms'])} "
              f"| {fmt(s['median_prompt_eval_ms'])} "
              f"| {s['total_wall_s']:.1f} |")


def main(argv=None):
    cfg = parse_args(argv)
    sizes = parse_sizes(cfg.sizes)
    if cfg.corpus and sizes is None:
        sizes = parse_sizes(DEFAULT_SIZES)  # corpus implies the default ladder

    caps, model_max_ctx = model_show(cfg)
    cfg.think_supported = "thinking" in caps
    print(f"model {cfg.model}: capabilities={caps}, max context={model_max_ctx or '?'}", file=sys.stderr)
    oracle = TokenOracle(cfg)

    for i in range(cfg.warmup):
        run_one(cfg, cfg.prompt, f"w{i}")

    if sizes is not None:
        effective_ctx = cfg.num_ctx or min(model_max_ctx or 4096, 4096)  # vram default caps at 4k on this box
        for s in sizes:
            if s + cfg.num_predict + 50 > effective_ctx:
                print(f"WARNING: size {s} + {cfg.num_predict} output tokens will not fit the "
                      f"{effective_ctx}-token context; the server will silently truncate the prompt. "
                      f"Pass --num-ctx to raise it.", file=sys.stderr)
        if cfg.corpus:
            with open(cfg.corpus) as f:
                words = f.read().split()
            source = f"corpus {cfg.corpus}"
            print(f"corpus: {len(words)} words from {cfg.corpus}", file=sys.stderr)
        else:
            words = ladder_words(max(sizes))
            source = "synthetic filler"
        state = {}
        groups = []
        for s in sizes:
            try:
                w, pads = calibrate_words(oracle, words, s, CAL_BUSTER, state)
            except RuntimeError as e:
                if "unreachable" in str(e):
                    print(f"skipping size {s}: {e}", file=sys.stderr)
                    continue
                raise
            print(f"calibrated size {s}: {w} words + {pads} pads "
                  f"({len(words) - w} words unused; {oracle.probes} probes so far)", file=sys.stderr)
            runs = []
            for i in range(cfg.n):
                r = run_calibrated(oracle, cfg, words, w, pads, s, i)
                runs.append(r)
                print(trace_line(r, f"size {s:>5} run {i} [{source}]"))
                if cfg.verbose:
                    print(f"    text: ...{r.text.replace(chr(10), ' ')[-120:]!r}")
            groups.append({"target_tokens": s, "runs": runs})
        summaries = [summarize(g["runs"], g["target_tokens"]) for g in groups]
        print_summary_table(summaries)
        if cfg.json_out:
            with open(cfg.json_out, "w") as f:
                json.dump({"config": asdict(cfg),
                           "summary": summaries,
                           "runs_by_size": [{"target_tokens": g["target_tokens"],
                                             "runs": [asdict(r) for r in g["runs"]]} for g in groups]},
                          f, indent=2)
            print(f"wrote {cfg.json_out}")
        return 0

    runs = []
    for i in range(cfg.n):
        r = run_one(cfg, cfg.prompt, i)
        runs.append(r)
        print(trace_line(r, f"run {i}"))
        if cfg.verbose:
            snippet = r.text.replace("\n", " ")[:120]
            print(f"    text: {snippet!r}")

    summary = summarize(runs)
    print_summary_table([summary])
    if cfg.json_out:
        with open(cfg.json_out, "w") as f:
            json.dump({"config": asdict(cfg), "summary": [summary],
                       "runs": [asdict(r) for r in runs]}, f, indent=2)
        print(f"wrote {cfg.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())