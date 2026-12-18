#!/usr/bin/env python3
"""Benchmark harness for a local Ollama server.

Measures time-to-first-token (TTFT), tokens per second, and inter-token
latency against a locally running Ollama instance (/api/generate or /api/chat),
with an optional prompt-length ladder for TTFT scaling tests.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_MODEL = "gemma4:12b"
DEFAULT_PROMPT = (
    "Summarize the water cycle in three sentences."
)
DEFAULT_SIZES = "8,32,128,512,1024,2048,3072,3900"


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
    json_out: str | None = None
    no_stream: bool = False
    verbose: bool = False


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
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0 for stable runs)")
    p.add_argument("--num-predict", type=int, default=128, help="Max output tokens per run (default: %(default)s)")
    p.add_argument("--think", action="store_true",
                   help="Leave the model's thinking/reasoning stream on (off by default)")
    p.add_argument("--num-ctx", type=int, default=None,
                   help="Override the server context window (default: server's own)")
    p.add_argument("--sizes", default=None,
                   help=f"Prompt-length ladder in approximate tokens, comma-separated (default: {DEFAULT_SIZES})")
    p.add_argument("--json-out", default=None, help="Write raw per-run results to this JSON file")
    p.add_argument("--no-stream", action="store_true", help="Benchmark a non-streaming request instead")
    p.add_argument("-v", "--verbose", action="store_true", help="Per-run trace lines")
    args = p.parse_args(argv)
    return Config(**vars(args))


def main(argv=None):
    cfg = parse_args(argv)
    print(f"config: {cfg}", file=sys.stderr)
    print("bench: not implemented yet", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())