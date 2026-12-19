"""Experiment 1: speed and VRAM of one quantization, one caller at a time.

Start a server (scripts/serve-q4.bat), then run:
    python -m benchmarks.bench_quant --baseline-mib 790
--baseline-mib is the VRAM in use just before the server was started.
"""
import argparse
import csv
import json
import logging
import statistics
import subprocess
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path

from openai import OpenAI

from app.agent.prompts import language_instruction, state_instructions, system_prompt
from app.agent.states import State

SERVER = "http://127.0.0.1:8080"
RESULTS = Path(__file__).parent.parent / "results"
GPU_LAYERS = "all"  # set in scripts/start-server.bat; the server does not report it
WARMUP = 2
CALLER_LINES = [
    "हाँ बोलिए, कौन बोल रहा है?",
    "मैं अभी busy हूँ, बाद में call करो।",
    "किस बारे में call किया है आपने?",
    "Yes, speaking. What is this about?",
    "मैं अपनी details क्यों दूँ आपको?",
]

log = logging.getLogger(__name__)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile: always one of the measured values."""
    ordered = sorted(values)
    rank = -(-len(ordered) * pct // 100)  # ceiling division
    return ordered[max(int(rank), 1) - 1]


def vram_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    )
    return int(out.stdout.split()[0])


def timed_request(client: OpenAI, model: str, system: str, user: str, max_tokens: int,
                  cache_prompt: bool = False) -> dict:
    """Send one streaming request and time it from the caller's side."""
    start = time.perf_counter()
    first = last = None
    usage = None
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
        # llama.cpp extras: reuse a cached prompt start or not, and always write max_tokens tokens
        extra_body={"cache_prompt": cache_prompt, "ignore_eos": True},
    )
    for chunk in stream:
        if chunk.usage:
            usage = chunk.usage
        if chunk.choices and chunk.choices[0].delta.content:
            last = time.perf_counter()
            first = first or last

    # A Hindi character can span several tokens, so one chunk may hold more than one token.
    # Dividing by the server's token count is accurate; counting chunks would not be.
    details = usage.prompt_tokens_details  # vLLM leaves this out unless asked for it
    itl = (last - first) / (usage.completion_tokens - 1)
    return {
        "prompt_tokens": usage.prompt_tokens,
        "cached_tokens": (details.cached_tokens or 0) if details else 0,
        "output_tokens": usage.completion_tokens,
        "ttft_ms": round((first - start) * 1000, 1),
        "itl_ms": round(itl * 1000, 2),
        "tokens_per_s": round(1 / itl, 1),
        "latency_ms": round((last - start) * 1000, 1),
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")  # hide the HTTP client's log lines
    log.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-mib", type=int, required=True)
    parser.add_argument("--requests", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()

    with urllib.request.urlopen(f"{SERVER}/props", timeout=10) as response:
        props = json.load(response)
    client = OpenAI(base_url=f"{SERVER}/v1", api_key="not-needed", max_retries=0)
    model = client.models.list().data[0].id
    system = (f"{system_prompt(date.today())}\n\n{language_instruction('hinglish')}"
              f"\n\nCurrent step: {state_instructions(State.VERIFY)}")
    started = datetime.now()
    settings = {
        "run": f"{started:%Y%m%d-%H%M%S}",
        "model": model,
        "model_file": Path(props["model_path"]).name,
        "build": props["build_info"],
        "ctx_per_slot": props["default_generation_settings"]["n_ctx"],
        "slots": props["total_slots"],
        "gpu_layers": GPU_LAYERS,
        "prefix_cache": "off",
    }

    log.info("%s: %d warm-up + %d measured requests", model, WARMUP, args.requests)
    rows = []
    for i in range(WARMUP + args.requests):
        result = timed_request(client, model, system, CALLER_LINES[i % len(CALLER_LINES)], args.max_tokens)
        if i >= WARMUP:
            rows.append({**settings, "request": i - WARMUP + 1, **result})

    vram = vram_used_mib()
    for row in rows:
        row.update(baseline_mib=args.baseline_mib, vram_total_mib=vram, vram_added_mib=vram - args.baseline_mib)

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"quant-{model}-{settings['run']}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    log.info("prompt %d tokens, n=%d", rows[0]["prompt_tokens"], len(rows))
    for name in ("ttft_ms", "itl_ms", "latency_ms"):
        values = [r[name] for r in rows]
        log.info("%-11s P50 %8.1f   P99 %8.1f", name, percentile(values, 50), percentile(values, 99))
    log.info("tokens/s    mean %7.1f", statistics.mean(r["tokens_per_s"] for r in rows))
    log.info("VRAM added  %d MiB\nSaved %s", vram - args.baseline_mib, out)


if __name__ == "__main__":
    main()
