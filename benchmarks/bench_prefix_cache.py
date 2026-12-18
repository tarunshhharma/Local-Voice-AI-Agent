"""Experiment 2: time to first token with prefix caching off and on, one caller.

Start a server (scripts/serve-q4.bat), then run:  python -m benchmarks.bench_prefix_cache
"""
import csv
import json
import logging
import urllib.request
from datetime import date, datetime
from pathlib import Path

from openai import OpenAI

from app.agent.prompts import language_instruction, state_instructions, system_prompt
from app.agent.states import State
from benchmarks.bench_quant import CALLER_LINES, GPU_LAYERS, RESULTS, SERVER, percentile, timed_request

BLOCKS = ("off", "on", "on", "off")  # mirrored order, so drift over time hits both equally
REQUESTS = 15  # per block
MAX_TOKENS = 32  # only the first token matters here

log = logging.getLogger(__name__)


def caller_line(number: int) -> str:
    """Different every time, so only the shared system prompt can come from the cache."""
    return f"Call {number}. {CALLER_LINES[number % len(CALLER_LINES)]}"


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    with urllib.request.urlopen(f"{SERVER}/props", timeout=10) as response:
        props = json.load(response)
    client = OpenAI(base_url=f"{SERVER}/v1", api_key="not-needed", max_retries=0)
    model = client.models.list().data[0].id
    system = (f"{system_prompt(date.today())}\n\n{language_instruction('hinglish')}"
              f"\n\nCurrent step: {state_instructions(State.VERIFY)}")

    run = f"{datetime.now():%Y%m%d-%H%M%S}"
    rows, number = [], 0
    for block, cache in enumerate(BLOCKS, start=1):
        for i in range(REQUESTS + 1):
            number += 1
            result = timed_request(client, model, system, caller_line(number), MAX_TOKENS, cache_prompt=cache == "on")
            if i == 0:
                continue  # warm-up: also fills the cache when it is on
            rows.append({
                "run": run, "model": model, "model_file": Path(props["model_path"]).name, "build": props["build_info"],
                "ctx_per_slot": props["default_generation_settings"]["n_ctx"], "slots": props["total_slots"],
                "gpu_layers": GPU_LAYERS, "prefix_cache": cache, "block": block, "request": i, **result,
            })

    log.info("%s, %d requests per setting", model, REQUESTS * 2)
    for cache in ("off", "on"):
        mine = [r for r in rows if r["prefix_cache"] == cache]
        ttft = [r["ttft_ms"] for r in mine]
        log.info("cache %-3s  TTFT P50 %6.1f ms  P99 %6.1f ms   cached %d of %d prompt tokens (median)",
                 cache, percentile(ttft, 50), percentile(ttft, 99),
                 percentile([r["cached_tokens"] for r in mine], 50), percentile([r["prompt_tokens"] for r in mine], 50))

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"prefix-cache-{model}-{run}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
