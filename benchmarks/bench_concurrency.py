"""Experiment 3: 1, 4 and 8 callers at once against one server.

Start the server with 8 slots (PowerShell), then run the benchmark in a second window:
    $env:SLOTS = 8; .\\scripts\\serve-q4.bat
    python -m benchmarks.bench_concurrency

Use a server with 4 slots for the 4-caller number. With 8 slots the callers can land on slots that
are not next to each other, and llama.cpp then needs several GPU passes per token instead of one.
"""
import csv
import json
import logging
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

from openai import OpenAI

from app.agent.prompts import language_instruction, state_instructions, system_prompt
from app.agent.states import State
from benchmarks.bench_quant import CALLER_LINES, GPU_LAYERS, RESULTS, SERVER, percentile, timed_request

LEVELS = (1, 4, 8)
REQUESTS = 24  # per level; divides evenly by 4 and 8, so every caller stays busy to the end
MAX_TOKENS = 128

log = logging.getLogger(__name__)


def run_level(callers: int, requests: int, send) -> tuple[list[dict], float]:
    """`callers` threads send requests back to back. Returns the results and the total seconds."""
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=callers) as pool:
        results = list(pool.map(send, range(requests)))
    return results, time.perf_counter() - start


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    log.setLevel(logging.INFO)
    with urllib.request.urlopen(f"{SERVER}/props", timeout=10) as response:
        props = json.load(response)
    levels = [n for n in LEVELS if n <= props["total_slots"]]  # more callers than slots would only queue

    client = OpenAI(base_url=f"{SERVER}/v1", api_key="not-needed", max_retries=0)
    model = client.models.list().data[0].id
    system = (f"{system_prompt(date.today())}\n\n{language_instruction('hinglish')}"
              f"\n\nCurrent step: {state_instructions(State.VERIFY)}")

    def send(i: int) -> dict:
        return timed_request(client, model, system, CALLER_LINES[i % len(CALLER_LINES)], MAX_TOKENS)

    run = f"{datetime.now():%Y%m%d-%H%M%S}"
    rows = []
    log.info("%s, %d slots, %d requests per level", model, props["total_slots"], REQUESTS)
    log.info("callers  system tok/s  tok/s each  ITL P50/P99 ms   TTFT P50/P99 ms    reply P50/P99 ms")
    for callers in levels:
        run_level(callers, callers, send)  # warm-up, not recorded
        results, seconds = run_level(callers, REQUESTS, send)
        system_tps = sum(r["output_tokens"] for r in results) / seconds
        for i, result in enumerate(results, start=1):
            rows.append({
                "run": run, "model": model, "model_file": Path(props["model_path"]).name, "build": props["build_info"],
                "ctx_per_slot": props["default_generation_settings"]["n_ctx"], "slots": props["total_slots"],
                "gpu_layers": GPU_LAYERS, "prefix_cache": "off", "callers": callers, "request": i, **result,
                "system_tokens_per_s": round(system_tps, 1),
            })

        def p(name: str) -> str:
            values = [r[name] for r in results]
            return f"{percentile(values, 50):7.1f}/{percentile(values, 99):<7.1f}"
        log.info("%7d  %12.1f  %10.1f  %s  %s  %s", callers, system_tps,
                 statistics.mean(r["tokens_per_s"] for r in results), p("itl_ms"), p("ttft_ms"), p("latency_ms"))

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"concurrency-{model}-{run}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
