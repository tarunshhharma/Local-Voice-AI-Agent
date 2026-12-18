"""Cost of the same work on this laptop and on the OpenAI API.

The unit is 1M output tokens plus the prompts that came with them (about 1,100 prompt tokens for
every 128 output tokens). Local tokens/s come from results/concurrency-*.csv, caching off.
    python -m benchmarks.cost
"""
import csv
import logging
import statistics

from benchmarks.bench_quant import RESULTS

# OpenAI gpt-6-luna, standard rates in $ per 1M tokens, checked 2026-12-18:
# https://developers.openai.com/api/docs/pricing
INPUT, CACHED_INPUT, OUTPUT = 0.10, 0.01, 0.50
INR_PER_USD = 92.4  # mid-market, 2026-12-18

# Measured with nvidia-smi while serving (average GPU watts). 8 callers is a rough reading.
GPU_WATTS = {1: 67, 4: 65, 8: 85}

# My real prices, plus two assumptions: the rest-of-laptop watts and the 3-year life.
REST_OF_LAPTOP_WATTS = 35  # CPU, RAM, screen, fans and charger losses
INR_PER_KWH = 7.67  # my electricity bill
LAPTOP_INR = 55_000  # what I paid
LAPTOP_YEARS = 3

log = logging.getLogger(__name__)


def electricity_usd(tokens_per_s: float, watts: float) -> float:
    """Electricity for 1M output tokens."""
    hours = 1_000_000 / tokens_per_s / 3600
    return hours * watts / 1000 * INR_PER_KWH / INR_PER_USD


def hardware_usd(tokens_per_s: float, busy_hours_per_day: float) -> float:
    """Share of the laptop's price for 1M output tokens. An idle laptop still costs money."""
    inr_per_busy_hour = LAPTOP_INR / (LAPTOP_YEARS * 365 * busy_hours_per_day)
    return 1_000_000 / tokens_per_s / 3600 * inr_per_busy_hour / INR_PER_USD


def openai_usd(prompt_per_output: float, cached_share: float) -> float:
    """1M output tokens plus their prompts. prompt_per_output: prompt tokens per output token."""
    return OUTPUT + prompt_per_output * (cached_share * CACHED_INPUT + (1 - cached_share) * INPUT)


def measured() -> tuple[dict[int, float], float]:
    """Mean total tokens/s per caller count, and prompt tokens per output token."""
    speed, prompt, output = {}, 0, 0
    for path in sorted(RESULTS.glob("concurrency-*.csv")):  # not results/background-runs
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                callers = int(row["callers"])
                if row["slots"] != {1: "4", 4: "4", 8: "8"}[callers]:
                    continue  # 4 callers on 8 slots break the batch (notes, Task 7)
                speed.setdefault(callers, []).append(float(row["system_tokens_per_s"]))
                prompt += int(row["prompt_tokens"])
                output += int(row["output_tokens"])
    return {callers: statistics.mean(v) for callers, v in sorted(speed.items())}, prompt / output


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    speeds, ratio = measured()
    plain, cached = openai_usd(ratio, 0), openai_usd(ratio, 0.97)  # 97% of the prompt is shared
    log.info("$ for 1M output tokens plus %.1fM prompt tokens\n", ratio)
    log.info("OpenAI gpt-6-luna: %.2f without caching, %.2f with 97%% of the prompt cached\n", plain, cached)
    log.info("This laptop        tok/s   electricity   + laptop, busy 24 h/day   8 h/day   1 h/day")
    rows = [{"setup": "openai_uncached", "usd_per_1m_output": round(plain, 4)},
            {"setup": "openai_cached", "usd_per_1m_output": round(cached, 4)}]
    for callers, speed in speeds.items():
        power = electricity_usd(speed, GPU_WATTS[callers] + REST_OF_LAPTOP_WATTS)
        total = {hours: power + hardware_usd(speed, hours) for hours in (24, 8, 1)}
        log.info("%d caller(s)       %6.0f   %11.3f   %23.2f   %7.2f   %7.2f", callers, speed, power, *total.values())
        rows.append({"setup": f"local_{callers}_callers_electricity_only", "usd_per_1m_output": round(power, 4)})
        rows += [{"setup": f"local_{callers}_callers_busy_{h}h_per_day", "usd_per_1m_output": round(t, 4)}
                 for h, t in total.items()]
    out = RESULTS / "cost.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    log.info("\nSaved %s", out)


if __name__ == "__main__":
    main()
