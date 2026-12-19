"""Draw the README charts as SVG files from the result CSVs:  python -m benchmarks.charts"""
import csv
import logging
import statistics
from pathlib import Path
from xml.sax.saxutils import escape

from benchmarks.bench_quant import RESULTS, percentile

OUT = Path(__file__).parent.parent / "docs" / "charts"
BLUE, GRAY, INK, MUTED, LINE = "#257de0", "#b4b4b4", "#191919", "#666666", "#d9d9d9"
WIDTH, LABEL_W, VALUE_W, ROW, BAR = 720, 190, 80, 34, 20

# Measured with nvidia-smi on a fresh baseline (the CSV baselines were typed by hand and are less exact).
VRAM_MIB = {"q8_0": 3876, "q4_k_m": 2584, "q3_k_m": 2260}
NAMES = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M", "q3_k_m": "Q3_K_M"}

log = logging.getLogger(__name__)


def load(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(RESULTS.glob(pattern)):
        with path.open(encoding="utf-8-sig") as f:
            rows += csv.DictReader(f)
    return rows


def bar(x: float, y: float, width: float, color: str) -> str:
    """Square at the baseline, rounded at the value end."""
    r = min(4, width / 2)
    return (f'<path d="M{x},{y} h{width - r:.1f} a{r},{r} 0 0 1 {r},{r} v{BAR - 2 * r} a{r},{r} 0 0 1 -{r},{r} '
            f'h-{width - r:.1f} z" fill="{color}"/>')


def chart(title: str, panels: list[tuple[str, list[tuple[str, float, str, bool]]]]) -> str:
    """Horizontal bars. A panel is (subtitle, rows); a row is (label, value, value text, highlighted).
    Each panel has its own scale starting at zero, so different units never share an axis."""
    parts, y = [f'<text x="24" y="36" font-size="18" font-weight="600" fill="{INK}">{escape(title)}</text>'], 62
    for subtitle, rows in panels:
        parts.append(f'<text x="24" y="{y + 6}" font-size="13" fill="{MUTED}">{escape(subtitle)}</text>')
        y += 20
        scale = (WIDTH - 24 - LABEL_W - VALUE_W) / max(value for _, value, _, _ in rows)
        for i, (label, value, text, highlighted) in enumerate(rows):
            top, width = y + i * ROW + (ROW - BAR) / 2, value * scale
            weight = 600 if highlighted else 400
            parts.append(f'<text x="{LABEL_W - 10}" y="{top + 15}" font-size="13" font-weight="{weight}" '
                         f'text-anchor="end" fill="{INK}">{escape(label)}</text>')
            parts.append(bar(LABEL_W, top, width, BLUE if highlighted else GRAY))
            parts.append(f'<text x="{LABEL_W + width + 8:.1f}" y="{top + 15}" font-size="13" font-weight="{weight}" '
                         f'fill="{INK}">{escape(text)}</text>')
        bottom = y + len(rows) * ROW
        parts.append(f'<line x1="{LABEL_W}" y1="{y}" x2="{LABEL_W}" y2="{bottom}" stroke="{LINE}"/>')
        y = bottom + 26
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {y}" width="{WIDTH}" height="{y}" '
            f'font-family="system-ui, -apple-system, Segoe UI, sans-serif" role="img" aria-label="{escape(title)}">'
            f'<rect width="100%" height="100%" rx="8" fill="#ffffff"/>{"".join(parts)}</svg>\n')


def quantization() -> str:
    speed, passed = {}, {}
    for row in load("quant-*.csv"):
        speed.setdefault(row["model"].removeprefix("qwen2.5-3b-"), []).append(float(row["tokens_per_s"]))
    for row in load("accuracy-*.csv"):
        passed.setdefault(row["model"].removeprefix("qwen2.5-3b-"), []).append(row["passed"] == "True")

    def rows(value, text):
        return [(name, value(key), text(value(key)), key == "q4_k_m") for key, name in NAMES.items()]
    return chart("Q4 matches Q8's score at 59% higher speed", [
        ("Generation speed, tokens/s (one caller, n=60)", rows(lambda k: statistics.mean(speed[k]), "{:.1f}".format)),
        ("VRAM added, MiB", rows(lambda k: VRAM_MIB[k], "{:,}".format)),
        ("EMI test cases passed, out of 20", rows(lambda k: sum(passed[k]), "{}".format)),
    ])


def prefix_cache() -> str:
    ttft = {}
    for row in load("prefix-cache-*.csv"):
        ttft.setdefault(row["prefix_cache"], []).append(float(row["ttft_ms"]))
    return chart("Prefix caching makes the first token about 6x faster", [
        ("Time to first token, P50 in ms (about 1,110 prompt tokens, n=90 each)",
         [(f"Caching {key}", percentile(ttft[key], 50), f"{percentile(ttft[key], 50):.1f}", key == "on")
          for key in ("off", "on")])])


def concurrency() -> str:
    total, each = {}, {}
    for row in load("concurrency-*.csv"):
        # 4 callers are taken from the 4-slot server only: on 8 slots the batch can break apart.
        if (row["callers"], row["slots"]) in {("1", "4"), ("4", "4"), ("8", "8")}:
            total.setdefault(row["callers"], []).append(float(row["system_tokens_per_s"]))
            each.setdefault(row["callers"], []).append(float(row["tokens_per_s"]))

    def rows(data):
        return [(f"{n} caller{'s' if n != '1' else ''}", statistics.mean(data[n]), f"{statistics.mean(data[n]):.0f}",
                 n == "4") for n in ("1", "4", "8")]
    return chart("More callers: more total output, less speed for each", [
        ("Total output, tokens/s", rows(total)), ("Speed each caller sees, tokens/s", rows(each))])


def engines() -> str:
    total = {}
    for row in load("concurrency-*.csv"):
        if (row["callers"], row["slots"]) in {("1", "4"), ("4", "4"), ("8", "8")}:
            total.setdefault(("llama.cpp", row["callers"]), []).append(float(row["system_tokens_per_s"]))
    for row in load("vllm-concurrency-*.csv"):
        total.setdefault(("vLLM", row["callers"]), []).append(float(row["system_tokens_per_s"]))
    rows = [(f"{n} caller{'s' if n != '1' else ''}, {engine}", statistics.mean(total[engine, n]),
             f"{statistics.mean(total[engine, n]):.0f}", engine == "vLLM")
            for n in ("1", "4", "8") for engine in ("llama.cpp", "vLLM")]
    return chart("vLLM pulls slightly ahead as callers are added", [("Total output, tokens/s", rows)])


def cost() -> str:
    usd = {row["setup"]: float(row["usd_per_1m_output"]) for row in load("cost.csv")}
    setups = [("OpenAI, no caching", "openai_uncached"), ("OpenAI, cached prompt", "openai_cached"),
              ("Laptop, busy 1 h/day", "local_4_callers_busy_1h_per_day"),
              ("Laptop, busy 8 h/day", "local_4_callers_busy_8h_per_day")]
    return chart("The laptop is cheaper only when it stays busy", [
        ("$ per 1M output tokens plus their prompts (laptop: 4 callers, hardware and electricity)",
         [(label, usd[key], f"${usd[key]:.2f}", "8 h" in label) for label, key in setups])])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (quantization, prefix_cache, concurrency, engines, cost):
        path = OUT / f"{draw.__name__}.svg"
        path.write_text(draw(), encoding="utf-8")
        log.info("Saved %s", path)


if __name__ == "__main__":
    main()
