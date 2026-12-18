from types import SimpleNamespace as NS

from benchmarks import bench_quant
from benchmarks.bench_quant import percentile, timed_request


def test_percentile_returns_measured_values():
    values = list(range(20, 0, -1))
    assert percentile(values, 50) == 10
    assert percentile(values, 99) == 20
    assert percentile([7], 50) == 7


def test_itl_uses_token_count_not_chunk_count(monkeypatch):
    def chunk(text=None, usage=None):
        return NS(usage=usage, choices=[] if usage else [NS(delta=NS(content=text))])

    usage = NS(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=0))
    chunks = [chunk(None), chunk("a"), chunk("b"), chunk(usage=usage)]  # 2 chunks, 5 tokens
    client = NS(chat=NS(completions=NS(create=lambda **kw: iter(chunks))))
    clock = iter([0.0, 0.5, 0.7])  # start, first text, last text
    monkeypatch.setattr(bench_quant.time, "perf_counter", lambda: next(clock))

    result = timed_request(client, "m", "s", "u", 5)
    assert result["ttft_ms"] == 500.0
    assert result["itl_ms"] == 50.0  # 200 ms / 4 gaps
    assert result["tokens_per_s"] == 20.0
