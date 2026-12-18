import threading

from benchmarks.bench_concurrency import LEVELS, REQUESTS, run_level


def test_run_level_really_overlaps_the_callers():
    together = threading.Barrier(4, timeout=5)  # only opens if 4 requests are in flight at once

    def send(i):
        together.wait()
        return i

    results, seconds = run_level(4, 8, send)
    assert results == list(range(8))
    assert seconds > 0


def test_every_level_divides_the_requests_evenly():
    assert all(REQUESTS % callers == 0 for callers in LEVELS)
