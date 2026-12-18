from benchmarks.bench_prefix_cache import BLOCKS, REQUESTS, caller_line


def test_every_request_has_a_different_caller_line():
    total = len(BLOCKS) * (REQUESTS + 1)
    assert len({caller_line(n) for n in range(1, total + 1)}) == total


def test_order_is_mirrored():
    assert BLOCKS == BLOCKS[::-1]
    assert BLOCKS.count("on") == BLOCKS.count("off")
