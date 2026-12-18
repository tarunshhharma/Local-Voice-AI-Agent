import pytest

from benchmarks import cost


def test_electricity(monkeypatch):
    monkeypatch.setattr(cost, "INR_PER_KWH", 10)
    monkeypatch.setattr(cost, "INR_PER_USD", 100)
    # 1M tokens at 1000/3.6 per second = 1 hour; 100 W for 1 hour = 0.1 kWh = 1 rupee = $0.01
    assert cost.electricity_usd(1000 / 3.6, 100) == pytest.approx(0.01)


def test_openai_cost_counts_prompts_and_caching():
    assert cost.openai_usd(0, 0) == cost.OUTPUT
    assert cost.openai_usd(10, 0) == pytest.approx(0.50 + 10 * 0.10)
    assert cost.openai_usd(10, 1) == pytest.approx(0.50 + 10 * 0.01)


def test_an_idle_laptop_costs_more_per_token():
    assert cost.hardware_usd(171, 1) == pytest.approx(24 * cost.hardware_usd(171, 24))
