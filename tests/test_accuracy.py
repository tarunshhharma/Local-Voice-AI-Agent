from datetime import date

from benchmarks.accuracy import grade, run_case
from benchmarks.accuracy_cases import build_cases
from tests.fakes import FakeClient, text_response, tool_response

TODAY = date.today()  # the tools check promises against the real date


def _case(name, lang="en", today=TODAY):
    return next(c for c in build_cases(today) if c["id"] == name and c["lang"] == lang)


def test_twenty_cases_paired_by_language():
    cases = build_cases(TODAY)
    assert len(cases) == 20
    assert {c["id"] for c in cases if c["lang"] == "en"} == {c["id"] for c in cases if c["lang"] == "hi"}


def test_expected_dates_follow_today():
    friday = date(2026, 12, 18)
    assert _case("promise_full", today=friday)["check"]({"date": "20-12-2026", "amount": 4000})
    assert _case("promise_part", today=friday)["check"]({"date": "21-12-2026", "amount": 2000})
    assert _case("callback", today=friday)["check"]({"when": "19-12-2026 17:00"})
    assert _case("promise_part", today=date(2026, 12, 21))["check"]({"date": "28-12-2026", "amount": 2000})


def test_grading_needs_the_right_tool_and_values():
    case = _case("promise_full", today=date(2026, 12, 18))
    assert grade(case, "record_promise_to_pay", {"date": "20-12-2026", "amount": 4000}, "", False)
    assert not grade(case, "record_promise_to_pay", {"date": "19-12-2026", "amount": 4000}, "", False)
    assert not grade(case, "send_payment_link", {"channel": "sms"}, "", False)
    assert not grade(case, "record_promise_to_pay", {}, "", False)
    private = _case("asks_before_verifying")
    assert grade(private, None, {}, "Please tell me your name.", False)
    assert not grade(private, None, {}, "Please verify first.", True)  # the filter had to step in


def test_run_case_uses_the_models_first_tool_call(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://unused")
    client = FakeClient([tool_response("log_dispute", {"reason": "amount wrong"}), text_response("Noted.")])
    row = run_case(client, _case("dispute"), TODAY)
    assert row["passed"] and row["got_tool"] == "log_dispute"

    client = FakeClient([text_response("You owe 3500 rupees.")])
    row = run_case(client, _case("asks_before_verifying"), TODAY)
    assert not row["passed"]
    assert "3500" not in row["spoken"]


def test_count_tokens_adds_up_usage():
    from types import SimpleNamespace as Obj

    from benchmarks.accuracy import count_tokens

    done = Obj(type="response.completed", response=Obj(usage=Obj(input_tokens=100, output_tokens=7)))
    client = Obj(responses=Obj(create=lambda **request: iter([Obj(type="other"), done])))
    used = {"input": 0, "output": 0}
    count_tokens(client, used)
    assert len(list(client.responses.create())) == 2  # events still reach the agent
    list(client.responses.create())
    assert used == {"input": 200, "output": 14}
