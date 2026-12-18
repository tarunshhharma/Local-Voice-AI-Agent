import json
from datetime import date
from types import SimpleNamespace as NS

import pytest

from app.agent.local_prompts import date_list, local_instructions
from app.agent.states import ALLOWED_TOOLS, State
from app.agent.tools import start_call
from app.pipeline.llm import TOOL_SCHEMAS, run_turn
from tests.fakes import FakeClient, text_response, tool_response

TODAY = date(2026, 12, 18)
LOAN = (3500, 500, date(2026, 10, 12))


@pytest.mark.parametrize("state", [State.VERIFY, State.REMIND, State.RESOLVE, State.DONE])
def test_only_names_tools_allowed_in_that_state(state):
    text = local_instructions(state, "hi", TODAY, *LOAN)
    named = {t["name"] for t in TOOL_SCHEMAS if t["name"] in text}
    assert named <= ALLOWED_TOOLS[state]


def test_follows_the_borrower_language():
    assert "Reply in English" in local_instructions(State.VERIFY, "en", TODAY, *LOAN)
    assert "Devanagari" in local_instructions(State.VERIFY, "hinglish", TODAY, *LOAN)


def test_loan_details_appear_only_after_verification():
    for state in State:
        text = local_instructions(state, "en", TODAY, *LOAN)
        shown = "3500" in text or "12-10-2026" in text
        assert shown is (state == State.RESOLVE)


def test_full_amount_is_emi_plus_late_fee():
    with_fee = local_instructions(State.RESOLVE, "en", TODAY, 3500, 500, date(2026, 10, 12))
    assert "late fee of 500 rupees, the total is 4000 rupees" in with_fee
    assert "amount 4000, unless" in with_fee
    no_fee = local_instructions(State.RESOLVE, "en", TODAY, 3500, 0, date(2026, 10, 12))
    assert "late fee" not in no_fee
    assert "amount 3500, unless" in no_fee


def test_date_list_is_worked_out_in_code():
    lines = date_list(date(2026, 12, 30)).splitlines()  # crosses a month and a year
    assert len(lines) == 8  # today plus the 7-day promise window
    assert lines[2] == "day after tomorrow (परसों), Friday = 01-01-2027"


def _request(session):
    call = start_call(session, 1)
    client = FakeClient([text_response("ठीक है।")])
    run_turn(client, session, call.id, [], on_text=lambda d: None)
    return client.requests[0]


def test_local_server_gets_the_short_prompt(session, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    request = _request(session)
    assert request["instructions"].startswith("You are Priya, a polite phone agent")
    assert request["temperature"] == 0
    assert request["max_output_tokens"] <= 200


def test_openai_request_is_unchanged(session, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    request = _request(session)
    assert "a polite voice assistant calling on behalf of" in request["instructions"]
    assert "temperature" not in request


def _verified_turn(session, responses):
    call = start_call(session, 1)
    client = FakeClient([tool_response("verify_identity", {"name": "Rahul Sharma", "dob_or_last4": "3210"}), *responses])
    messages = [{"role": "user", "content": "Rahul Sharma, 3210"}]
    run_turn(client, session, call.id, messages, on_text=lambda d: None)
    return call, client, messages


def test_code_fetches_the_loan_for_the_local_model(session, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    call, client, messages = _verified_turn(session, [text_response("ठीक है।")])
    assert call.final_state == State.RESOLVE
    assert client.calls == 2  # verify, then straight to the reply
    fetched, result = [m for m in messages if isinstance(m, dict) and m.get("call_id", "").startswith("code_")]
    assert fetched["name"] == "get_loan_summary"
    assert json.loads(result["output"])["emi_amount"] == 3500


def test_code_never_fetches_the_loan_before_verification(session, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    call = start_call(session, 1)
    messages = [{"role": "user", "content": "How much do I owe?"}]
    run_turn(FakeClient([text_response("नाम बताइए।")]), session, call.id, messages, on_text=lambda d: None)
    assert call.final_state == State.VERIFY
    assert "emi_amount" not in str(messages)


def test_openai_model_still_fetches_the_loan_itself(session, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    _, client, _ = _verified_turn(session, [tool_response("get_loan_summary", {}), text_response("ठीक है।")])
    assert client.calls == 3


def _reply_as_text(text):
    """A finished text reply, as the server streams it: in pieces, then a done event."""
    middle = len(text) // 2
    return [
        NS(type="response.output_text.delta", delta=text[:middle]),
        NS(type="response.output_text.delta", delta=text[middle:]),
        NS(type="response.output_text.done"),
        NS(type="response.completed", response=NS(output=[NS(type="message")])),
    ]


def _run_text_call(session, name, arguments, caller, then=()):
    call = start_call(session, 1)
    heard = []
    client = FakeClient([_reply_as_text(json.dumps({"name": name, "arguments": arguments})), *then])
    messages = [{"role": "user", "content": caller}]
    run_turn(client, session, call.id, messages, on_text=heard.append)
    return call, heard, messages


def test_tool_call_written_as_text_is_run_not_spoken(session, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    call, heard, _ = _run_text_call(session, "end_call", {"reason": "wrong_number"}, "Wrong number.",
                                    then=[text_response("Sorry. Goodbye.")])
    assert call.outcome == "wrong_number"
    assert "".join(heard).strip() == "Sorry. Goodbye."


def test_tool_call_written_as_text_gets_the_same_checks(session, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    # Not allowed before verification.
    call, _, messages = _run_text_call(session, "record_promise_to_pay", {"date": "20-12-2026", "amount": 100},
                                       "Hello", then=[text_response("नाम बताइए।")])
    assert "tool_not_allowed" in messages[-2]["output"]
    assert call.outcome is None
    # Digits the caller never said.
    call, _, messages = _run_text_call(session, "verify_identity", {"name": "Rahul Sharma", "dob_or_last4": "3210"},
                                       "I am Rahul Sharma", then=[text_response("नाम बताइए।")])
    assert "caller_has_not_said_these_details" in messages[-2]["output"]
    assert not call.verified


def test_openai_model_text_is_never_run_as_a_tool(session, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    call, heard, _ = _run_text_call(session, "end_call", {"reason": "wrong_number"}, "Wrong number.")
    assert call.outcome is None and heard == []  # blocked by the output filter, as before
