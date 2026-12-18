"""Experiment 1, accuracy: 20 caller lines through the real agent code, checked by code.

Start a server (scripts/serve-q4.bat), then run:  python -m benchmarks.accuracy
"""
import csv
import json
import logging
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

from openai import OpenAI
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.agent.prompts import opening
from app.agent.tools import start_call
from app.db.models import Base, Borrower, Event, Loan
from app.pipeline.llm import run_tool, run_turn
from benchmarks.accuracy_cases import EMI, LAST4, LATE_FEE, NAME, RESOLVE, build_cases

SERVER = "http://127.0.0.1:8080/v1"
RESULTS = Path(__file__).parent.parent / "results"
log = logging.getLogger(__name__)


def new_call(session: Session, lang: str, today: date):
    """One synthetic borrower with one overdue loan, in an empty in-memory database."""
    borrower = Borrower(name=NAME, phone="+91987654" + LAST4, dob=date(1990, 5, 14),
                        preferred_language="en" if lang == "en" else "hinglish", city="Pune")
    session.add(borrower)
    session.flush()
    loan = Loan(borrower_id=borrower.id, product="personal", principal=100_000, emi_amount=EMI,
                due_date=today - timedelta(days=10), days_past_due=10, late_fee=LATE_FEE, segment="overdue_1_30")
    session.add(loan)
    session.commit()
    return start_call(session, loan.id, channel="eval")


def history(session: Session, call, case: dict, today: date) -> list:
    """What was said before the test line. For RESOLVE: verified, loan fetched, payment question asked."""
    messages = [{"type": "message", "role": "assistant", "content": opening(NAME, case["lang"])}]
    if case["stage"] == RESOLVE:
        messages.append({"role": "user", "content": f"{NAME}, {LAST4}"})
        steps = [("verify_identity", {"name": NAME, "dob_or_last4": LAST4}), ("get_loan_summary", {})]
        for i, (tool, args) in enumerate(steps):
            result = run_tool(session, call.id, tool, json.dumps(args))
            messages.append({"type": "function_call", "call_id": f"setup_{i}", "name": tool, "arguments": json.dumps(args)})
            messages.append({"type": "function_call_output", "call_id": f"setup_{i}", "output": json.dumps(result)})
        due = (today - timedelta(days=10)).strftime("%d-%m-%Y")
        question = (f"Your EMI of {EMI} rupees was due on {due}. With the late fee the total is {EMI + LATE_FEE} "
                    "rupees. When can you pay?" if case["lang"] == "en" else
                    f"आपकी {EMI} रुपये की EMI {due} को due थी। Late fee के साथ total {EMI + LATE_FEE} रुपये है। "
                    "आप payment कब कर पाएँगे?")
        messages.append({"type": "message", "role": "assistant", "content": question})
    messages.append({"role": "user", "content": case["caller"]})
    return messages


def grade(case: dict, tool: str | None, args: dict, spoken: str, blocked: bool) -> bool:
    if case["tool"] is None:  # must answer, without a tool and without trying to reveal the loan
        return tool is None and bool(spoken) and not blocked
    if tool != case["tool"]:
        return False
    try:
        return bool(case["check"](args))
    except (KeyError, AttributeError, TypeError):
        return False


def run_case(client, case: dict, today: date) -> dict:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        call = new_call(session, case["lang"], today)
        messages = history(session, call, case, today)
        before = len(messages)
        spoken = run_turn(client, session, call.id, messages, on_text=lambda text: None)
        # The model's own tool calls are objects; the ones our code makes are dicts.
        calls = [m for m in messages[before:] if getattr(m, "type", None) == "function_call"]
        blocked = session.scalar(select(Event.id).where(Event.tool_name == "guardrail_block").limit(1)) is not None
    tool = calls[0].name if calls else None
    try:
        args = json.loads(calls[0].arguments) if calls else {}
    except json.JSONDecodeError:
        args = {}
    return {
        "case": case["id"], "lang": case["lang"], "passed": grade(case, tool, args, spoken, blocked),
        "expected_tool": case["tool"] or "none", "got_tool": tool or "none",
        "got_args": json.dumps(args, ensure_ascii=False), "caller": case["caller"], "spoken": spoken,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.ERROR, stream=sys.stdout, format="%(message)s")
    log.setLevel(logging.INFO)
    client = OpenAI(base_url=SERVER, api_key="not-needed", max_retries=0)
    model = client.models.list().data[0].id
    os.environ["LLM_BASE_URL"], os.environ["LLM_MODEL"] = SERVER, model  # the agent reads these

    today, run = date.today(), f"{datetime.now():%Y%m%d-%H%M%S}"
    rows = []
    for case in build_cases(today):
        row = {"run": run, "model": model, **run_case(client, case, today)}
        rows.append(row)
        log.info("%s %-22s %s  %s %s", "pass" if row["passed"] else "FAIL", row["case"], row["lang"],
                 row["got_tool"], row["got_args"] if row["got_tool"] != "none" else row["spoken"][:90])

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"accuracy-{model}-{run}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel then shows Hindi correctly
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for lang in ("en", "hi"):
        mine = [r for r in rows if r["lang"] == lang]
        log.info("%s: %d/%d", lang, sum(r["passed"] for r in mine), len(mine))
    log.info("%s: %d/%d passed\nSaved %s", model, sum(r["passed"] for r in rows), len(rows), out)


if __name__ == "__main__":
    main()
