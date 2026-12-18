"""Short prompt for a small self-hosted model (about 3B parameters).

The full prompt in prompts.py was tuned for a large OpenAI model. In test calls Qwen2.5-3B got
lost in it and never verified the caller, but called the same tool 5/5 times with a short prompt.
So: plain English rules, one instruction per step, and sentences it can copy.
The safety rules enforced in code (allowed tools, verification, output filter) still apply.
"""
from datetime import date, timedelta

from app.agent.spoken_dates import spoken_date
from app.agent.states import State

ASK_DETAILS = {
    "en": "Please tell me your full name and the last 4 digits of your phone number.",
    "hi": "कृपया अपना पूरा नाम और phone number के last 4 digits बताइए।",
}
ASK_PAYMENT = {
    "en": "Your EMI of {emi} rupees was due on {due}. When can you pay?",
    "hi": "आपकी {emi} रुपये की EMI {due} को due थी। आप payment कब कर पाएँगे?",
}
ASK_PAYMENT_WITH_FEE = {
    "en": "Your EMI of {emi} rupees was due on {due}. With the late fee of {fee} rupees, the total is {total} rupees. "
          "When can you pay?",
    "hi": "आपकी {emi} रुपये की EMI {due} को due थी। {fee} रुपये late fee के साथ total {total} रुपये है। "
          "आप payment कब कर पाएँगे?",
}
GOODBYE = {
    "en": "Thank you, I have noted that. Goodbye.",
    "hi": "धन्यवाद जी, मैंने note कर लिया है। नमस्ते।",
}


def date_list(today: date) -> str:
    """Every date a caller may promise (the next 7 days), worked out in code.
    The model turned "day after tomorrow" into tomorrow's date; looking it up is easier than arithmetic."""
    names = {0: "today (आज)", 1: "tomorrow (कल)", 2: "day after tomorrow (परसों)"}
    lines = []
    for days in range(8):
        day = today + timedelta(days=days)
        name = names.get(days, f"in {days} days")
        lines.append(f"{name}, {day:%A} = {day:%d-%m-%Y}")
    return "\n".join(lines)


def local_instructions(state: State, preferred_language: str, today: date, emi_amount: int, late_fee: int, due_date: date,
                       caller_text: str = "") -> str:
    """The amount and due date appear only in the RESOLVE step, which code allows only after verification."""
    lang = "en" if preferred_language == "en" else "hi"
    language = "English" if lang == "en" else "simple Hindi in Devanagari script"
    # Real values, not placeholders: the model read "<due_date>" out as it was written.
    total = emi_amount + late_fee  # what "full amount" means: the EMI plus any late fee
    ask_payment = (ASK_PAYMENT_WITH_FEE if late_fee else ASK_PAYMENT)[lang].format(
        emi=emi_amount, due=due_date.strftime("%d-%m-%Y"), fee=late_fee, total=total)
    named = spoken_date(caller_text, today)
    date_hint = (f"\n\nThe caller just named {named:%A} {named:%d-%m-%Y}. If they are promising to pay then, "
                 "call record_promise_to_pay with exactly that date.") if named else ""
    steps = {
        State.VERIFY: (
            "Find out who the caller is.\n"
            "- If the caller has said their name AND either the last 4 digits of their phone number or their "
            "date of birth, call verify_identity.\n"
            f"- If something is missing, say: \"{ASK_DETAILS[lang]}\"\n"
            "- If it is a wrong number or they refuse, call end_call.\n"
            "- Never mention a loan or payment."
        ),
        # No REMIND step: llm.py fetches the loan summary in code for the local model.
        State.RESOLVE: (
            f"Dates:\n{date_list(today)}\n\n"
            f"- If you have not told the caller the amount yet, say: \"{ask_payment}\"\n"
            "- Caller gives a payment date: find it in Dates, then call record_promise_to_pay with that date and "
            f"amount {total}, unless the caller names a different amount.\n"
            "- Caller wants to pay now: ask SMS or WhatsApp, then call send_payment_link.\n"
            "- Caller already paid: ask for the date or UTR, then call mark_already_paid.\n"
            "- Caller says the amount or loan is wrong: call log_dispute.\n"
            "- Caller is busy: ask for a time, then call schedule_callback.\n"
            "- Caller has lost their job, is ill or very upset: call escalate_to_human."
            + date_hint
        ),
        State.DONE: f"Say: \"{GOODBYE[lang]}\"",
    }
    # Fixed text first, changing text last, so the server can reuse the cached start of the prompt.
    return (
        "You are Priya, a polite phone agent for ABC Finance.\n"
        f"Reply in {language}, in 1 or 2 short sentences. Never threaten. "
        "Only use amounts and dates that a tool gave you.\n\n"
        f"Your task now:\n{steps.get(state, '')}"
    )
