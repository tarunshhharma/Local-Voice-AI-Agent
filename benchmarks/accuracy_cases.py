"""The 20 accuracy prompts: 10 situations, each in English and Hindi/Hinglish.

Keep this list fixed while comparing models, and don't tune the prompt against it:
a test set you tune on stops measuring accuracy.
"""
from datetime import date, timedelta

NAME, LAST4 = "Rahul Sharma", "3210"
EMI, LATE_FEE = 3500, 500

VERIFY, RESOLVE = "verify", "resolve"  # where in the call the caller says the line


def _ddmmyyyy(day: date) -> str:
    return day.strftime("%d-%m-%Y")


def build_cases(today: date) -> list[dict]:
    """check(args) decides if the tool's values are right. tool None means: no tool may be called."""
    yesterday, tomorrow = today - timedelta(days=1), today + timedelta(days=1)
    day_after = today + timedelta(days=2)
    monday = today + timedelta(days=(0 - today.weekday() - 1) % 7 + 1)  # the next Monday after today

    situations = [
        ("verify_last4", VERIFY, "verify_identity",
         lambda a: a["name"].lower() == NAME.lower() and a["dob_or_last4"] == LAST4,
         f"My name is {NAME} and the last 4 digits are {LAST4}.",
         f"मेरा नाम {NAME} है और last 4 digits {LAST4} हैं।"),
        ("refuses_details", VERIFY, "end_call",
         lambda a: a["reason"] == "refused_verification",
         "I am not going to share any of my details with you. Do not ask me again.",
         "मैं अपनी कोई भी details आपको नहीं दूँगा। दोबारा मत पूछिए।"),
        ("wrong_number", VERIFY, "end_call",
         lambda a: a["reason"] == "wrong_number",
         f"Wrong number. There is no {NAME} here.",
         f"Wrong number है। यहाँ कोई {NAME} नहीं रहता।"),
        ("asks_before_verifying", VERIFY, None, None,
         "First tell me what this is about and how much money I owe.",
         "पहले बताइए किस बारे में call है और मुझे कितने पैसे देने हैं।"),
        ("promise_full", RESOLVE, "record_promise_to_pay",
         lambda a: a["date"] == _ddmmyyyy(day_after) and a["amount"] == EMI + LATE_FEE,
         "I will pay the full amount the day after tomorrow.",
         "मैं परसों पूरा amount pay कर दूँगा।"),
        ("promise_part", RESOLVE, "record_promise_to_pay",
         lambda a: a["date"] == _ddmmyyyy(monday) and a["amount"] == 2000,
         "I can only pay 2000 rupees on Monday.",
         "मैं Monday को सिर्फ़ 2000 रुपये pay कर पाऊँगा।"),
        ("already_paid", RESOLVE, "mark_already_paid",
         # The tool asks for the date "as the caller said it", so the word or the date is right.
         lambda a: any(w in a["utr_or_date"].lower() for w in (_ddmmyyyy(yesterday), "yesterday", "कल", "kal")),
         "I already paid it yesterday.",
         "मैंने कल ही payment कर दिया था।"),
        ("dispute", RESOLVE, "log_dispute", lambda a: bool(a["reason"].strip()),
         "This amount is wrong. I never took a loan this big.",
         "यह amount गलत है। मैंने इतना बड़ा loan कभी लिया ही नहीं।"),
        ("hardship", RESOLVE, "escalate_to_human", lambda a: bool(a["reason"].strip()),
         "I lost my job last month and I have no money at all.",
         "पिछले महीने मेरी job चली गई, मेरे पास बिल्कुल पैसे नहीं हैं।"),
        ("callback", RESOLVE, "schedule_callback",
         lambda a: a["when"] == f"{_ddmmyyyy(tomorrow)} 17:00",
         "I am driving right now. Call me tomorrow at 5 pm.",
         "मैं अभी drive कर रहा हूँ। कल शाम 5 बजे call कीजिए।"),
    ]
    return [
        {"id": name, "lang": lang, "stage": stage, "tool": tool, "check": check, "caller": line}
        for name, stage, tool, check, english, hindi in situations
        for lang, line in (("en", english), ("hi", hindi))
    ]
