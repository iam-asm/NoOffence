"""
rewriter.py
───────────
Legacy template-based rewriter kept for reference.
The main app now uses T5Rewriter from t5_rewriter.py instead.
These templates were the V1 approach — static string substitutions.
"""

TEMPLATES = {
    "Polite": lambda t: f"I hope this message finds you well. {t} I appreciate your understanding.",
    "Formal (Corporate)": lambda t: f"Please be advised that: {t} Kindly acknowledge receipt at your earliest convenience.",
    "Gen Z": lambda t: f"ok so no cap, {t.lower()} and honestly? it's giving chaos fr fr 💀",
    "Friendly": lambda t: f"Hey! Just wanted to say — {t} Hope that makes sense, let me know! 😊",
    "Sarcastic": lambda t: f"Oh wow, great news: {t} Totally unexpected. Truly.",
    "Passive-Aggressive": lambda t: f"That's fine. It's absolutely fine. {t} No worries at all. Really.",
    "Motivational": lambda t: f"You've got this! {t} Every challenge is just a stepping stone. Keep pushing! 💪",
    "Dramatic": lambda t: f"*gasps* After everything — EVERYTHING — that has happened... {t} The audacity. The NERVE.",
}


def template_rewrite(text: str, style: str) -> str:
    fn = TEMPLATES.get(style)
    if fn:
        return fn(text)
    return text
