# Move the REWRITES dictionary from app.py to here
REWRITES = {
    "Polite": [
        "Could you please look into this?",
        "I would really appreciate it if you could check this.",
        "When you have a moment, could you give this a look? Thanks!"
    ],
    "Formal (Corporate)": [
        "Kindly review this at your earliest convenience.",
        "This matter requires your attention.",
        "Please provide your feedback on the attached items."
    ],
    "Gen Z": [
        "Bruh this ain’t it 😭",
        "Lowkey needs fixing asap",
        "This is giving... error vibes. Bestie, fix it?"
    ],
    "Friendly": [
        "Hey, maybe we can fix this together?",
        "Just a small fix needed here 🙂",
        "Hope you're having a good day! Could you tweak this?"
    ],
    "Sarcastic": [
        "Oh wow, this is just perfect 😄",
        "Yeah, because this totally works. Obviously.",
        "Groundbreaking. Truly a masterpiece of an error."
    ],
    "Passive-aggressive": [
        "I thought this would have been done already.",
        "Interesting way to handle this. Not how I'd do it, but okay.",
        "Per my previous email, this is still an issue."
    ],
    "Motivational": [
        "We can definitely improve this!",
        "Let’s make this even better 💪",
        "You've got this! Just a few more tweaks to greatness."
    ],
    "Dramatic": [
        "This is an absolute disaster!",
        "Everything depends on fixing this now!",
        "The world as we know it will end if this isn't resolved."
    ]
}

def get_suggestions(style):
    return REWRITES.get(style, ["No variations found for this style."])