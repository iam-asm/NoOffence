"""
t5_rewriter.py
──────────────
Uses google/flan-t5-small to rewrite text in different tone styles.
Flan-T5 is instruction-tuned, which means it responds much better to
natural language prompts than vanilla T5 — no fine-tuning needed for
our use case.
"""

from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

# Instruction prompt templates for each style.
# Flan-T5 was trained to follow natural language instructions,
# so we just frame it as a rewrite task.
# Multi-Shot Instruction Prompts - AI ko strict pattern sikhane ke liye
STYLE_PROMPTS = {
    "Polite": (
        "Rewrite the following text politely.\n\n"
        "Text: Fix this now.\nRewrite: Could you please help me fix this?\n"
        "Text: Give me the file.\nRewrite: Would you mind sharing the file with me?\n"
        "Text: {text}\nRewrite:"
    ),
    "Formal (Corporate)": (
        "Rewrite the following text in a professional, corporate email style.\n\n"
        "Text: I need a break.\nRewrite: I am writing to request some time off.\n"
        "Text: You are wrong.\nRewrite: I believe there might be a misunderstanding regarding this matter.\n"
        "Text: {text}\nRewrite:"
    ),
    "Gen Z": (
        "Rewrite the following text using Gen Z internet slang.\n\n"
        "Text: This is very good.\nRewrite: This is straight fire, no cap fr fr.\n"
        "Text: I am too tired to work.\nRewrite: I'm literally exhausted, it's giving major burnout vibes.\n"
        "Text: {text}\nRewrite:"
    ),
    "Friendly": (
        "Rewrite the following text in a warm, friendly tone.\n\n"
        "Text: Give me the report.\nRewrite: Hey! Could you please share the report with me?\n"
        "Text: I will come late.\nRewrite: Hey guys, I'll be running a little late today, see you soon!\n"
        "Text: {text}\nRewrite:"
    ),
    "Sarcastic": (
        "Rewrite the following text to be highly sarcastic and dry.\n\n"
        "Text: I am very tired.\nRewrite: Oh joy, I just have endless amounts of energy today.\n"
        "Text: You made a mistake.\nRewrite: Wow, what an absolute stroke of genius you just pulled off.\n"
        "Text: {text}\nRewrite:"
    ),
    "Passive-Aggressive": (
        "Rewrite the following text to be passive-aggressive.\n\n"
        "Text: You forgot to lock the door.\nRewrite: I guess locking doors just isn't our thing anymore, is it?\n"
        "Text: Clean your desk.\nRewrite: It's so nice how you've decided to decorate your desk with all this trash.\n"
        "Text: {text}\nRewrite:"
    ),
    "Motivational": (
        "Rewrite the following text to be motivational and inspiring.\n\n"
        "Text: This is too hard.\nRewrite: Every great challenge is an opportunity to grow! You can do this!\n"
        "Text: I failed the test.\nRewrite: Setbacks are just setups for comebacks! Keep pushing forward!\n"
        "Text: {text}\nRewrite:"
    ),
    "Dramatic": (
        "Rewrite the following text to be overly dramatic and theatrical.\n\n"
        "Text: It is raining outside.\nRewrite: The heavens have opened up and are weeping upon us!\n"
        "Text: I lost my keys.\nRewrite: A tragedy has struck! My keys have vanished into the abyss!\n"
        "Text: {text}\nRewrite:"
    ),
}

# Generation hyperparameters - BALANCED MODE
GENERATION_CONFIG = {
    "max_new_tokens":     80,
    "do_sample":          True,  # Creativity wapas on karni padegi
    "temperature":        0.7,   # 0.9 (Crazy) aur 0.0 (Copy-paste) ke beech ka perfect balance
    "top_p":              0.9,   # Faltu/gibberish words ko block karega
    "repetition_penalty": 1.2,   # Ek hi baat baar-baar bolne se rokega
}

class T5Rewriter:
    """
    Wraps Flan-T5-small for instruction-based tone rewriting.
    The model is loaded once and reused across all calls.
    """

    MODEL_NAME = "google/flan-t5-base"

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = T5Tokenizer.from_pretrained(self.MODEL_NAME)
        self.model = T5ForConditionalGeneration.from_pretrained(self.MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()

    def rewrite(self, text: str, style: str, detected_emotion: str = "") -> str:
        """
        Rewrite `text` in the given `style`.

        Args:
            text:             The cleaned input text.
            style:            One of the keys in STYLE_PROMPTS.
            detected_emotion: The top emotion label (unused in prompt but
                              available for future conditional logic).

        Returns:
            The rewritten string.
        """
        template = STYLE_PROMPTS.get(style, STYLE_PROMPTS["Polite"])
        prompt   = template.format(text=text.strip())

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                **GENERATION_CONFIG,
            )

        rewritten = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Basic fallback: if T5 returns something too short or empty, note it
        if len(rewritten.strip()) < 5:
            rewritten = f"[T5 could not generate a rewrite for this style. Try a longer input.]"

        return rewritten
