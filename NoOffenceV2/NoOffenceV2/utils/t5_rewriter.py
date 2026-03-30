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
STYLE_PROMPTS = {
    "Polite": (
        "Rewrite the following message to sound very polite and respectful, "
        "while keeping the same meaning:\n\n{text}"
    ),
    "Formal (Corporate)": (
        "Rewrite the following message in a professional, corporate tone "
        "suitable for a workplace email:\n\n{text}"
    ),
    "Gen Z": (
        "Rewrite the following message using Gen Z slang and casual internet "
        "language. Use words like 'lowkey', 'no cap', 'fr', 'vibe', 'it's giving':\n\n{text}"
    ),
    "Friendly": (
        "Rewrite the following message in a warm, friendly, and approachable tone "
        "as if talking to a close friend:\n\n{text}"
    ),
    "Sarcastic": (
        "Rewrite the following message with light sarcasm and dry humour, "
        "while still conveying the original point:\n\n{text}"
    ),
    "Passive-Aggressive": (
        "Rewrite the following message in a passive-aggressive tone — "
        "technically polite on the surface but clearly annoyed underneath:\n\n{text}"
    ),
    "Motivational": (
        "Rewrite the following message in a highly motivational and uplifting tone, "
        "like an inspiring coach or speaker:\n\n{text}"
    ),
    "Dramatic": (
        "Rewrite the following message in an extremely dramatic, over-the-top theatrical tone, "
        "as if it were a scene in a soap opera:\n\n{text}"
    ),
}

# Generation hyperparameters — tweak these if outputs feel too short/repetitive
GENERATION_CONFIG = {
    "max_new_tokens":     120,
    "min_length":         20,
    "num_beams":          4,
    "no_repeat_ngram_size": 3,
    "early_stopping":     True,
    "temperature":        0.9,
    "do_sample":          True,
    "top_p":              0.92,
}


class T5Rewriter:
    """
    Wraps Flan-T5-small for instruction-based tone rewriting.
    The model is loaded once and reused across all calls.
    """

    MODEL_NAME = "google/flan-t5-small"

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
