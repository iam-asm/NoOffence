import re

def clean_text(text):
    """
    Basic cleaning: remove extra whitespace and lowercase the text.
    """
    text = text.strip().lower()
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with one
    return text

def get_word_count(text):
    return len(text.split())