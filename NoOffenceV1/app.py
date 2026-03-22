from email import utils

import streamlit as st
from transformers import pipeline
from utils.preprocessor import clean_text
from utils.rewriter import REWRITES

st.write("System Check: If you see this, Streamlit is working!")

# --- 1. SET UP THE REWRITE DATA ---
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

# --- 2. LOAD BERT MODEL ---
@st.cache_resource
def load_classifier():
    # We use a BERT-based model specifically trained for sentiment/tone
    # 'bhadresh-savani/bert-base-uncased-emotion' detects: sadness, joy, love, anger, fear, surprise
    return pipeline("text-classification", model="bhadresh-savani/bert-base-uncased-emotion")

classifier = load_classifier()

# --- 3. STREAMLIT UI ---
st.set_page_config(page_title="No Offence", page_icon="🚫")

st.title("🚫 No Offence")
st.markdown("### BERT-Powered Tone Detector & Rewriter")
st.divider()

# Input section
user_input = st.text_area("Type your message here:", placeholder="e.g., This code is garbage.")

if user_input:
    # Prediction
    prediction = classifier(user_input)[0]
    tone = prediction['label'].capitalize()
    score = prediction['score']

    # Display Result
    st.subheader(f"Detected Tone: {tone}")
    st.progress(score)
    st.caption(f"Confidence: {round(score * 100, 2)}%")

    st.divider()

    # Rewrite section
    st.subheader("Rewrite into a different style:")
    selected_style = st.selectbox("Choose a target style:", list(REWRITES.keys()))

    if st.button("Generate Variations"):
        variations = REWRITES[selected_style]
        
        st.write(f"**Options for {selected_style} style:**")
        for i, var in enumerate(variations, 1):
            st.success(f"{i}. {var}")

# --- 4. FOOTER ---
st.sidebar.info("This project uses a BERT-base model for classification and a template-based engine for rewriting.")