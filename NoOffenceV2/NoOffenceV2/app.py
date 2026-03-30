import streamlit as st
from transformers import pipeline
from utils.preprocessor import clean_text
from utils.t5_rewriter import T5Rewriter
import pandas as pd
import altair as alt

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="No Offence",
    page_icon="💬",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .emotion-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 1rem;
        margin-bottom: 8px;
    }
    .rewrite-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        border-left: 4px solid #7c6af7;
    }
    .history-item {
        background: #f5f5f5;
        border-radius: 8px;
        padding: 10px 14px;
        margin-bottom: 6px;
        font-size: 0.9rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Emotion color map ──────────────────────────────────────────────────────────
EMOTION_COLORS = {
    "joy":      "#f9c74f",
    "sadness":  "#577590",
    "anger":    "#f94144",
    "fear":     "#9b5de5",
    "love":     "#f4a261",
    "surprise": "#43aa8b",
}

STYLES = [
    "Polite", "Formal (Corporate)", "Gen Z",
    "Friendly", "Sarcastic", "Passive-Aggressive",
    "Motivational", "Dramatic",
]

# ── Load models (cached) ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading emotion classifier…")
def load_emotion_classifier():
    return pipeline(
        "text-classification",
        model="bhadresh-savani/bert-base-uncased-emotion",
        top_k=None,
    )

@st.cache_resource(show_spinner="Loading T5 rewriter…")
def load_rewriter():
    return T5Rewriter()

emotion_clf = load_emotion_classifier()
rewriter    = load_rewriter()

# ── Session state ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []   # list of {text, emotion, score}

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("💬 No Offence")
st.caption("Detect the tone of any message — and rewrite it however you like using T5.")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_main, tab_compare, tab_history = st.tabs(
    ["🔍 Analyse & Rewrite", "⚖️ Compare Two Texts", "📜 History"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Analyse & Rewrite
# ══════════════════════════════════════════════════════════════════════════════
with tab_main:
    user_input = st.text_area(
        "Enter your message",
        placeholder="Type something like: 'You never listen to me!'",
        height=130,
    )

    selected_styles = st.multiselect(
        "Choose rewrite styles",
        STYLES,
        default=["Polite", "Formal (Corporate)", "Gen Z"],
    )

    col_btn, col_clear = st.columns([1, 5])
    with col_btn:
        analyse_btn = st.button("Analyse ✨", type="primary")
    with col_clear:
        if st.button("Clear"):
            st.session_state.history = []
            st.rerun()

    if analyse_btn and user_input.strip():
        cleaned = clean_text(user_input)

        with st.spinner("Detecting emotion…"):
            results = emotion_clf(cleaned)[0]
            results_sorted = sorted(results, key=lambda x: x["score"], reverse=True)
            top = results_sorted[0]
            top_emotion = top["label"]
            top_score   = top["score"]

        # Save to history
        st.session_state.history.append({
            "text":    user_input[:80] + ("…" if len(user_input) > 80 else ""),
            "emotion": top_emotion,
            "score":   round(top_score * 100, 1),
        })

        # ── Emotion result ─────────────────────────────────────────────────────
        color = EMOTION_COLORS.get(top_emotion, "#aaa")
        st.markdown(f"""
        <div>
            <span class="emotion-badge" style="background:{color}20; color:{color}; border:1.5px solid {color};">
                {top_emotion.upper()}
            </span>
            &nbsp; Confidence: <b>{top_score*100:.1f}%</b>
        </div>
        """, unsafe_allow_html=True)

        # ── Emotion breakdown chart ────────────────────────────────────────────
        with st.expander("📊 Full emotion breakdown"):
            chart_data = pd.DataFrame({
                "Emotion": [r["label"] for r in results_sorted],
                "Score":   [round(r["score"] * 100, 2) for r in results_sorted],
            })
            chart = (
                alt.Chart(chart_data)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Emotion", sort=None),
                    y=alt.Y("Score", title="Confidence (%)"),
                    color=alt.Color("Emotion", legend=None,
                                    scale=alt.Scale(
                                        domain=list(EMOTION_COLORS.keys()),
                                        range=list(EMOTION_COLORS.values()),
                                    )),
                    tooltip=["Emotion", "Score"],
                )
                .properties(height=250)
            )
            st.altair_chart(chart, use_container_width=True)

        # ── T5 Rewrites ────────────────────────────────────────────────────────
        if selected_styles:
            st.subheader("✍️ T5 Rewrites")
            with st.spinner("Generating rewrites with T5…"):
                for style in selected_styles:
                    rewritten = rewriter.rewrite(cleaned, style, top_emotion)
                    st.markdown(f"""
                    <div class="rewrite-card">
                        <small style="color:#a0a0b0; font-weight:600;">{style}</small><br>
                        {rewritten}
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("Select at least one style above to see rewrites.")

    elif analyse_btn:
        st.warning("Please enter some text first.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Compare Mode
# ══════════════════════════════════════════════════════════════════════════════
with tab_compare:
    st.subheader("Compare the tone of two messages side by side")
    col_a, col_b = st.columns(2)
    with col_a:
        text_a = st.text_area("Message A", height=120, key="compare_a")
    with col_b:
        text_b = st.text_area("Message B", height=120, key="compare_b")

    if st.button("Compare 🔄", type="primary"):
        if text_a.strip() and text_b.strip():
            results_a = emotion_clf(clean_text(text_a))[0]
            results_b = emotion_clf(clean_text(text_b))[0]

            top_a = max(results_a, key=lambda x: x["score"])
            top_b = max(results_b, key=lambda x: x["score"])

            col1, col2 = st.columns(2)
            for col, top, label in [(col1, top_a, "A"), (col2, top_b, "B")]:
                with col:
                    color = EMOTION_COLORS.get(top["label"], "#aaa")
                    st.markdown(f"""
                    <div style="text-align:center; padding: 20px; border-radius:12px;
                                border: 2px solid {color}; background: {color}18;">
                        <div style="font-size:2rem;">{top['label'].upper()}</div>
                        <div style="color:{color}; font-size:1.2rem; font-weight:600;">
                            {top['score']*100:.1f}%
                        </div>
                        <div style="font-size:0.85rem; color:#888;">Message {label}</div>
                    </div>
                    """, unsafe_allow_html=True)

            # Overlay chart
            st.markdown("#### Emotion Score Comparison")
            emotions_union = list({r["label"] for r in results_a + results_b})
            score_map_a = {r["label"]: r["score"] * 100 for r in results_a}
            score_map_b = {r["label"]: r["score"] * 100 for r in results_b}

            rows = []
            for e in emotions_union:
                rows.append({"Emotion": e, "Score": score_map_a.get(e, 0), "Message": "A"})
                rows.append({"Emotion": e, "Score": score_map_b.get(e, 0), "Message": "B"})

            df_cmp = pd.DataFrame(rows)
            chart_cmp = (
                alt.Chart(df_cmp)
                .mark_bar()
                .encode(
                    x=alt.X("Emotion"),
                    y=alt.Y("Score", title="Confidence (%)"),
                    color="Message:N",
                    xOffset="Message:N",
                    tooltip=["Emotion", "Message", "Score"],
                )
                .properties(height=280)
            )
            st.altair_chart(chart_cmp, use_container_width=True)
        else:
            st.warning("Please fill in both message boxes.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — History
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.subheader("Session History")
    if not st.session_state.history:
        st.info("Nothing analysed yet. Go to the first tab and try something!")
    else:
        for i, item in enumerate(reversed(st.session_state.history), 1):
            color = EMOTION_COLORS.get(item["emotion"], "#aaa")
            st.markdown(f"""
            <div class="history-item">
                <b>#{len(st.session_state.history) - i + 1}</b> &nbsp;
                <span style="color:{color}; font-weight:600;">[{item['emotion'].upper()} {item['score']}%]</span>
                &nbsp; {item['text']}
            </div>
            """, unsafe_allow_html=True)

        # Download history as CSV
        df_hist = pd.DataFrame(st.session_state.history)
        st.download_button(
            "⬇️ Download history as CSV",
            data=df_hist.to_csv(index=False),
            file_name="tone_history.csv",
            mime="text/csv",
        )
