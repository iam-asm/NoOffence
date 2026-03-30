# 💬 No Offence — V2

> Detect the tone of any message and rewrite it in 8 different styles using T5.

A Streamlit NLP web app that combines a BERT-based emotion classifier with a
Flan-T5 neural rewriter — no API keys, no cloud costs, fully local.

---

## What's New in V2

| Feature | V1 | V2 |
|---|---|---|
| Tone detection | ✅ BERT | ✅ BERT (same, it's good) |
| Rewrites | ❌ Static templates | ✅ **Flan-T5 neural generation** |
| Emotion breakdown | ❌ Top-1 only | ✅ Full bar chart (all 6 emotions) |
| Compare mode | ❌ | ✅ Side-by-side tone comparison |
| History panel | ❌ | ✅ Session history + CSV download |
| UI | Single page | ✅ Tabbed, styled with Altair charts |

---

## Project Structure

```
NoOffenceV2/
├── app.py                  ← Main Streamlit app
├── train.py                ← Optional fine-tuning script (BERT)
├── requirements.txt
├── data/
│   └── tone_data.csv       ← 30 labelled examples
└── utils/
    ├── __init__.py
    ├── preprocessor.py     ← Text cleaning
    ├── t5_rewriter.py      ← Flan-T5 neural rewriter (new in V2)
    └── rewriter.py         ← Legacy template rewriter (kept for reference)
```

---

## Models Used

### 1. `bhadresh-savani/bert-base-uncased-emotion`
- Used for **emotion detection**
- Classifies text into: `joy`, `sadness`, `anger`, `fear`, `love`, `surprise`
- ~440MB download on first run (cached afterwards)

### 2. `google/flan-t5-small`
- Used for **tone rewriting**
- Instruction-tuned T5 — responds to natural language prompts
- ~300MB download on first run (cached afterwards)
- Supports all 8 style rewrites out of the box without fine-tuning

---

## Where Should I Run This?

### ✅ Recommended: Google Colab (Free)

If your laptop doesn't have a GPU (most don't), Colab is the best option.
T5 inference on CPU is slow (~5–15 seconds per rewrite on an average laptop),
but on Colab's free T4 GPU it's under 1 second.

**Colab setup (copy-paste this into a Colab cell):**

```python
# Cell 1 — Install deps
!pip install streamlit transformers torch sentencepiece datasets scikit-learn altair accelerate pyngrok -q

# Cell 2 — Clone or upload your project, then run:
!git clone https://github.com/YOUR_USERNAME/NoOffenceV2.git
%cd NoOffenceV2

# Cell 3 — Start the app with a public tunnel
from pyngrok import ngrok
import subprocess, time

proc = subprocess.Popen(["streamlit", "run", "app.py", "--server.port=8501"])
time.sleep(5)
public_url = ngrok.connect(8501)
print("Open this URL:", public_url)
```

You'll get a public link you can share with anyone.

---

### ✅ Also Fine: VS Code / Local (if you have 8GB+ RAM)

Running locally is fine for development and testing.
First load will take 1–2 minutes to download the models.
After that, they're cached in `~/.cache/huggingface/`.

CPU inference is usable, just not instant.
Each rewrite style takes ~3–10 seconds on CPU depending on your machine.

---

## Local Installation & Running

### Step 1 — Create a virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ This will download ~750MB of packages including PyTorch.
> Make sure you're on a good connection.

### Step 3 — Run the app

```bash
streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

> **First run:** The models will be downloaded automatically (~750MB total).
> This only happens once — they're cached for all future runs.

---

## Is It Expensive / Time-Consuming?

| Setup | Cost | First-run model download | Per-rewrite speed |
|---|---|---|---|
| Google Colab (free) | Free | ~2 min | < 1 sec (GPU) |
| Local CPU (no GPU) | Free | ~2 min | 3–10 sec |
| Local with GPU | Free | ~2 min | < 1 sec |

No API keys. No paid services. Fully offline after first download.

---

## Optional: Fine-Tuning BERT on Custom Data

If you want to train the emotion classifier on your own labelled data:

1. Add more rows to `data/tone_data.csv` — the more the better (aim for 200+ per label)
2. Run the training script **(on Colab with GPU)**:

```bash
python train.py
```

3. After training, update `app.py` to load from `models/fine_tuned_bert` instead

---

## Rewrite Styles

| Style | What it does |
|---|---|
| Polite | Respectful, considerate phrasing |
| Formal (Corporate) | Workplace-appropriate, professional tone |
| Gen Z | Slang, internet language, casual vibes |
| Friendly | Warm and approachable like talking to a friend |
| Sarcastic | Dry humour with subtle shade |
| Passive-Aggressive | Technically polite but clearly annoyed |
| Motivational | Hype-coach energy |
| Dramatic | Full soap opera mode |

---

## Dependencies

See `requirements.txt`. Key packages:

- `streamlit` — Web UI
- `transformers` — BERT + Flan-T5
- `torch` — Model inference
- `sentencepiece` — Required for T5 tokenizer
- `altair` — Interactive emotion charts
- `datasets` — Used in training script
- `scikit-learn` — Label encoding in training script

---

## Known Limitations

- T5-small is a relatively small model. Rewrites are coherent but not always
  perfect — longer inputs generally produce better outputs.
- The emotion classifier has 6 fixed emotion classes. It doesn't detect
  neutral tone — everything gets classified as one of the 6.
- CPU inference for T5 is noticeably slow. Use Colab for demos.

---

## Credits

Built by [iam-asm](https://github.com/iam-asm) and Mrutyunjaya Satapathy.
V2 expanded with T5 rewriting, compare mode, and session history.
