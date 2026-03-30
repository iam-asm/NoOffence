"""
train.py
────────
Fine-tuning script for the BERT emotion classifier on custom data.

NOTE: This is an optional step. The app works perfectly using the
pre-trained 'bhadresh-savani/bert-base-uncased-emotion' model.
Only run this if you want to train on your own labelled data.

RECOMMENDED: Run this on Google Colab with a GPU runtime.
Local training without a GPU will be very slow.

Labels must be one of: joy, sadness, anger, fear, love, surprise
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

# ── Config ─────────────────────────────────────────────────────────────────────
DATA_PATH      = "data/tone_data.csv"
MODEL_NAME     = "bert-base-uncased"
OUTPUT_DIR     = "models/fine_tuned_bert"
NUM_EPOCHS     = 5
BATCH_SIZE     = 8
LEARNING_RATE  = 2e-5
MAX_LENGTH     = 128

# ── Load & prepare data ────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df)} samples.")
print(df["label"].value_counts())

le = LabelEncoder()
df["label_id"] = le.fit_transform(df["label"])

train_df, val_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)


def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )


train_dataset = Dataset.from_pandas(train_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))
val_dataset   = Dataset.from_pandas(val_df[["text", "label_id"]].rename(columns={"label_id": "labels"}))

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset   = val_dataset.map(tokenize, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
val_dataset.set_format("torch",   columns=["input_ids", "attention_mask", "labels"])

# ── Model ──────────────────────────────────────────────────────────────────────
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(le.classes_),
    id2label={i: l for i, l in enumerate(le.classes_)},
    label2id={l: i for i, l in enumerate(le.classes_)},
)

# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, average="weighted"),
    }

# ── Training ───────────────────────────────────────────────────────────────────
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_dir="./logs",
    report_to="none",   # change to "wandb" if you want experiment tracking
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    print("Starting training...")
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}/")
    print("To use the fine-tuned model in app.py, change MODEL_NAME to:")
    print(f"  '{OUTPUT_DIR}'")
