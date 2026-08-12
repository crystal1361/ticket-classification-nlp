"""
Reference: fine-tuning DistilBERT for ticket classification.
==============================================================
NOT executed in this environment: this sandbox's network allowlist blocks
huggingface.co, so `from_pretrained(...)` cannot download weights/tokenizer
here. This script is complete and correct -- run it on your own machine or
a Colab notebook (with internet + ideally a GPU; CPU fine-tuning works too,
just slower).

Install once: pip install transformers datasets torch accelerate

It reuses tickets_dataset.csv produced by project1_ticket_classification.py,
so run that script first.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

MODEL_NAME = "distilbert-base-uncased"  # small + fast; swap for "bert-base-uncased" if you want full BERT

df = pd.read_csv("tickets_dataset.csv")
le = LabelEncoder()
df["label"] = le.fit_transform(df["category"])

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
train_ds = Dataset.from_pandas(train_df[["ticket_text", "label"]].reset_index(drop=True))
test_ds = Dataset.from_pandas(test_df[["ticket_text", "label"]].reset_index(drop=True))

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    return tokenizer(batch["ticket_text"], padding="max_length", truncation=True, max_length=64)

train_ds = train_ds.map(tokenize_fn, batched=True)
test_ds = test_ds.map(tokenize_fn, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(le.classes_)
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

training_args = TrainingArguments(
    output_dir="./bert_ticket_clf",
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=20,
    learning_rate=2e-5,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    trainer.train()
    metrics = trainer.evaluate()
    print(metrics)
    # Expect this to beat the TF-IDF baseline, especially macro-F1 on the
    # minority-phrasing edge cases, once trained on a real (larger, noisier)
    # ticket dataset -- the synthetic templated data here is easy enough
    # that TF-IDF already does well, so the gap will be more visible on
    # real production text.
