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

Relationship to bert_reference_ner_finetune.py: same fine-tuning FRAMEWORK
(Hugging Face Trainer, same base model, same overall load-tokenize-train-
evaluate shape), applied to a different TASK TYPE. This script does
*sequence* classification -- one label for the whole ticket text. The NER
script does *token* classification -- one label per word. That difference
shows up in: which model class is used
(AutoModelForSequenceClassification here vs AutoModelForTokenClassification
there), how data is tokenized (plain text here vs pre-split words there,
needing label alignment to sub-word pieces), and which metrics apply
(accuracy/macro-F1 here vs entity-level seqeval metrics there).
"""
import pandas as pd  # reads tickets_dataset.csv into a DataFrame
from sklearn.model_selection import train_test_split  # splits data into train/test portions
from sklearn.preprocessing import LabelEncoder  # converts text category names into integer ids

from datasets import Dataset  # Hugging Face's dataset container, the format Trainer expects
from transformers import (
    AutoTokenizer,                     # turns raw ticket text into BERT's numeric input format
    AutoModelForSequenceClassification,  # DistilBERT + a whole-sequence classification head on top
    TrainingArguments,                    # bundles training hyperparameters/settings
    Trainer,                               # runs the training/evaluation loop for us
)
import numpy as np  # used for argmax over the model's per-class scores
from sklearn.metrics import accuracy_score, f1_score  # standard classification metrics

MODEL_NAME = "distilbert-base-uncased"  # small + fast; swap for "bert-base-uncased" if you want full BERT

# --- Load and prepare the labeled data ------------------------------------
df = pd.read_csv("tickets_dataset.csv")  # the CSV project1_ticket_classification.py generated (ticket_text, category)
le = LabelEncoder()  # will map category strings ("Hardware", "Software", ...) to integers (0, 1, ...)
df["label"] = le.fit_transform(df["category"])  # add an integer "label" column; le remembers the string<->int mapping

# Split into train/test the same way project1_ticket_classification.py
# does -- stratify=df["label"] keeps the category proportions similar in
# both splits, so no split accidentally ends up missing a whole category.
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])

# Convert the two pandas DataFrames into Hugging Face Dataset objects,
# keeping only the columns the model actually needs (the raw text and the
# integer label). reset_index(drop=True) renumbers rows 0..n after the
# split shuffled/dropped rows, which Dataset.from_pandas expects.
train_ds = Dataset.from_pandas(train_df[["ticket_text", "label"]].reset_index(drop=True))
test_ds = Dataset.from_pandas(test_df[["ticket_text", "label"]].reset_index(drop=True))

# Downloads (or loads from local cache) the WordPiece tokenizer matching
# distilbert-base-uncased -- this is the internet-dependent step that
# fails in this sandbox (huggingface.co is blocked here).
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def tokenize_fn(batch):
    # Converts each ticket's raw text into BERT's numeric token ids.
    # padding="max_length" pads every example to the same length (64
    # tokens) so they can be batched into one tensor; truncation=True cuts
    # off anything longer than that instead of erroring out. Unlike the
    # NER script, there's no label alignment needed here -- each ticket
    # gets exactly ONE label for the whole text, so nothing needs to be
    # mapped onto individual sub-word tokens.
    return tokenizer(batch["ticket_text"], padding="max_length", truncation=True, max_length=64)

# .map(..., batched=True) applies tokenize_fn to the whole dataset
# efficiently, in batches, rather than one ticket at a time.
train_ds = train_ds.map(tokenize_fn, batched=True)
test_ds = test_ds.map(tokenize_fn, batched=True)

# Load DistilBERT's pretrained weights, with a NEW (randomly initialized)
# classification head on top sized for our number of ticket categories
# (len(le.classes_) -- e.g. 5 for Hardware/Software/Network/Account &
# Access/Security).
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(le.classes_)
)

def compute_metrics(eval_pred):
    # Trainer calls this after each evaluation pass, handing us the raw
    # model outputs (logits, i.e. per-category scores) and the true labels.
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)  # pick the single highest-scoring category per ticket
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),  # same metric project1_ticket_classification.py reports, for direct comparison
    }

# All the training hyperparameters/settings in one place.
training_args = TrainingArguments(
    output_dir="./bert_ticket_clf",     # where Trainer would save checkpoints (unused here since save_strategy="no")
    num_train_epochs=3,                    # how many full passes over the training data
    per_device_train_batch_size=16,          # how many tickets per training step
    per_device_eval_batch_size=32,             # how many tickets per evaluation step (can be larger, no gradients needed)
    eval_strategy="epoch",                       # run evaluation once after every full epoch
    save_strategy="no",                            # don't write model checkpoints to disk (this is a reference/demo script)
    logging_steps=20,                                # print training loss every 20 steps
    learning_rate=2e-5,                                # how big a step to take when updating weights each batch
)

# Trainer wires together the model, data, and settings, and implements the
# actual training loop (forward pass, loss, backward pass, optimizer step)
# so we don't have to write it by hand.
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    trainer.train()             # actually runs the fine-tuning loop (this is the slow, GPU-hungry step)
    metrics = trainer.evaluate()  # runs one more evaluation pass and returns the compute_metrics() dict
    print(metrics)
    # Expect this to beat the TF-IDF baseline, especially macro-F1 on the
    # minority-phrasing edge cases, once trained on a real (larger, noisier)
    # ticket dataset -- the synthetic templated data here is easy enough
    # that TF-IDF already does well, so the gap will be more visible on
    # real production text.
