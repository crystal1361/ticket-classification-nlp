"""
Reference: fine-tuning BERT for IT-ticket entity recognition (token classification)
======================================================================================
NOT executed in this environment (huggingface.co is blocked in this sandbox's
network allowlist). Run locally/Colab: pip install transformers datasets torch seqeval

This replaces bert_reference_ner.py, which called an off-the-shelf model
(dslim/bert-base-NER) whose label set (PER/ORG/LOC/MISC, trained on news
text) doesn't match our entities at all -- it can't output DEVICE/APP/
ERROR_CODE/ROOM because it was never trained to. This script instead
fine-tunes AutoModelForTokenClassification on OUR OWN weakly-labeled data
(ner_train.conll / ner_test.conll, produced by
weak_supervision_ner_labels.py -- run that script first).

Key difference from bert_reference_finetune.py: that one does *sequence*
classification (one label for the whole ticket). This one does *token*
classification (one label per token) -- different model head
(AutoModelForTokenClassification vs AutoModelForSequenceClassification),
and the tricky part is aligning our word-level BIO labels to BERT's
wordpiece sub-token boundaries, handled in tokenize_and_align_labels() below.
"""
import numpy as np  # used for argmax over the model's per-token class scores
from datasets import Dataset  # Hugging Face's in-memory dataset container, expected by Trainer
from transformers import (
    AutoTokenizer,                      # turns raw words into BERT's numeric sub-word tokens
    AutoModelForTokenClassification,     # DistilBERT + a per-token classification head on top
    TrainingArguments,                   # bundles all the training hyperparameters/settings
    Trainer,                             # runs the actual training/evaluation loop for us
    DataCollatorForTokenClassification,  # pads batches of variable-length sentences to the same length
)
from seqeval.metrics import classification_report, f1_score, accuracy_score  # NER-specific (entity-level) metrics

MODEL_NAME = "distilbert-base-uncased"  # same pretrained base model used in bert_reference_finetune.py


def read_conll(path):
    # Reads the CoNLL file weak_supervision_ner_labels.py wrote, and
    # rebuilds it into two parallel lists: one list of sentences (each a
    # list of words), and one list of matching tag sequences.
    sentences, labels = [], []
    tokens, tags = [], []  # accumulate the CURRENT sentence's words/tags as we read line by line
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")  # strip the trailing newline character
            if not line:
                # A blank line means "end of sentence" in CoNLL format.
                if tokens:
                    sentences.append(tokens)
                    labels.append(tags)
                    tokens, tags = [], []  # reset accumulators for the next sentence
                continue
            tok, tag = line.split("\t")  # each non-blank line is "word<TAB>tag"
            tokens.append(tok)
            tags.append(tag)
    if tokens:  # catch the last sentence if the file doesn't end with a blank line
        sentences.append(tokens)
        labels.append(tags)
    return sentences, labels


# Load both the training and test portions of our weakly-labeled data.
train_tokens, train_tags = read_conll("ner_train.conll")
test_tokens, test_tags = read_conll("ner_test.conll")

# BERT models predict class INDICES (0, 1, 2...), not text labels like
# "B-DEVICE" -- so we build a lookup table in both directions. sorted()
# just gives a stable, reproducible ordering across runs.
label_list = sorted({t for seq in train_tags + test_tags for t in seq})  # e.g. ["B-APP", "B-DEVICE", ..., "O"]
label2id = {l: i for i, l in enumerate(label_list)}  # "B-DEVICE" -> 2 (for example)
id2label = {i: l for l, i in label2id.items()}         # 2 -> "B-DEVICE" (the reverse lookup)

# Wrap our plain Python lists into Hugging Face Dataset objects, which is
# the format Trainer expects. ner_tags are converted from text labels to
# integer ids here using label2id.
train_ds = Dataset.from_dict({
    "tokens": train_tokens,
    "ner_tags": [[label2id[t] for t in seq] for seq in train_tags],
})
test_ds = Dataset.from_dict({
    "tokens": test_tokens,
    "ner_tags": [[label2id[t] for t in seq] for seq in test_tags],
})

# Downloads (or loads from local cache) the WordPiece tokenizer that
# matches distilbert-base-uncased -- this is the internet-dependent step
# that fails in this sandbox (huggingface.co is blocked here).
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)


def tokenize_and_align_labels(batch):
    # BERT splits words into wordpieces (e.g. "Xcode" -> "X", "##code"), so
    # our one-label-per-word BIO tags need to be re-mapped onto BERT's
    # sub-token boundaries. Standard approach: label the first sub-token of
    # each word with the real tag, label the rest with -100 (ignored by the
    # loss function), and ignore special tokens ([CLS]/[SEP]) the same way.
    tokenized = tokenizer(
        batch["tokens"],           # our pre-split words (from CoNLL), one list per sentence
        truncation=True,             # cut off sentences longer than the model's max length, just in case
        is_split_into_words=True,    # tells the tokenizer "these are already words, don't re-split on spaces"
    )
    all_labels = []  # will hold one aligned label sequence per sentence in this batch
    for i, tags in enumerate(batch["ner_tags"]):
        # word_ids() tells us, for every BERT sub-token, which ORIGINAL
        # word (by index) it came from -- e.g. [None, 0, 1, 1, 2, None]
        # means sub-token 0 is a special token, sub-token 1 is word 0,
        # sub-tokens 2 and 3 both came from word 1 (it got split), etc.
        word_ids = tokenized.word_ids(batch_index=i)
        previous_word_id = None
        label_ids = []
        for word_id in word_ids:
            if word_id is None:
                # [CLS], [SEP], and padding tokens have no source word --
                # -100 tells PyTorch's loss function to ignore this
                # position entirely when computing training loss.
                label_ids.append(-100)
            elif word_id != previous_word_id:
                # First sub-token of a new word: give it the word's real
                # BIO tag (already converted to an integer id).
                label_ids.append(tags[word_id])
            else:
                # A later sub-token of the SAME word (e.g. the "##code"
                # part of "Xcode"): also ignored during loss computation,
                # so the model isn't penalized for "disagreeing" with
                # itself on fragments of the same word.
                label_ids.append(-100)
            previous_word_id = word_id
        all_labels.append(label_ids)
    tokenized["labels"] = all_labels  # attach the aligned labels to the tokenizer's output
    return tokenized


# .map(..., batched=True) applies tokenize_and_align_labels to the whole
# dataset efficiently, in batches, rather than one sentence at a time.
train_ds = train_ds.map(tokenize_and_align_labels, batched=True)
test_ds = test_ds.map(tokenize_and_align_labels, batched=True)

# Load DistilBERT's pretrained weights, with a NEW (randomly initialized)
# token-classification head on top sized for our number of entity tags.
# id2label/label2id get saved into the model config so predictions come
# back as readable tag names later.
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_NAME, num_labels=len(label_list), id2label=id2label, label2id=label2id
)

# Sentences have different lengths, so batches need padding to a common
# length before they can be stacked into a single tensor. This collator
# does that padding for both the input tokens AND the label sequences
# (padding labels with -100 so padded positions don't affect the loss).
data_collator = DataCollatorForTokenClassification(tokenizer)


def compute_metrics(eval_pred):
    # Trainer calls this after each evaluation pass, handing us the raw
    # model outputs (logits) and the true labels for the eval set.
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)  # convert per-class scores into the single most likely class id, per token

    true_preds, true_labels = [], []
    for pred_seq, label_seq in zip(preds, labels):
        p, l = [], []
        for p_i, l_i in zip(pred_seq, label_seq):
            if l_i != -100:  # skip special-token/sub-word positions we told the model to ignore during training
                p.append(id2label[p_i])   # convert predicted id back to a readable tag, e.g. "B-DEVICE"
                l.append(id2label[l_i])   # same for the true tag
        true_preds.append(p)
        true_labels.append(l)

    # seqeval computes ENTITY-level accuracy/F1 (a whole multi-word entity
    # must be fully correct to count), which is the standard, stricter way
    # to evaluate NER -- different from just checking each token in
    # isolation.
    return {
        "accuracy": accuracy_score(true_labels, true_preds),
        "f1": f1_score(true_labels, true_preds),
    }


# All the training hyperparameters/settings in one place.
training_args = TrainingArguments(
    output_dir="./bert_ticket_ner",       # where Trainer would save checkpoints (unused here since save_strategy="no")
    num_train_epochs=4,                     # how many full passes over the training data
    per_device_train_batch_size=16,          # how many sentences per training step
    per_device_eval_batch_size=32,            # how many sentences per evaluation step (can be larger, no gradients needed)
    eval_strategy="epoch",                    # run evaluation once after every full epoch
    save_strategy="no",                        # don't write model checkpoints to disk (this is a reference/demo script)
    logging_steps=20,                           # print training loss every 20 steps
    learning_rate=3e-5,                          # how big a step to take when updating weights each batch
)

# Trainer wires together the model, data, and settings, and implements the
# actual training loop (forward pass, loss, backward pass, optimizer step)
# so we don't have to write it by hand.
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

if __name__ == "__main__":
    trainer.train()          # actually runs the fine-tuning loop (this is the slow, GPU-hungry step)
    metrics = trainer.evaluate()  # runs one more evaluation pass and returns the compute_metrics() dict
    print(metrics)

    # Full per-entity-type precision/recall/F1 report
    preds, labels, _ = trainer.predict(test_ds)  # get raw predictions for the whole test set at once
    preds = np.argmax(preds, axis=-1)              # same conversion from scores to class ids as in compute_metrics
    true_preds, true_labels = [], []
    for pred_seq, label_seq in zip(preds, labels):
        p, l = [], []
        for p_i, l_i in zip(pred_seq, label_seq):
            if l_i != -100:
                p.append(id2label[p_i])
                l.append(id2label[l_i])
        true_preds.append(p)
        true_labels.append(l)
    print(classification_report(true_labels, true_preds))  # per-tag-type precision/recall/F1 breakdown

    # Because this was trained on weakly-labeled (rule-generated) data,
    # its ceiling is bounded by how good the weak labeler is -- it will
    # learn to reproduce the dictionary+regex extractor's behavior, plus
    # generalize to phrasing variations the rules didn't cover, but it
    # inherits any systematic mistakes the weak labeler makes. For a real
    # deployment you'd validate against a small hand-labeled holdout set,
    # not just the weakly-labeled test split.
