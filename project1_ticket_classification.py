"""
Project 1: IT Support Ticket Classification & Entity Extraction
=================================================================
Mirrors the JD's "Employee Productivity & Support" domain: classify IT
support tickets into categories, compare TF-IDF vs word2vec features,
and extract entities (device names, error codes, app names) from ticket text.

Covers JD skills: Python data wrangling, TF-IDF, word2vec, classical ML
(logistic regression), text classification, entity recognition, statistical
evaluation, visualization.

Run:
    PYTHONPATH=/tmp/pylibs python3 project1_ticket_classification.py
"""
import random
import re
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from gensim.models import Word2Vec

random.seed(42)
np.random.seed(42)

# ---------------------------------------------------------------------------
# 1. Synthetic ticket dataset generation
#    (Self-contained on purpose: this sandbox has no internet access to
#     Kaggle/HuggingFace, so we generate a realistic templated dataset
#     instead of downloading one. Swap in a real ticket export and the
#     rest of the pipeline is unchanged.)
# ---------------------------------------------------------------------------

DEVICES = ["MacBook Pro", "iPhone", "iPad", "Magic Mouse", "external monitor", "docking station"]
APPS = ["Slack", "Xcode", "Keynote", "Final Cut Pro", "Outlook", "Zoom"]
ROOMS = ["Building 3 Room 210", "Building 1 Room 105", "Building 5 Room 88"]

def err_code():
    return f"ERR-{random.randint(1000, 9999)}"

TEMPLATES = {
    "Hardware": [
        "My {device} won't turn on after the latest update.",
        "The {device} in {room} is not connecting to the projector.",
        "Battery on my {device} drains within an hour, error code {err}.",
        "{device} keeps overheating and shutting down randomly.",
        "Need a replacement charger for my {device}, the current one is broken.",
    ],
    "Software": [
        "{app} crashes every time I try to open a large file, error {err}.",
        "Cannot install the {app} update, getting error code {err} during installation.",
        "{app} is running extremely slow since this morning on my {device}.",
        "I'm locked out of {app} and need my license reactivated.",
        "{app} keeps showing a blank screen when I launch it on my {device}.",
    ],
    "Network": [
        "Wi-Fi connection keeps dropping in {room}.",
        "VPN client fails to connect with error {err}, I can't access internal tools.",
        "Internet speed in {room} has been very slow all week.",
        "Can't reach the internal wiki, getting a network timeout error {err}.",
        "My {device} won't connect to the corporate Wi-Fi network.",
    ],
    "Account & Access": [
        "I forgot my password and the reset link isn't working, error {err}.",
        "Need access to the {app} shared drive for the new project.",
        "My account got locked after too many login attempts, error {err}.",
        "Requesting admin access to {app} for the onboarding process.",
        "Two-factor authentication isn't sending codes to my {device}.",
    ],
    "Security": [
        "Received a suspicious phishing email asking for my {app} credentials.",
        "My {device} shows a security alert about an unrecognized login, error {err}.",
        "Need to report a lost {device} that may contain company data.",
        "Antivirus flagged a file on my {device} as malware, error {err}.",
        "Someone tried to access my account from an unknown device, error {err}.",
    ],
}

def generate_ticket():
    category = random.choice(list(TEMPLATES.keys()))
    template = random.choice(TEMPLATES[category])
    text = template.format(
        device=random.choice(DEVICES),
        app=random.choice(APPS),
        room=random.choice(ROOMS),
        err=err_code(),
    )
    return text, category

N = 700
rows = [generate_ticket() for _ in range(N)]

# Add ambiguous, low-signal tickets + a bit of label noise so the dataset
# isn't perfectly separable -- real production ticket text is messier than
# clean templates, and a dataset that produces 100% accuracy teaches you
# less than one with some genuine confusion between classes.
VAGUE_TEMPLATES = [
    "Something isn't working right, can someone take a look?",
    "Having an issue since this morning, not sure what's going on.",
    "This stopped working, please help when you get a chance.",
    "Ran into a problem again, same as last time I think.",
    "Not sure who to route this to, but I need help.",
]
n_vague = 60
for _ in range(n_vague):
    category = random.choice(list(TEMPLATES.keys()))
    rows.append((random.choice(VAGUE_TEMPLATES), category))

random.shuffle(rows)
texts = [r[0] for r in rows]
labels = [r[1] for r in rows]

# 5% random label noise (mislabeled tickets), common in real ticketing data
# where agents mis-tag the category.
noise_rate = 0.05
n_noise = int(noise_rate * len(labels))
noise_idx = random.sample(range(len(labels)), n_noise)
all_cats = list(TEMPLATES.keys())
for idx in noise_idx:
    wrong_choices = [c for c in all_cats if c != labels[idx]]
    labels[idx] = random.choice(wrong_choices)

with open("tickets_dataset.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ticket_text", "category"])
    w.writerows(zip(texts, labels))

# category distribution chart
plt.figure(figsize=(6, 4))
cats, counts = np.unique(labels, return_counts=True)
plt.bar(cats, counts, color="#4C72B0")
plt.title(f"Ticket Category Distribution (synthetic, n={len(labels)})")
plt.ylabel("count")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("category_distribution.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# 2. Train/test split
# ---------------------------------------------------------------------------
X_train_text, X_test_text, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

results = {}

# ---------------------------------------------------------------------------
# 3. Baseline: TF-IDF + Logistic Regression
# ---------------------------------------------------------------------------
tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train_text)
X_test_tfidf = tfidf.transform(X_test_text)

clf_tfidf = LogisticRegression(max_iter=1000)
clf_tfidf.fit(X_train_tfidf, y_train)
pred_tfidf = clf_tfidf.predict(X_test_tfidf)

acc_tfidf = accuracy_score(y_test, pred_tfidf)
f1_tfidf = f1_score(y_test, pred_tfidf, average="macro")
results["TF-IDF + LogReg"] = (acc_tfidf, f1_tfidf)

report_tfidf = classification_report(y_test, pred_tfidf)

# confusion matrix plot
cm = confusion_matrix(y_test, pred_tfidf, labels=sorted(set(labels)))
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")
plt.title(f"TF-IDF+LogReg Confusion Matrix (acc={acc_tfidf:.2f})")
plt.colorbar()
tick_labels = sorted(set(labels))
plt.xticks(range(len(tick_labels)), tick_labels, rotation=30, ha="right")
plt.yticks(range(len(tick_labels)), tick_labels)
for i in range(len(tick_labels)):
    for j in range(len(tick_labels)):
        plt.text(j, i, cm[i, j], ha="center", va="center",
                  color="white" if cm[i, j] > cm.max() / 2 else "black")
plt.ylabel("true")
plt.xlabel("predicted")
plt.tight_layout()
plt.savefig("confusion_matrix_tfidf.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# 4. word2vec + Logistic Regression
# ---------------------------------------------------------------------------
def tokenize(text):
    return re.findall(r"[a-zA-Z]+", text.lower())

tokenized_train = [tokenize(t) for t in X_train_text]
tokenized_test = [tokenize(t) for t in X_test_text]

w2v = Word2Vec(sentences=tokenized_train, vector_size=100, window=5,
                min_count=1, workers=2, sg=1, epochs=30, seed=42)

def doc_vector(tokens, model):
    vecs = [model.wv[t] for t in tokens if t in model.wv]
    if not vecs:
        return np.zeros(model.vector_size)
    return np.mean(vecs, axis=0)

X_train_w2v = np.array([doc_vector(t, w2v) for t in tokenized_train])
X_test_w2v = np.array([doc_vector(t, w2v) for t in tokenized_test])

clf_w2v = LogisticRegression(max_iter=1000)
clf_w2v.fit(X_train_w2v, y_train)
pred_w2v = clf_w2v.predict(X_test_w2v)

acc_w2v = accuracy_score(y_test, pred_w2v)
f1_w2v = f1_score(y_test, pred_w2v, average="macro")
results["word2vec + LogReg"] = (acc_w2v, f1_w2v)

# comparison chart
plt.figure(figsize=(6, 4))
names = list(results.keys())
accs = [results[n][0] for n in names]
f1s = [results[n][1] for n in names]
x = np.arange(len(names))
w = 0.35
plt.bar(x - w/2, accs, width=w, label="accuracy", color="#4C72B0")
plt.bar(x + w/2, f1s, width=w, label="macro F1", color="#DD8452")
plt.xticks(x, names)
plt.ylim(0, 1.05)
plt.title("TF-IDF vs word2vec: ticket classification")
plt.legend()
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=130)
plt.close()

# ---------------------------------------------------------------------------
# 5. Rule-based entity extraction (device / app / error-code)
#    Real BERT NER (dslim/bert-base-NER or a fine-tuned token-classification
#    model) needs to download weights from huggingface.co, which this sandbox
#    cannot reach. This dictionary+regex approach is a legitimate lightweight
#    baseline for closed-vocabulary entities (device/app names, error codes);
#    see bert_reference_ner.py for the production BERT approach.
# ---------------------------------------------------------------------------
ERR_RE = re.compile(r"ERR-\d{4}")

def extract_entities(text):
    found = {"DEVICE": [], "APP": [], "ERROR_CODE": [], "ROOM": []}
    for d in DEVICES:
        if d.lower() in text.lower():
            found["DEVICE"].append(d)
    for a in APPS:
        if a.lower() in text.lower():
            found["APP"].append(a)
    for r in ROOMS:
        if r.lower() in text.lower():
            found["ROOM"].append(r)
    found["ERROR_CODE"] = ERR_RE.findall(text)
    return found

with open("entity_extraction_examples.txt", "w", encoding="utf-8") as f:
    for text in X_test_text[:15]:
        ents = extract_entities(text)
        f.write(f"TEXT: {text}\n")
        f.write(f"ENTITIES: {ents}\n\n")

# ---------------------------------------------------------------------------
# 6. Save metrics summary
# ---------------------------------------------------------------------------
with open("project1_metrics_summary.txt", "w", encoding="utf-8") as f:
    f.write("=== Project 1: Ticket Classification & Entity Extraction ===\n\n")
    f.write(f"Dataset size: {len(labels)} tickets, {len(set(labels))} categories "
            f"(includes {n_vague} vague low-signal tickets + {n_noise} noisy labels)\n")
    f.write(f"Train/test split: {len(X_train_text)}/{len(X_test_text)}\n\n")
    for name, (acc, f1) in results.items():
        f.write(f"{name}: accuracy={acc:.3f}, macro-F1={f1:.3f}\n")
    f.write("\n--- TF-IDF+LogReg classification report ---\n")
    f.write(report_tfidf)
    f.write("\nSee entity_extraction_examples.txt for rule-based NER output.\n")
    f.write("See bert_reference_finetune.py / bert_reference_ner.py for the\n")
    f.write("production BERT versions of classification and NER (require\n")
    f.write("internet access to huggingface.co to download pretrained weights,\n")
    f.write("which this sandbox does not have).\n")

print("Project 1 done.")
for name, (acc, f1) in results.items():
    print(f"{name}: accuracy={acc:.3f} macro-F1={f1:.3f}")
