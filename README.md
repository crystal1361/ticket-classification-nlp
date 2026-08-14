# IT Ticket Classification & Entity Extraction

Text classification and entity extraction on IT support tickets: TF-IDF vs. word2vec compared head to head, plus a path to production BERT.

Built as a practice project while preparing for a Data Scientist role focused on employee productivity & support analytics.

## What's here

- Generates a synthetic dataset of 760 IT support tickets across 5 categories (Hardware, Software, Network, Account & Access, Security), with injected ambiguous tickets and 5% label noise so results aren't artificially perfect.
- Compares two feature representations feeding Logistic Regression: **TF-IDF** (88.8% accuracy) vs. **word2vec** trained from scratch on the corpus (88.2% accuracy).
- Extracts entities (device, app, error code, room) with a dictionary + regex approach.
- `bert_reference_finetune.py`: the production upgrade path for classification — fine-tuning DistilBERT. Requires downloading pretrained weights from huggingface.co and is written to run on a machine with GPU/internet access, not executed as part of this repo.
- **NER upgrade path, done properly (no manual annotation needed):** `weak_supervision_ner_labels.py` generates a BIO-tagged token classification training set for our entity types using the same dictionary+regex logic as `extract_entities()`, applied at data-generation time so exact entity spans are known — this *is* executed and verified in this repo (9,336 / 1,639 train/test tokens, see `ner_train.conll` / `ner_test.conll`). `bert_reference_ner_finetune.py` then fine-tunes `AutoModelForTokenClassification` on that data (not executed here — needs GPU/internet). `bert_reference_ner.py` is kept only as an illustration of calling an *off-the-shelf* NER pipeline — its label set (PER/ORG/LOC/MISC) doesn't match our entities, so it is not directly usable for this task; see its docstring.

## Files

| File | What it is |
|---|---|
| `project1_ticket_classification.py` | Main script: generates data, trains/evaluates both models, extracts entities |
| `tickets_dataset.csv` | Generated synthetic dataset |
| `category_distribution.png` | Class balance chart |
| `confusion_matrix_tfidf.png` | TF-IDF model confusion matrix |
| `model_comparison.png` | TF-IDF vs word2vec accuracy/F1 comparison |
| `entity_extraction_examples.txt` | Sample entity extraction output (dictionary + regex) |
| `project1_metrics_summary.txt` | Full metrics + classification report |
| `bert_reference_finetune.py` | Reference: DistilBERT fine-tuning for classification (not executed here) |
| `weak_supervision_ner_labels.py` | Generates BIO-tagged NER training data with no manual annotation (executed — see `ner_train.conll`/`ner_test.conll`) |
| `ner_train.conll` / `ner_test.conll` | Generated NER training/test data, standard CoNLL format |
| `bert_reference_ner_finetune.py` | Reference: fine-tunes BERT token classification on the weakly-labeled NER data (not executed here) |
| `bert_reference_ner.py` | Illustrative only — off-the-shelf NER pipeline that does NOT recognize our entity types, see docstring |

## Takeaway

Near-identical accuracy between TF-IDF and word2vec shows this ticket text already has strong keyword signal — the simpler, cheaper, more explainable model is the right production choice here.

## Running it

```bash
pip install scikit-learn scipy gensim pandas numpy matplotlib
python project1_ticket_classification.py
```

For the BERT reference scripts: `pip install transformers torch datasets accelerate`, then run individually.
