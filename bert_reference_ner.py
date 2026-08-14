"""
Illustrative only: calling an off-the-shelf pretrained BERT NER model.
==================================================================
NOT executed in this environment (huggingface.co is blocked in this
sandbox's network allowlist). Run locally/Colab: pip install transformers torch

IMPORTANT LIMITATION: dslim/bert-base-NER is fine-tuned on CoNLL-2003 news
text and only outputs PER/ORG/LOC/MISC labels -- it has no concept of our
DEVICE/APP/ERROR_CODE/ROOM entities and will not extract them correctly.
This script exists purely to show the *mechanics* of calling a pretrained
NER pipeline, not as something usable for this project's actual task.

For a model that actually recognizes our IT-ticket entities, see:
  - weak_supervision_ner_labels.py: generates BIO-tagged training data for
    our entity types with no manual annotation (uses the same dictionary +
    regex logic as extract_entities(), applied at data-generation time so
    exact entity spans are known).
  - bert_reference_ner_finetune.py: fine-tunes AutoModelForTokenClassification
    on that weakly-labeled data -- this is the real production upgrade path
    for extract_entities(), not this file.
"""
from transformers import pipeline

# dslim/bert-base-NER is a BERT-base model fine-tuned on CoNLL-2003
# (persons / organizations / locations / misc). For IT-ticket-specific
# entities (device models, error codes, internal system names) you would
# fine-tune your own token-classification head on labeled ticket data using
# the same Trainer pattern as bert_reference_finetune.py, just with
# AutoModelForTokenClassification and BIO-tagged training examples instead
# of AutoModelForSequenceClassification.
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")

examples = [
    "My MacBook Pro won't turn on after the latest update, error code ERR-4521.",
    "VPN client fails to connect in Building 3 Room 210, error ERR-7788.",
]

if __name__ == "__main__":
    for text in examples:
        print(text)
        for ent in ner(text):
            print(f"  {ent['entity_group']}: {ent['word']} (score={ent['score']:.2f})")
        print()
