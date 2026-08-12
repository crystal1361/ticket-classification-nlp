"""
Reference: entity extraction with a pretrained BERT NER model.
==================================================================
NOT executed in this environment (huggingface.co is blocked in this
sandbox's network allowlist). Run locally/Colab: pip install transformers torch

This is the production upgrade path for the rule-based extract_entities()
in project1_ticket_classification.py -- a pretrained token-classification
model instead of a fixed device/app dictionary, so it generalizes to entity
names it has never seen (new device models, new app names, etc).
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
