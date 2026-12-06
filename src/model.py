"""Klasifikator sarkazma: transformer enkoder + dropout + linearni sloj."""

import random

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel

# Prve dve konfiguracije su one koje se porede u radu.
PRESETS = {
    # RoBERTa: prosek svih tokena (mean pooling), bez token type ID-ova.
    "roberta": {"model_name": "roberta-base", "pooling": "mean"},
    # BERT: pooler izlaz [CLS] tokena, token type ID-ovi razdvajaju komentar i kontekst.
    "bert": {"model_name": "bert-base-uncased", "pooling": "cls"},
    # Jaci modeli za poredjenje (traze vise GPU memorije, pogotovo roberta-large).
    "roberta-large": {"model_name": "roberta-large", "pooling": "mean"},
    "deberta": {"model_name": "microsoft/deberta-v3-base", "pooling": "mean"},
}


class SarcasmClassifier(nn.Module):
    def __init__(self, model_name, pooling="mean", dropout=0.5, num_labels=2):
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"Nepoznat pooling: {pooling}")
        self.pooling = pooling
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        outputs = self.bert(**kwargs, return_dict=True)

        if self.pooling == "cls":
            pooled = outputs.pooler_output
        else:
            hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1).type_as(hidden)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        return self.fc(self.dropout(pooled))


def model_inputs(batch, device):
    """Iz batch-a izdvaja ulaze za model (bez labela) i prebacuje ih na uredjaj."""
    keys = ("input_ids", "attention_mask", "token_type_ids")
    return {k: batch[k].to(device) for k in keys if k in batch}


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """Isti seed daje iste rezultate pri ponovljenom pokretanju."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
