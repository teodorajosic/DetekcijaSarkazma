"""Ucitavanje baze, podela na trening/validaciju/test i pravljenje DataLoader-a."""

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

RANDOM_STATE = 2018


# Komentari tipa "You forgot the /s": scraper je video "/s" i oznacio ih kao
# sarkasticne, a onda je "/s" izbacen iz teksta. Ostaje samo "You forgot the"
# sa labelom 1, sto je greska u bazi, a ne sarkazam.
FORGOT_S = r"\bforgot\W+(?:the|your|to add the|an?)\W*$"


def clean_data(df):
    """Izbacuje prazne komentare, duplikate i artefakte "/s" markera."""
    n = len(df)
    df = df.copy()
    df["comment"] = df["comment"].fillna("").astype(str).str.strip()
    df["parent_comment"] = df["parent_comment"].fillna("").astype(str).str.strip()
    df = df[df["comment"] != ""]
    df = df[~df["comment"].str.contains(FORGOT_S, case=False, regex=True)]
    df = df.drop_duplicates(["comment", "parent_comment"])
    print(f"Ciscenje baze: {n} -> {len(df)} primera")
    return df


def load_data(csv_path, clean=True):
    """Vraca (komentari, roditeljski komentari, labele) iz CSV baze."""
    df = pd.read_csv(csv_path)
    if clean:
        df = clean_data(df)
    comments = df["comment"].fillna("").astype(str).tolist()
    parents = df["parent_comment"].fillna("").astype(str).tolist()
    labels = df["label"].astype(int).tolist()
    return comments, parents, labels


def split_data(comments, parents, labels):
    """Stratifikovana podela 80% trening / 10% validacija / 10% test."""
    tr_c, tmp_c, tr_p, tmp_p, tr_y, tmp_y = train_test_split(
        comments, parents, labels,
        test_size=0.2, random_state=RANDOM_STATE, stratify=labels,
    )
    val_c, te_c, val_p, te_p, val_y, te_y = train_test_split(
        tmp_c, tmp_p, tmp_y,
        test_size=0.5, random_state=RANDOM_STATE, stratify=tmp_y,
    )
    return {
        "train": (tr_c, tr_p, tr_y),
        "val": (val_c, val_p, val_y),
        "test": (te_c, te_p, te_y),
    }


class SarcasmDataset(Dataset):
    def __init__(self, comments, parents, labels):
        self.comments = comments
        self.parents = parents
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.comments[idx], self.parents[idx], self.labels[idx]


def make_collate(tokenizer, max_length, use_context=True):
    """Tokenizuje par (komentar, roditeljski komentar) po batch-u.

    Padding se radi do najduzeg primera u batch-u, a ne do 512 za celu bazu,
    sto stedi mnogo memorije i vremena. Ako je par predugacak, skracuje se
    duzi deo, a to je skoro uvek roditeljski komentar.
    Sa use_context=False model vidi samo komentar (za poredjenje sa kontekstom).
    """

    def collate(batch):
        comments, parents, labels = zip(*batch)
        enc = tokenizer(
            list(comments), list(parents) if use_context else None,
            padding=True, truncation=True, max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    return collate


def make_loader(split, tokenizer, batch_size, max_length, shuffle, use_context=True):
    return DataLoader(
        SarcasmDataset(*split),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=make_collate(tokenizer, max_length, use_context),
    )
