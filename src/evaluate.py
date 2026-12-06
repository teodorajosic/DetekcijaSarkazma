"""Evaluacija sacuvanog modela na test skupu.

Primer:
    python src/evaluate.py --checkpoint checkpoints/roberta.pt
"""

import argparse
import sys

import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from transformers import AutoTokenizer

from data import load_data, make_loader, split_data
from model import PRESETS, SarcasmClassifier, get_device
from train import run_epoch


def load_checkpoint(path, device, preset=None):
    """Ucitava model iz checkpoint-a. Vraca (model, tokenizer, podesavanja).

    Podrzava i stare fajlove koji sadrze samo state_dict (tada mora da se
    navede --model jer se iz fajla ne vidi koji je model u pitanju). Stari
    modeli su trenirani na neociscenoj bazi, pa se za njih ne radi ciscenje,
    da bi test skup bio isti kao tada.
    """
    ckpt = torch.load(path, map_location=device)
    if "state_dict" in ckpt:
        state_dict = ckpt.pop("state_dict")
        cfg = {"dropout": 0.5, "max_length": 512, "use_context": True, "clean": True, **ckpt}
    else:
        if preset is None:
            raise SystemExit("Stari checkpoint: navedi --model roberta ili --model bert")
        state_dict = ckpt
        cfg = {"preset": preset, "dropout": 0.5, "max_length": 512,
               "use_context": True, "clean": False}

    spec = PRESETS[cfg["preset"]]
    model = SarcasmClassifier(spec["model_name"], spec["pooling"], cfg["dropout"])
    model.load_state_dict(state_dict)
    tokenizer = AutoTokenizer.from_pretrained(spec["model_name"])
    return model.to(device).eval(), tokenizer, cfg


def main():
    p = argparse.ArgumentParser(description="Evaluacija detektora sarkazma")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", choices=PRESETS.keys(), default=None)
    p.add_argument("--data", default="data/sarcasm_balanced.csv")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()

    device = get_device()
    model, tokenizer, cfg = load_checkpoint(args.checkpoint, device, args.model)
    test = split_data(*load_data(args.data, clean=cfg["clean"]))["test"]
    loader = make_loader(test, tokenizer, args.batch_size, cfg["max_length"],
                         shuffle=False, use_context=cfg["use_context"])

    _, _, preds, y = run_epoch(model, loader, nn.CrossEntropyLoss(), device)
    print(classification_report(y, preds, digits=4))


if __name__ == "__main__":
    # Ispisuj svaki red odmah, i kad se izlaz salje kroz "| tee" (npr. na Colabu).
    sys.stdout.reconfigure(line_buffering=True)
    main()
