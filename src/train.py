"""Treniranje klasifikatora sarkazma.

Primer:
    python src/train.py --model roberta
    python src/train.py --model bert --epochs 6 --batch-size 32
    python src/train.py --model roberta --no-context   # bez roditeljskog komentara
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from data import load_data, make_loader, split_data
from model import PRESETS, SarcasmClassifier, get_device, model_inputs, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Treniranje detektora sarkazma")
    p.add_argument("--model", choices=PRESETS.keys(), default="roberta")
    p.add_argument("--data", default="data/sarcasm_balanced.csv")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max-length", type=int, default=256,
                   help="99%% parova ima manje od 225 tokena, pa je 256 dovoljno")
    p.add_argument("--patience", type=int, default=2,
                   help="broj epoha bez poboljsanja pre early stopping-a")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-context", action="store_true",
                   help="model vidi samo komentar, bez roditeljskog komentara")
    p.add_argument("--no-clean", action="store_true",
                   help="ne cisti bazu (duplikati, prazni komentari, '/s' artefakti)")
    p.add_argument("--limit", type=int, default=None,
                   help="koristi samo prvih N primera (za brzu proveru)")
    p.add_argument("--out", default="checkpoints")
    return p.parse_args()


def amp_dtype(device):
    """Tip za mixed precision na GPU-u (oko 2x brze), ili None na CPU-u.

    bfloat16 hardverski podrzavaju tek GPU-ovi od Ampere generacije (A100, L4...).
    Stariji, kao T4 na Colabu, bfloat16 samo emuliraju, sto je jako sporo,
    pa se na njima koristi float16. Zato se ne koristi is_bf16_supported(),
    jer ona racuna i emulaciju.
    """
    if device.type != "cuda":
        return None
    major, _ = torch.cuda.get_device_capability(device)
    return torch.bfloat16 if major >= 8 else torch.float16


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None, scaler=None):
    """Jedna epoha treninga (ako je dat optimizer) ili evaluacije.

    Vraca (prosecan loss, tacnost, predikcije, prave labele).
    """
    training = optimizer is not None
    model.train(training)
    dtype = amp_dtype(device)
    total_loss, preds, labels = 0.0, [], []

    for step, batch in enumerate(loader, start=1):
        y = batch["labels"].to(device)
        with torch.set_grad_enabled(training), \
                torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits = model(**model_inputs(batch, device))
            loss = criterion(logits.float(), y)

        if training:
            # GradScaler sprecava da mali gradijenti u float16 postanu nula.
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        total_loss += loss.item()
        preds.append(logits.argmax(dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
        if step % 50 == 0:
            print(f"  batch {step:>5} / {len(loader)}")

    preds, labels = np.concatenate(preds), np.concatenate(labels)
    return total_loss / len(loader), (preds == labels).mean(), preds, labels


def main():
    args = parse_args()
    set_seed(args.seed)
    preset = PRESETS[args.model]
    use_context = not args.no_context
    device = get_device()
    print("Uredjaj:", device)

    comments, parents, labels = load_data(args.data, clean=not args.no_clean)
    if args.limit:
        comments, parents, labels = comments[:args.limit], parents[:args.limit], labels[:args.limit]
    splits = split_data(comments, parents, labels)

    tokenizer = AutoTokenizer.from_pretrained(preset["model_name"])
    loaders = {
        name: make_loader(split, tokenizer, args.batch_size, args.max_length,
                          shuffle=(name == "train"), use_context=use_context)
        for name, split in splits.items()
    }

    model = SarcasmClassifier(preset["model_name"], preset["pooling"], args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(loaders["train"]) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=amp_dtype(device) == torch.float16)

    os.makedirs(args.out, exist_ok=True)
    name = args.model + ("" if use_context else "-no-context")
    ckpt_path = os.path.join(args.out, f"{name}.pt")
    best_val_loss, bad_epochs = float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoha {epoch} / {args.epochs}")
        t0 = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, loaders["train"], criterion, device,
                                          optimizer, scheduler, scaler)
        val_loss, val_acc, _, _ = run_epoch(model, loaders["val"], criterion, device)
        print(f"Trening    loss {tr_loss:.3f}  acc {tr_acc:.3f}")
        print(f"Validacija loss {val_loss:.3f}  acc {val_acc:.3f}  ({time.time() - t0:.0f}s)")

        if val_loss < best_val_loss:
            best_val_loss, bad_epochs = val_loss, 0
            torch.save({"preset": args.model, "dropout": args.dropout,
                        "max_length": args.max_length, "use_context": use_context,
                        "clean": not args.no_clean, "state_dict": model.state_dict()},
                       ckpt_path)
            print(f"Sacuvan najbolji model -> {ckpt_path}")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping: validacioni loss se ne poboljsava.")
                break

    print("\nEvaluacija najboljeg modela na test skupu:")
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["state_dict"])
    _, _, preds, y = run_epoch(model, loaders["test"], criterion, device)
    print(classification_report(y, preds, digits=4))


if __name__ == "__main__":
    # Ispisuj svaki red odmah, i kad se izlaz salje kroz "| tee" (npr. na Colabu).
    sys.stdout.reconfigure(line_buffering=True)
    main()
