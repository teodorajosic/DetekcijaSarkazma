"""Predikcija za jedan komentar uz njegov kontekst.

Primer:
    python src/predict.py --checkpoint checkpoints/roberta.pt \
        --comment "Oh great, another Monday." --parent "Back to work tomorrow!"
"""

import argparse

import torch

from evaluate import load_checkpoint
from model import PRESETS, get_device, model_inputs


def main():
    p = argparse.ArgumentParser(description="Da li je komentar sarkastican?")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", choices=PRESETS.keys(), default=None)
    p.add_argument("--comment", required=True, help="komentar koji se klasifikuje")
    p.add_argument("--parent", default="", help="roditeljski komentar (kontekst)")
    args = p.parse_args()

    device = get_device()
    model, tokenizer, cfg = load_checkpoint(args.checkpoint, device, args.model)
    parent = args.parent if cfg["use_context"] else None
    enc = tokenizer(args.comment, parent, truncation=True,
                    max_length=cfg["max_length"], return_tensors="pt")
    with torch.no_grad():
        prob = torch.softmax(model(**model_inputs(enc, device)), dim=1)[0, 1].item()

    verdict = "SARKAZAM" if prob >= 0.5 else "nije sarkazam"
    print(f"{verdict}  (verovatnoca sarkazma: {prob:.2%})")


if __name__ == "__main__":
    main()
