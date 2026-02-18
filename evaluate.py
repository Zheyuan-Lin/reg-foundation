#!/usr/bin/env python3
"""
Evaluate a trained EEG Foundation Model (decoding mode).
Loads checkpoint and reports accuracy, F1, ROC-AUC, precision.
"""

import argparse
import os
import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score

from model import Model
from encoder import EEGChunkEncoder
from embedder import make_embedder
from decoder import make_decoder
from unembedder import make_unembedder
from dataset import get_dataloaders


def get_metrics(logits: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    labels = np.asarray(labels).ravel()
    preds = logits.argmax(axis=1)
    probs = softmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    precision = precision_score(labels, preds, average="weighted", zero_division=0)
    try:
        auc = roc_auc_score(labels, probs[:, 1]) if num_classes == 2 else roc_auc_score(labels, probs, multi_class="ovr", average="weighted")
    except Exception:
        auc = float("nan")
    return {"accuracy": acc, "f1_score": f1, "roc_auc": auc, "precision": precision}


def load_model(
    checkpoint_path: str,
    use_encoder: bool,
    num_channels: int,
    chunk_len: int,
    num_chunks: int,
    parcellation_dim: int,
    embed_dim: int,
    num_decoding_classes: int,
    device: torch.device,
) -> Model:
    if use_encoder:
        encoder = EEGChunkEncoder(n_chans=num_channels, n_times=chunk_len, out_dim=parcellation_dim)
    else:
        encoder = None
    embedder = make_embedder(in_dim=parcellation_dim, embed_dim=embed_dim)
    decoder = make_decoder(embed_dim=embed_dim, num_layers=2, num_heads=4, num_decoding_classes=num_decoding_classes)
    unembedder = make_unembedder(embed_dim=embed_dim, out_dim=parcellation_dim) if embed_dim != parcellation_dim else None
    model = Model(encoder=encoder, embedder=embedder, decoder=decoder, unembedder=unembedder)
    model.switch_decoding_mode(is_decoding_mode=True, num_decoding_classes=num_decoding_classes)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    return model.to(device)


def main():
    parser = argparse.ArgumentParser(description="Evaluate EEG Foundation Model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model.pt or model_foldN.pt")
    parser.add_argument("--num_chunks", type=int, default=4)
    parser.add_argument("--chunk_len", type=int, default=500)
    parser.add_argument("--num_channels", type=int, default=20)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--use_encoder", action="store_true")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_val", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parcellation_dim = args.embed_dim if args.use_encoder else (args.num_channels * args.chunk_len)

    model = load_model(
        checkpoint_path=args.checkpoint,
        use_encoder=args.use_encoder,
        num_channels=args.num_channels,
        chunk_len=args.chunk_len,
        num_chunks=args.num_chunks,
        parcellation_dim=parcellation_dim,
        embed_dim=args.embed_dim,
        num_decoding_classes=args.num_classes,
        device=device,
    )
    model.eval()

    _, val_loader = get_dataloaders(
        num_train=0,
        num_val=args.num_val,
        batch_size=args.batch_size,
        num_chunks=args.num_chunks,
        channels=args.num_channels,
        chunk_len=args.chunk_len,
        num_classes=args.num_classes,
        seed=args.seed + 999,
    )

    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            out = model(batch, prep_batch=True)
            all_logits.append(out["decoding_logits"].cpu().numpy())
            all_labels.append(batch["labels"].squeeze(-1).cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    metrics = get_metrics(logits, labels, args.num_classes)
    print("Evaluation metrics:", metrics)


if __name__ == "__main__":
    main()
