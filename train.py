#!/usr/bin/env python3
"""
Train and evaluate the EEG Foundation Model (simplified).
Supports CSM pretraining and decoding with metrics (accuracy, F1, ROC-AUC, precision)
and optional K-fold cross-validation.
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score

from model import Model
from encoder import EEGChunkEncoder
from embedder import make_embedder
from decoder import make_decoder
from unembedder import make_unembedder
from dataset import get_dataloaders, SyntheticEEGDataset, collate_fn
from torch.utils.data import DataLoader


def get_metrics(logits: np.ndarray, labels: np.ndarray, num_classes: int) -> dict:
    """Accuracy, F1, ROC-AUC, precision."""
    labels = np.asarray(labels).ravel()
    preds = logits.argmax(axis=1)
    probs = softmax(logits, axis=1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="weighted", zero_division=0)
    precision = precision_score(labels, preds, average="weighted", zero_division=0)
    try:
        if num_classes == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        else:
            auc = roc_auc_score(labels, probs, multi_class="ovr", average="weighted")
    except Exception:
        auc = float("nan")
    return {"accuracy": acc, "f1_score": f1, "roc_auc": auc, "precision": precision}


def evaluate(model: Model, dataloader: DataLoader, device: torch.device, num_classes: int) -> tuple:
    model.eval()
    all_logits, all_labels = [], []
    total_loss = 0.0
    n = 0
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            losses, outputs = model.compute_loss(batch, return_outputs=True)
            total_loss += losses["loss"].item() * batch["inputs"].size(0)
            n += batch["inputs"].size(0)
            all_logits.append(outputs["decoding_logits"].cpu().numpy())
            all_labels.append(batch["labels"].squeeze(-1).cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    metrics = get_metrics(logits, labels, num_classes)
    metrics["loss"] = total_loss / max(n, 1)
    return metrics


def make_model(
    use_encoder: bool,
    num_channels: int,
    chunk_len: int,
    num_chunks: int,
    parcellation_dim: int,
    embed_dim: int,
    num_decoding_classes: int,
    mode: str,
) -> Model:
    if use_encoder:
        encoder = EEGChunkEncoder(n_chans=num_channels, n_times=chunk_len, out_dim=parcellation_dim)
    else:
        encoder = None
        parcellation_dim = num_channels * chunk_len

    embedder = make_embedder(in_dim=parcellation_dim, embed_dim=embed_dim)
    decoder = make_decoder(
        embed_dim=embed_dim,
        num_layers=2,
        num_heads=4,
        num_decoding_classes=num_decoding_classes if mode == "decoding" else None,
    )
    unembedder = make_unembedder(embed_dim=embed_dim, out_dim=parcellation_dim) if (embed_dim != parcellation_dim and mode != "decoding") else None

    model = Model(encoder=encoder, embedder=embedder, decoder=decoder, unembedder=unembedder)
    if mode == "decoding":
        model.switch_decoding_mode(is_decoding_mode=True, num_decoding_classes=num_decoding_classes)
    return model


def train_epoch(model: Model, loader: DataLoader, device: torch.device, optimizer: torch.optim.Optimizer, mode: str):
    model.train()
    total_loss = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        optimizer.zero_grad()
        losses = model.compute_loss(batch)
        loss = losses["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item() * batch["inputs"].size(0)
        n += batch["inputs"].size(0)
    return total_loss / max(n, 1)


def run_fold(
    fold_id: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict,
    device: torch.device,
    save_dir: str,
) -> dict:
    num_classes = config["num_classes"]
    model = make_model(
        use_encoder=config.get("use_encoder", False),
        num_channels=config["num_channels"],
        chunk_len=config["chunk_len"],
        num_chunks=config["num_chunks"],
        parcellation_dim=config["parcellation_dim"],
        embed_dim=config["embed_dim"],
        num_decoding_classes=num_classes,
        mode=config["mode"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=0.01)
    best_acc = 0.0
    for epoch in range(config["epochs"]):
        train_loss = train_epoch(model, train_loader, device, optimizer, config["mode"])
        if config["mode"] == "decoding" and val_loader is not None:
            val_metrics = evaluate(model, val_loader, device, num_classes)
            print(f"  Fold {fold_id} Epoch {epoch+1} train_loss={train_loss:.4f} val_acc={val_metrics['accuracy']:.4f} val_f1={val_metrics['f1_score']:.4f}")
            if val_metrics["accuracy"] > best_acc:
                best_acc = val_metrics["accuracy"]
                os.makedirs(save_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(save_dir, f"model_fold{fold_id}.pt"))
        else:
            print(f"  Fold {fold_id} Epoch {epoch+1} train_loss={train_loss:.4f}")

    if config["mode"] == "decoding" and val_loader is not None:
        if os.path.isfile(os.path.join(save_dir, f"model_fold{fold_id}.pt")):
            model.load_state_dict(torch.load(os.path.join(save_dir, f"model_fold{fold_id}.pt"), map_location=device))
        return evaluate(model, val_loader, device, num_classes)
    return {"loss": 0.0}


def main():
    parser = argparse.ArgumentParser(description="Train EEG Foundation Model (simplified)")
    parser.add_argument("--mode", type=str, default="decoding", choices=["decoding", "csm"])
    parser.add_argument("--kfold", type=int, default=0, help="0 = no CV, 1 = one split, >=2 = K-fold")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_chunks", type=int, default=4)
    parser.add_argument("--chunk_len", type=int, default=500)
    parser.add_argument("--num_channels", type=int, default=20)
    parser.add_argument("--num_classes", type=int, default=2)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--use_encoder", action="store_true")
    parser.add_argument("--output_dir", type=str, default="runs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Parcellation dim: with encoder we use encoder out_dim; without = channels * chunk_len
    parcellation_dim = args.embed_dim if args.use_encoder else (args.num_channels * args.chunk_len)
    if args.use_encoder:
        enc = EEGChunkEncoder(n_chans=args.num_channels, n_times=args.chunk_len, out_dim=args.embed_dim)
        parcellation_dim = args.embed_dim

    config = {
        "mode": args.mode,
        "epochs": args.epochs,
        "lr": args.lr,
        "num_chunks": args.num_chunks,
        "chunk_len": args.chunk_len,
        "num_channels": args.num_channels,
        "num_classes": args.num_classes,
        "embed_dim": args.embed_dim,
        "parcellation_dim": parcellation_dim,
        "use_encoder": args.use_encoder,
    }

    run_name = f"{args.mode}_k{args.kfold}"
    save_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)

    if args.kfold <= 0 or args.kfold == 1:
        train_loader, val_loader = get_dataloaders(
            num_train=80,
            num_val=20,
            batch_size=args.batch_size,
            num_chunks=args.num_chunks,
            channels=args.num_channels,
            chunk_len=args.chunk_len,
            num_classes=args.num_classes if args.mode == "decoding" else 0,
            seed=args.seed,
        )
        if args.mode == "csm":
            val_loader = None
        results = run_fold(0, train_loader, val_loader, config, device, save_dir)
        if args.mode == "decoding":
            print("Final metrics:", results)
    else:
        k = args.kfold
        all_metrics = []
        for fold in range(k):
            train_loader, val_loader = get_dataloaders(
                num_train=80,
                num_val=20,
                batch_size=args.batch_size,
                num_chunks=args.num_chunks,
                channels=args.num_channels,
                chunk_len=args.chunk_len,
                num_classes=args.num_classes if args.mode == "decoding" else 0,
                seed=args.seed + fold,
            )
            m = run_fold(fold, train_loader, val_loader, config, device, save_dir)
            all_metrics.append(m)
        if args.mode == "decoding" and all_metrics:
            agg = {}
            for key in all_metrics[0]:
                vals = [f[key] for f in all_metrics if not (isinstance(f[key], float) and np.isnan(f[key]))]
                agg[key] = {"mean": np.mean(vals), "std": np.std(vals)} if vals else {"mean": np.nan, "std": np.nan}
            print("Cross-validation metrics (mean ± std):", agg)


if __name__ == "__main__":
    main()
