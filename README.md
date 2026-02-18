# EEG Foundation Model – Simplified

A minimal, self-contained version of the EEG Foundation Model with **model architecture** and **evaluation** (accuracy, F1, ROC-AUC, precision, optional K-fold CV).

## Architecture

```
Raw EEG (batch, num_chunks, channels, time)
    → [Encoder] (optional)  → chunk features (batch, num_chunks, parcellation_dim)
    → [Embedder]           → inputs_embeds + masking/CLS (CSM or decoding)
    → [Decoder]           → hidden states (batch, seq_len, embed_dim)
    → [Unembedder] (optional, pretrain only) → reconstruction
    → Decoding head (eval) → logits → loss + metrics
```

| Component   | Role |
|------------|------|
| **Encoder** | Chunk-level EEG → fixed-size vector (Conv1d + pooling or identity) |
| **Embedder** | Project to `embed_dim`, add MASK/CLS tokens, define loss (CSM or decoding) |
| **Decoder** | Causal transformer (small GPT) over chunk embeddings |
| **Unembedder** | Project decoder output back to chunk dim for reconstruction (pretrain only) |

- **Pretraining (CSM):** One random chunk position is masked; model predicts it (MSE).
- **Decoding:** CLS token; pooler + linear head → class logits; cross-entropy loss.

## Evaluation

- **Metrics:** Accuracy, weighted F1, ROC-AUC (OvR), weighted precision.
- **Cross-validation:** Optional K-fold or LOOCV over subjects/folds; reports mean ± std.

## Usage

```bash
# Install
pip install torch numpy scipy scikit-learn

# Train (decoding) on synthetic data, 2-fold CV
python train.py --mode decoding --kfold 2 --epochs 4

# Train (CSM pretraining)
python train.py --mode csm --epochs 2

# Evaluate a checkpoint (decoding)
python evaluate.py --checkpoint runs/decoding_k0/model_fold0.pt
```

## Files

- `model.py` – Top-level `Model` (encoder, embedder, decoder, unembedder).
- `encoder.py` – Simple EEG chunk encoder.
- `embedder.py` – CSM embedder (mask/CLS, projection, loss).
- `decoder.py` – Small causal GPT decoder + decoding head.
- `unembedder.py` – MLP back to chunk dimension.
- `dataset.py` – Synthetic EEG dataset for demo.
- `train.py` – Training and evaluation loop with metrics and optional K-fold.
- `evaluate.py` – Load checkpoint and run evaluation.
