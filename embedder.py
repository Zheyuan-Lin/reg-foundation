"""CSM Embedder: project chunks to embed_dim, add MASK/CLS, compute loss."""

import torch
import torch.nn as nn
from typing import Dict


class CSMEmbedder(nn.Module):
    """
    Causal Sequence Modeling embedder.
    - Projects input chunks to embed_dim.
    - Learns msk_embed and cls_embed.
    - prep_batch: mask one random position (CSM) or add CLS only (decoding).
    - loss: reconstruction at mask (CSM) or cross-entropy (decoding).
    """

    def __init__(
        self,
        in_dim: int,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.proj = nn.Linear(in_dim, embed_dim)
        self.msk_embed = nn.Parameter(torch.zeros(1, 1, in_dim))
        self.cls_embed = nn.Parameter(torch.zeros(1, 1, in_dim))
        nn.init.normal_(self.msk_embed, 0.0, 0.02)
        nn.init.normal_(self.cls_embed, 0.0, 0.02)
        self.xe = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()
        self.is_decoding_mode = False

    def switch_decoding_mode(self, is_decoding_mode: bool = False) -> None:
        self.is_decoding_mode = is_decoding_mode

    def prep_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        out = dict(batch)
        x = out["inputs"].float()  # (B, num_chunks, in_dim)
        B, N, D = x.shape
        device = x.device
        if not self.is_decoding_mode:
            # CSM: pick one random position per sample, mask it, causal mask
            valid = out["attention_mask"].sum(dim=1)  # (B,)
            mask_pos = torch.stack([
                torch.randint(1, max(2, valid[i].item()), (1,), device=device).squeeze(0)
                for i in range(B)
            ])
            if mask_pos.dim() == 0:
                mask_pos = mask_pos.unsqueeze(0)
            modelling_mask = torch.zeros_like(x, device=device)
            for i in range(B):
                pos = min(int(mask_pos[i].item()), N - 1)
                modelling_mask[i, pos] = 1
            out["modelling_mask"] = modelling_mask
            out["masked_inputs"] = (x * modelling_mask).sum(dim=1)  # (B, D) target for reconstruction
            msk = self.msk_embed.expand(B, N, -1)
            out["inputs_embeds"] = torch.where(modelling_mask.bool(), msk, x)
            # Causal attention: for position i, only positions 0..i are visible
            attn = torch.zeros(B, N, device=device, dtype=torch.long)
            for i in range(B):
                pos = int(mask_pos[i].item()) if mask_pos[i].dim() == 0 else mask_pos[i].item()
                pos = min(max(1, pos), N)
                attn[i, :pos] = 1
            out["attention_mask"] = attn
        else:
            # Decoding: append CLS after last valid chunk (pool at CLS position)
            seq_lens = out["attention_mask"].sum(dim=1)
            inputs_embeds = []
            for i in range(B):
                L = int(seq_lens[i].item())
                seq = torch.cat([x[i, :L], self.cls_embed[0], x[i, L:]], dim=0)
                inputs_embeds.append(seq)
            out["inputs_embeds"] = torch.stack(inputs_embeds, dim=0)
            # attention_mask: 1 for all valid positions including new CLS
            one = torch.ones(B, 1, device=device, dtype=torch.long)
            out["attention_mask"] = torch.cat([out["attention_mask"], one], dim=1)
        return out

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = batch["inputs_embeds"].float()
        if x.shape[-1] != self.embed_dim:
            x = self.proj(x)
        return x

    def loss(self, batch: Dict[str, torch.Tensor], outputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.is_decoding_mode:
            logits = outputs["decoding_logits"]
            labels = batch["labels"].long().squeeze(-1) if batch["labels"].dim() > 1 else batch["labels"].long()
            return {"loss": self.xe(logits, labels)}
        # CSM: reconstruct at modelling_mask (one position per sample)
        out = outputs["outputs"]  # (B, N, in_dim) after unembedder
        mod_mask = batch["modelling_mask"]  # (B, N, in_dim)
        target = batch["masked_inputs"]  # (B, in_dim)
        pred_at_mask = (out * mod_mask).sum(dim=1)  # (B, in_dim)
        return {"loss": self.mse(pred_at_mask, target)}


def make_embedder(in_dim: int, embed_dim: int = 256, dropout: float = 0.1) -> CSMEmbedder:
    return CSMEmbedder(in_dim=in_dim, embed_dim=embed_dim, dropout=dropout)
