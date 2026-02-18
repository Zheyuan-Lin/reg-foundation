"""Small causal GPT decoder over chunk embeddings + optional decoding head."""

import torch
import torch.nn as nn
from typing import Dict, Optional


class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        if mask is not None:
            # mask (B, N): 1 = attend, 0 = mask out
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, float("-inf"))
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 4, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, dropout)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * mlp_ratio, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x


class GPTDecoder(nn.Module):
    """
    Causal transformer over chunk embeddings.
    In decoding mode: pool last position (CLS) and add linear head -> logits.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        num_decoding_classes: Optional[int] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_decoding_classes = num_decoding_classes
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.pooler = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
        )
        self.decoding_head = (
            nn.Linear(embed_dim, num_decoding_classes) if num_decoding_classes else None
        )
        self.is_decoding_mode = num_decoding_classes is not None

    def switch_decoding_mode(
        self,
        is_decoding_mode: bool = False,
        num_decoding_classes: Optional[int] = None,
    ) -> None:
        self.is_decoding_mode = is_decoding_mode
        if is_decoding_mode and num_decoding_classes is not None:
            self.num_decoding_classes = num_decoding_classes
            self.decoding_head = nn.Linear(self.embed_dim, num_decoding_classes).to(
                next(self.parameters()).device
            )
        else:
            self.decoding_head = None

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        x = batch["inputs_embeds"]
        attn_mask = batch.get("attention_mask")
        if attn_mask is not None:
            attn_mask = (attn_mask > 0.5).float()

        for block in self.blocks:
            x = block(x, attn_mask)
        x = self.ln_f(x)
        out = {"outputs": x}

        if self.is_decoding_mode and self.decoding_head is not None:
            # Pool at last valid position (CLS is appended after chunks)
            B = x.size(0)
            if attn_mask is not None:
                lengths = attn_mask.sum(dim=1).long().clamp(min=1)
                pooled = x[torch.arange(B, device=x.device), lengths - 1]
            else:
                pooled = x[:, -1]
            pooled = self.pooler(pooled)
            out["decoding_logits"] = self.decoding_head(pooled)

        return out


def make_decoder(
    embed_dim: int = 256,
    num_layers: int = 2,
    num_heads: int = 4,
    dropout: float = 0.1,
    num_decoding_classes: Optional[int] = None,
) -> GPTDecoder:
    return GPTDecoder(
        embed_dim=embed_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
        num_decoding_classes=num_decoding_classes,
    )
