"""Top-level EEG Foundation Model: encoder -> embedder -> decoder -> unembedder."""

import torch
import torch.nn as nn
from typing import Dict, Optional


class Model(nn.Module):
    """
    Pipeline: Raw/features -> Encoder (optional) -> Embedder -> Decoder -> Unembedder (optional).
    In decoding mode: no unembedder; decoder outputs decoding_logits.
    """

    def __init__(
        self,
        encoder: Optional[nn.Module],
        embedder: nn.Module,
        decoder: nn.Module,
        unembedder: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.embedder = embedder
        self.decoder = decoder
        self.unembedder = unembedder
        self.is_decoding_mode = False

    def switch_decoding_mode(
        self,
        is_decoding_mode: bool = False,
        num_decoding_classes: Optional[int] = None,
    ) -> None:
        self.is_decoding_mode = is_decoding_mode
        self.embedder.switch_decoding_mode(is_decoding_mode=is_decoding_mode)
        self.decoder.switch_decoding_mode(
            is_decoding_mode=is_decoding_mode,
            num_decoding_classes=num_decoding_classes,
        )

    def prep_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self.embedder.prep_batch(dict(batch))

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        prep_batch: bool = True,
        return_batch: bool = False,
    ):
        if self.encoder is not None:
            x = batch["inputs"]
            if x.dim() == 4:
                features = self.encoder(x)
            else:
                features = x
            batch = dict(batch)
            batch["inputs"] = features

        if prep_batch:
            if batch["inputs"].dim() == 4:
                b, n, c, t = batch["inputs"].shape
                batch["inputs"] = batch["inputs"].view(b, n, c * t)
            batch = self.prep_batch(batch)
        batch["inputs_embeds"] = self.embedder(batch)

        outputs = self.decoder(batch)

        if self.unembedder is not None and not self.is_decoding_mode:
            outputs["outputs"] = self.unembedder(outputs["outputs"])["outputs"]

        return (outputs, batch) if return_batch else outputs

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        return_outputs: bool = False,
    ):
        outputs, batch = self.forward(batch, prep_batch=True, return_batch=True)
        losses = self.embedder.loss(batch=batch, outputs=outputs)
        if "loss" not in losses:
            losses["loss"] = sum(losses.values())
        return (losses, outputs) if return_outputs else losses
