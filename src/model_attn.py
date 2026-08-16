"""
Sequence model over MERT features — replacement for the flattened MLP.

The existing NavahiClassifier concatenates 12 segments x 3 layers x 768 into a
single 27648-vector and feeds it to an MLP whose first layer alone holds ~28M
parameters, trained on ~7100 windows. Three consequences:

  * the temporal axis is destroyed — each segment position gets its own
    weights, so nothing is shared across time and order carries no meaning;
  * capacity sits in the least useful place, inviting overfitting;
  * everything passes through a 32-unit bottleneck before the class head.

It also hard-selects 3 of MERT's 13 layers by grid search, when the standard
practice for frozen SSL features (SUPERB) is a learned weighted sum over all
layers — the weights are 13 parameters and remove a grid dimension entirely.

This model instead treats the window as a sequence:

  (B, T=12, L=13, D=768)
    -> learned softmax weights over L              (B, T, D)
    -> linear projection to d_model                (B, T, d)
    -> + positional embedding
    -> TransformerEncoder (n_layers, n_heads)      (B, T, d)
    -> attention pooling over T                    (B, d)
    -> classification head (+ coordinate head)

~2M parameters rather than ~28M, with actual temporal modelling. Features are
already cached as (N_segs, 13, 768), so this needs no re-extraction.
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import NUM_CLASSES, LAMBDA_REG

EMBED_DIM = 768
N_LAYERS_MERT = 13


class AttentivePooling(nn.Module):
    """Weighted mean over time, with weights predicted from the sequence."""

    def __init__(self, d_model):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x, mask=None):           # x: (B, T, d)
        w = self.score(x)                      # (B, T, 1)
        if mask is not None:
            w = w.masked_fill(~mask.unsqueeze(-1), float("-inf"))
        w = torch.softmax(w, dim=1)
        return (x * w).sum(1)                  # (B, d)


class NavahiAttentiveClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        d_model:     int = 256,
        n_heads:     int = 4,
        n_layers:    int = 2,
        max_len:     int = 64,
        dropout:     float = 0.2,
        lambda_reg:  float = LAMBDA_REG,
        cls_weight:  float = 1.0,
        class_weights=None,
        embed_dim:   int = EMBED_DIM,
        n_mert_layers: int = N_LAYERS_MERT,
        layer_dropout: float = 0.0,
    ):
        super().__init__()
        self.lambda_reg = lambda_reg
        self.cls_weight = cls_weight
        self.layer_dropout = layer_dropout

        # Learned weighting over MERT layers (SUPERB-style weighted sum).
        self.layer_logits = nn.Parameter(torch.zeros(n_mert_layers))

        self.in_norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, activation="gelu", batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.pool = AttentivePooling(d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        self.cls_head = nn.Linear(d_model, num_classes)
        self.reg_head = nn.Linear(d_model, 2)

        # class_weights counteracts the 5.8:1 training imbalance (Gilan 27.4%
        # vs Bushehr 4.7%), which otherwise biases predictions toward the
        # majority regions — the dominant Golestan -> Gilan confusion.
        self.cls_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        self.reg_loss_fn = nn.MSELoss()

    def forward(self, x):
        """x: (B, T, L, D) raw MERT hidden states for one window."""
        w = torch.softmax(self.layer_logits, dim=0)
        if self.training and self.layer_dropout > 0:
            keep = (torch.rand_like(w) > self.layer_dropout).float()
            if keep.sum() > 0:
                w = w * keep
                w = w / w.sum()
        h = (x * w.view(1, 1, -1, 1)).sum(2)        # (B, T, D)

        h = self.proj(self.in_norm(h))              # (B, T, d)
        h = h + self.pos[:, : h.size(1)]
        h = self.encoder(h)
        h = self.out_norm(self.pool(h))
        h = self.drop(h)
        return self.cls_head(h), self.reg_head(h)

    def compute_loss(self, logits, coords_pred, labels, coords_true):
        l_cls = self.cls_loss_fn(logits, labels)
        l_reg = self.reg_loss_fn(coords_pred, coords_true)
        total = self.cls_weight * l_cls + self.lambda_reg * l_reg
        return total, l_cls.item(), l_reg.item()

    def layer_weights(self):
        """Softmax weights over MERT layers — which depths the model relies on."""
        return torch.softmax(self.layer_logits.detach(), dim=0).cpu().numpy()
