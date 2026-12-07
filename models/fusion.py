"""Balanced hybrid fusion of the classical and quantum bottleneck features."""

import torch
import torch.nn as nn


def _expansion(in_features: int, hidden: int, out_features: int, dropout: float) -> nn.Sequential:
    """``Linear -> LayerNorm -> ReLU -> Dropout -> Linear``."""
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.LayerNorm(hidden),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden, out_features),
    )


def _attention(in_features: int, hidden: int) -> nn.Sequential:
    """Scalar content-based gate ``sigmoid(Linear(ReLU(Linear(x))))``."""
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 1),
        nn.Sigmoid(),
    )


class BalancedHybridFusion(nn.Module):
    """Fuse a classical vector ``c`` and a quantum vector ``q`` with equal footing.

    1. **Expand**: ``c2 = Expand_c(c)`` and ``q2 = Expand_q(q)``, both 512-D.
    2. **Attend**: scalar gates ``w_c = A_c(c2)`` and ``w_q = A_q(q2)``.
    3. **Balance**: ``norm_c = w_c / (w_c + w_q + eps)`` and
       ``norm_q = w_q / (w_c + w_q + eps)``, so ``norm_c + norm_q = 1`` and
       neither branch can dominate.
    4. **Fuse**: ``h_attn = ReLU(Dropout(Linear([norm_c * c2 ; norm_q * q2])))``.

    The returned ``h_attn`` (``fused_dim``-D) modulates the bottleneck channel-wise.
    """

    def __init__(
        self,
        in_features: int = 6,
        hidden_dim: int = 256,
        fused_dim: int = 512,
        attention_hidden: int = 128,
        dropout: float = 0.2,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.eps = eps
        self.exp_c = _expansion(in_features, hidden_dim, fused_dim, dropout)
        self.exp_q = _expansion(in_features, hidden_dim, fused_dim, dropout)
        self.att_c = _attention(fused_dim, attention_hidden)
        self.att_q = _attention(fused_dim, attention_hidden)
        self.fuse = nn.Sequential(
            nn.Linear(2 * fused_dim, fused_dim),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
        )

    def forward(self, c: torch.Tensor, q: torch.Tensor, return_weights: bool = False):
        c2, q2 = self.exp_c(c), self.exp_q(q)
        w_c, w_q = self.att_c(c2), self.att_q(q2)

        total = w_c + w_q + self.eps
        norm_c, norm_q = w_c / total, w_q / total

        h_attn = self.fuse(torch.cat([norm_c * c2, norm_q * q2], dim=1))
        if return_weights:
            return h_attn, norm_c, norm_q
        return h_attn
