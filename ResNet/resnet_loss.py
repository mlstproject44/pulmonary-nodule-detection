from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Focal Loss
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Binary Focal Loss for single-output classification.

    FL(p_t) = −α_t · (1 − p_t)^γ · log(p_t)

    where  p_t  = sigmoid(logit)          if y = 1
                = 1 − sigmoid(logit)      if y = 0

    Parameters
    ──────────
    alpha : float
        Weight for the positive class.  Complement (1-alpha) is used for
        the negative class.  See module docstring on how to choose this
        when combined with WeightedRandomSampler.
    gamma : float
        Focusing exponent.  0 reduces to standard binary cross-entropy
        (with alpha weighting).  2.0 is the value used in the original
        paper and works well for CT nodule classification.
    reduction : str
        'mean'  → scalar loss (default, use for training)
        'sum'   → sum over batch
        'none'  → per-sample loss tensor (useful for hard-negative analysis)
    label_smoothing : float
        Smooths the binary targets by ε: y → y*(1−ε) + ε/2.
        Helps prevent overconfident predictions.  0.0 = disabled.
        Recommended range if enabled: 0.05–0.10.
        Note: label smoothing partially overlaps with what focal loss already
        does via the (1−p_t)^γ term; keep ε ≤ 0.10 if using both.
    """

    def __init__(
        self,
        alpha: float = 0.50,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0, 1]; got {alpha}")
        if gamma < 0:
            raise ValueError(f"gamma must be ≥ 0; got {gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean'|'sum'|'none'; got {reduction}")
        if not (0.0 <= label_smoothing < 0.5):
            raise ValueError(f"label_smoothing must be in [0, 0.5); got {label_smoothing}")

        self.alpha           = alpha
        self.gamma           = gamma
        self.reduction       = reduction
        self.label_smoothing = label_smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ──────────
        inputs  : torch.Tensor, shape (B,) or (B, 1)
            Raw model logits (before sigmoid).
        targets : torch.Tensor, shape (B,) or (B, 1)
            Binary labels as float (0.0 or 1.0).

        Returns
        ───────
        torch.Tensor — scalar (reduction='mean'/'sum') or (B,) tensor ('none').
        """
        inputs  = inputs.view(-1)
        targets = targets.view(-1).float()

        if self.label_smoothing > 0.0:
            eps     = self.label_smoothing
            targets = targets * (1.0 - eps) + eps / 2.0

        # ── BCE computed in log-space for numerical stability ─────────────
        bce = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction="none"
        )

        # ── p_t: probability assigned to the correct class ────────────────
        p    = torch.sigmoid(inputs)
        p_t  = p * targets + (1.0 - p) * (1.0 - targets)

        # ── Focal weight: (1 − p_t)^γ ────────────────────────────────────
        focal_weight = (1.0 - p_t).pow(self.gamma)

        # ── α weighting: α for positives, (1−α) for negatives ────────────
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)

        loss = alpha_t * focal_weight * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss   # 'none' → per-sample

    def extra_repr(self) -> str:
        return (
            f"alpha={self.alpha}, gamma={self.gamma}, "
            f"reduction='{self.reduction}', "
            f"label_smoothing={self.label_smoothing}"
        )

def get_loss(
    use_weighted_sampler: bool = True,
    gamma: float = 2.0,
    label_smoothing: float = 0.0,
) -> FocalLoss:
    """
    Return a FocalLoss.

    Parameters
    ──────────
    use_weighted_sampler : bool
        True  → batches are already ~50/50 → α = 0.50 (symmetric).
        False → raw imbalanced batches (2–5 % positive) → α = 0.75.
    gamma : float
        Focusing exponent (default 2.0).
    label_smoothing : float
        Passed through to FocalLoss.
    """
    alpha = 0.50 if use_weighted_sampler else 0.75
    return FocalLoss(alpha=alpha, gamma=gamma, label_smoothing=label_smoothing)
