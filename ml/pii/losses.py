"""Custom partial-label marginal cross-entropy loss for Stage 2 PII token classification.

Implements:
    L = logsumexp(all label logits) - logsumexp(allowed label logits)
for every token with non-empty allowed_label_masks, computed stably in float32.
Tokens with empty allowed_label_masks (=0) or supervision_mask (=0) (padding, [CLS]/[SEP],
unsupported sensitive spans, and duplicate overlap context tokens) contribute zero loss
and zero direct logit gradient.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ml.pii.alignment import NUM_BIO_LABELS


def decode_bitmasks_to_boolean_tensor(
    allowed_label_masks: torch.Tensor,
    num_labels: int = NUM_BIO_LABELS,
) -> torch.Tensor:
    """Decode non-negative integer bitmasks [B, T] into boolean tensor [B, T, C]."""
    if num_labels <= 0 or num_labels > 62:
        raise ValueError(f"num_labels must lie in [1, 62], got {num_labels}")
    masks_i64 = allowed_label_masks.to(torch.int64)
    max_valid_mask = (1 << num_labels) - 1
    if bool(((masks_i64 < 0) | (masks_i64 > max_valid_mask)).any()):
        raise ValueError(
            f"allowed_label_masks contains out-of-range bitmask outside [0, {max_valid_mask}]."
        )
    shifts = torch.arange(num_labels, device=allowed_label_masks.device, dtype=torch.int64)
    return ((masks_i64.unsqueeze(-1) >> shifts) & 1).bool()


def compute_partial_label_loss(
    logits: torch.Tensor,
    allowed_label_masks: torch.Tensor,
    supervision_mask: torch.Tensor | None = None,
    *,
    reduction: str = "mean",
) -> tuple[torch.Tensor, int]:
    """Compute partial-label NLL over allowed label sets stably in float32.

    Returns (loss_tensor, supervised_token_count).
    Supports reduction='mean' (average over supervised tokens), 'sum' (exact supervised-token
    normalization across gradient-accumulation microbatches), or 'none'.
    """
    if logits.ndim != 3:
        raise ValueError(f"Expected logits shape [B, T, C], got {tuple(logits.shape)}")
    batch_size, seq_len, num_labels = logits.shape
    if allowed_label_masks.shape != (batch_size, seq_len):
        raise ValueError(
            f"allowed_label_masks shape {tuple(allowed_label_masks.shape)} != {(batch_size, seq_len)}"
        )

    logits_f32 = logits.float()
    allowed_bool = decode_bitmasks_to_boolean_tensor(allowed_label_masks, num_labels=num_labels)
    is_supervised = allowed_bool.any(dim=-1)
    if supervision_mask is not None:
        if supervision_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"supervision_mask shape {tuple(supervision_mask.shape)} != {(batch_size, seq_len)}"
            )
        if bool(((supervision_mask != 0) & (supervision_mask != 1)).any()):
            raise ValueError("supervision_mask must contain strictly binary values {0, 1}.")
        sup_bool = supervision_mask == 1
        inconsistent = sup_bool & (~is_supervised)
        if bool(inconsistent.any()):
            raise ValueError(
                "Invalid supervision batch: found supervision_mask==1 with empty allowed_label_masks==0."
            )
        is_supervised = is_supervised & sup_bool

    sup_count = int(is_supervised.sum().item())
    if sup_count == 0:
        # Differentiable finite zero even if raw logits contain +/-inf or NaN at ignored positions.
        safe_zero = (torch.nan_to_num(logits_f32, nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum()
        if reduction == "none":
            out_zero = (torch.nan_to_num(logits_f32, nan=0.0, posinf=0.0, neginf=0.0) * 0.0).sum(dim=-1)
            return out_zero, 0
        return safe_zero, 0

    sup_logits = logits_f32[is_supervised]       # [N_sup, C]
    if not bool(torch.isfinite(sup_logits).all()):
        raise FloatingPointError("Non-finite logits encountered on supervised token positions.")
    sup_allowed = allowed_bool[is_supervised]    # [N_sup, C] (each row >= 1 True guaranteed)

    log_z_all = torch.logsumexp(sup_logits, dim=-1)
    masked_allowed = sup_logits.masked_fill(~sup_allowed, float("-inf"))
    log_z_allowed = torch.logsumexp(masked_allowed, dim=-1)
    token_losses = log_z_all - log_z_allowed

    if reduction == "sum":
        return token_losses.sum(), sup_count
    if reduction == "mean":
        return token_losses.mean(), sup_count
    if reduction == "none":
        out = torch.zeros((batch_size, seq_len), dtype=torch.float32, device=logits.device)
        out[is_supervised] = token_losses
        return out, sup_count
    raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'.")


class PartialLabelCrossEntropyLoss(nn.Module):
    """Module wrapper for partial-label marginal cross-entropy over 19-bit BIO bitmasks."""

    def __init__(self, *, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction {reduction!r}")
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        allowed_label_masks: torch.Tensor,
        supervision_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        loss, _ = compute_partial_label_loss(
            logits,
            allowed_label_masks,
            supervision_mask,
            reduction=self.reduction,
        )
        return loss
