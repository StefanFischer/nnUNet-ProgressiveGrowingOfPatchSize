"""
Deep-supervision-consistency entropy minimization for semi-supervised segmentation.

Idea: nnU-Net's deep supervision heads predict the segmentation at several resolutions. A voxel is considered
"stable" if the argmax prediction agrees across all considered resolutions (lower resolution predictions are upsampled
with nearest neighbor interpolation to the full resolution). Entropy minimization is applied to the full resolution
prediction at stable voxels only.
"""
import math
from typing import List, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_ds_stability_mask(outputs: List[torch.Tensor], num_scales: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    outputs: deep supervision outputs (highest resolution first), each of shape (B, C, *spatial)
    num_scales: number of outputs (starting from the highest resolution) that must agree. Must be >= 2.

    Returns (stable_mask, full_res_argmax), both of shape (B, *spatial_full_res). stable_mask is bool.
    """
    assert 2 <= num_scales <= len(outputs), f'num_scales must be in [2, {len(outputs)}], got {num_scales}'
    full_shape = outputs[0].shape[2:]
    ref = outputs[0].argmax(1)
    stable = torch.ones_like(ref, dtype=torch.bool)
    for o in outputs[1:num_scales]:
        pred = o.argmax(1, keepdim=True).float()
        # nearest-exact: for integer scale factors each low-res voxel maps exactly onto its block of high-res voxels
        pred_up = F.interpolate(pred, size=full_shape, mode='nearest-exact')[:, 0].long()
        stable &= pred_up == ref
    return stable, ref


def masked_entropy(logits: torch.Tensor, mask: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    Mean softmax entropy of logits (B, C, *spatial) over voxels where mask (B, *spatial) is True.
    normalize: divide by log(C) so that the entropy is in [0, 1] regardless of the number of classes.
    Returns 0 (with gradient path intact) if the mask is empty.
    """
    logits = logits.float()
    log_p = F.log_softmax(logits, dim=1)
    ent = -(log_p.exp() * log_p).sum(1)
    if normalize:
        ent = ent / math.log(logits.shape[1])
    mask = mask.to(ent.dtype)
    return (ent * mask).sum() / mask.sum().clamp_min(1.0)


def ds_consistency_entropy_loss(outputs: List[torch.Tensor], num_scales: int, normalize: bool = True):
    """
    Returns (loss, stable_mask, full_res_argmax).
    """
    stable, ref = compute_ds_stability_mask(outputs, num_scales)
    return masked_entropy(outputs[0], stable, normalize), stable, ref
