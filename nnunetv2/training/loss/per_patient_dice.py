"""
Per-patient batch Dice for the split-crop PGPS dataloader: TP / FP / FN of all patches of one patient are summed
before the Dice (batch Dice within a patient), never across patients, and the result is averaged over the patients and
classes.

Split-crop (nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance.nnUNetDataLoader) fills a batch of b patches from
original_batch_size patients: k = ceil(b / original_batch_size) consecutive patches come from one patient (sample j
belongs to patient j // k; the last patient gets fewer patches if b is not divisible by k). Patients alternate between
only random and only foreground patches.

Why: split-crop outperforming single-crop suggests that PGPS works best when each volume is shown as completely as
possible. This extends the idea to the loss: the many small patches of one patient are scored as one prediction of
that patient, as if it had been shown as one large patch, while patients keep equal weight (no pooling across
patients, so a patient with large structures does not outweigh one with small ones).

  * at the final stage (b = original_batch_size, k = 1) every patient is a single patch and this is exactly
    nnU-Net's per-sample Dice (batch_dice=False), the default for datasets with small volumes; also in validation,
    whose batches have b = original_batch_size
  * classes are handled as in nnU-Net: no masking; a class absent from a patient's patches contributes
    smooth / (sum_pred + smooth), and the mean runs over all classes (do_bg as configured) and all patients
  * patients never span GPUs, so there is no all-reduce (the ddp argument is ignored)
"""
from math import ceil

import torch

from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss


def patient_groups(batch_size: int, original_batch_size: int) -> torch.Tensor:
    """Patient index of every sample, (batch_size,) long, as the split-crop dataloader assigns them."""
    crops_per_patient = ceil(batch_size / original_batch_size)
    return torch.arange(batch_size) // crops_per_patient


class PerPatientBatchDiceLoss(MemoryEfficientSoftDiceLoss):
    def __init__(self, apply_nonlin=None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, original_batch_size: int = 2):
        # batch_dice and ddp are accepted for signature compatibility: the pooling is per patient by definition and
        # patients never span GPUs
        super().__init__(apply_nonlin=apply_nonlin, batch_dice=False, do_bg=do_bg, smooth=smooth, ddp=False)
        if original_batch_size < 1:
            raise ValueError(f'original_batch_size must be >= 1, got {original_batch_size}')
        self.original_batch_size = original_batch_size

    def forward(self, x, y, loss_mask=None):
        # per-sample statistics exactly as MemoryEfficientSoftDiceLoss computes them
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)
        axes = tuple(range(2, x.ndim))
        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))
            if x.shape == y.shape:
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)
            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]
            sum_gt = y_onehot.sum(axes) if loss_mask is None else (y_onehot * loss_mask).sum(axes)
        if not self.do_bg:
            x = x[:, 1:]
        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes)
            sum_pred = x.sum(axes)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes)
            sum_pred = (x * loss_mask).sum(axes)

        # sum the (b, c) statistics per patient
        groups = patient_groups(x.shape[0], self.original_batch_size).to(x.device)
        n_patients = int(groups[-1]) + 1

        dtype = intersect.dtype  # the dtype the stock Dice computes in (sum_gt is an integer count)

        def per_patient(t):
            t = t.to(dtype)
            return torch.zeros((n_patients, t.shape[1]), device=t.device, dtype=t.dtype).index_add_(0, groups, t)

        intersect, sum_pred, sum_gt = per_patient(intersect), per_patient(sum_pred), per_patient(sum_gt)
        dc = (2 * intersect + self.smooth) / (torch.clip(sum_gt + sum_pred + self.smooth, 1e-8))
        return -dc.mean()

