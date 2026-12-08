"""
Paired batch Dice: batch Dice computed within (random patch, foreground patch) pairs, then averaged over the pairs.

nnU-Net's default batch is 2 patches: one random and one forced-foreground. Its batch Dice therefore computes one
Dice per class over one such pair. With the large batches of PGPS, nnU-Net's batch Dice pools TP / FP / FN of all
patches before the Dice, so the patches with the most foreground voxels dominate each class: a large lesion
outweighs many small ones. The paired batch Dice keeps the default structure instead: the batch is split into the
pairs nnU-Net would have formed, each pair gets nnU-Net's batch Dice, and the pairs are averaged with equal weight.
Every pair, and thereby every foreground patch whatever the size of its object, has the same weight.

  * for a batch of exactly one pair (default nnU-Net, batch size 2, with 0.33 as well as 0.5) this is nnU-Net's batch
    Dice
  * classes are handled exactly as in nnU-Net: no masking, a class absent from a pair contributes
    smooth / (sum_pred + smooth) ~ 0 like an absent class in nnU-Net's batch Dice, and the mean runs over all
    classes (do_bg as configured) and all pairs
  * pairs never span GPUs, so there is no all-reduce (nnU-Net's batch Dice sums over the global batch under DDP)

Which patch is which follows the dataloader's rule (nnUNetDataLoader._oversample_last_XX_percent): the first
round(b * (1 - oversample_foreground_percent)) patches are random, the rest are forced-foreground. There is one group
per foreground patch, and the random patches are dealt round-robin over the groups (random patch j goes to group
j % n_fg), so that every group holds exactly one foreground patch. With oversample_foreground_percent = 0.5 these are
the (random, foreground) pairs; with 0.33 (nnU-Net's default) a group is one foreground patch and about two random
ones; above 0.5 some groups are a foreground patch alone. A group without a foreground patch would score its
background-only Dice as 1e-5 / (sum_pred + 1e-5), i.e. ~1 or ~0 depending on whether the summed probability of a class
is below the smoothing term, which is meaningless; that only happens when a batch has no foreground patch at all
(oversample_foreground_percent = 0 on a rank), and then every patch is its own group. Probabilistic oversampling has
no fixed order and is not supported.

The per-sample statistics come from PerSampleStatisticsDiceLoss (chunked over the batch only when a launch would
exceed the int32 limit, exact otherwise), so this works with and without ChunkedLossMixin.
"""
import torch

from nnunetv2.training.loss.dice_statistics import PerSampleStatisticsDiceLoss


def pair_groups(batch_size: int, oversample_foreground_percent: float) -> torch.Tensor:
    """
    Group index of every sample, (batch_size,) long. Samples [0, n_random) are random and [n_random, b) forced
    foreground, as in nnUNetDataLoader._oversample_last_XX_percent. One group per foreground patch; random patch j
    joins group j % n_fg. Without foreground patches every sample is its own group.
    """
    n_random = round(batch_size * (1 - oversample_foreground_percent))
    n_fg = batch_size - n_random
    if n_fg == 0:
        return torch.arange(batch_size)
    groups = torch.empty(batch_size, dtype=torch.long)
    groups[:n_random] = torch.arange(n_random) % n_fg
    groups[n_random:] = torch.arange(n_fg)
    return groups


class PairedBatchDiceLoss(PerSampleStatisticsDiceLoss):
    def __init__(self, apply_nonlin=None, batch_dice: bool = True, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, oversample_foreground_percent: float = 0.5):
        # batch_dice and ddp are accepted for signature compatibility with nnU-Net's Dice losses: pairing is a batch
        # Dice by definition and pairs never span GPUs
        super().__init__(apply_nonlin=apply_nonlin, batch_dice=True, do_bg=do_bg, smooth=smooth, ddp=False)
        if not 0 <= oversample_foreground_percent <= 1:
            raise ValueError(f'oversample_foreground_percent must be in [0, 1], got {oversample_foreground_percent}')
        self.oversample_foreground_percent = oversample_foreground_percent

    def forward(self, x, y, loss_mask=None):
        intersect, sum_pred, sum_gt = self._per_sample_statistics(x, y, loss_mask)

        groups = pair_groups(x.shape[0], self.oversample_foreground_percent).to(intersect.device)
        n_groups = int(groups.max()) + 1

        def group_sum(t):
            return torch.zeros((n_groups, t.shape[1]), device=t.device, dtype=t.dtype).index_add_(0, groups, t)

        intersect, sum_pred, sum_gt = group_sum(intersect), group_sum(sum_pred), group_sum(sum_gt)
        # nnU-Net's batch Dice per pair and class, then the mean over pairs and classes
        dc = (2 * intersect + self.smooth) / (sum_gt + sum_pred + float(self.smooth)).clamp_min(1e-8)
        return -dc.mean()
