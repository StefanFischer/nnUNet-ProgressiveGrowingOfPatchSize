"""
nnU-Net's soft Dice, averaged only over the classes present in the ground truth.

The rule is the classes='present' option of the Lovasz-Softmax loss (Berman et al., CVPR 2018), the default of
mmsegmentation's LovaszLoss: classes that do not occur in the ground truth are skipped instead of entering the mean.

nnU-Net's MemoryEfficientSoftDiceLoss averages over all classes. An absent class gives
smooth / (sum_pred + smooth) ~ 0 with practically no gradient, but it still counts in the mean, so the weight of the
present classes is (number present) / (number of classes) and shrinks with every absent class. With many classes and
small (PGPS) patches most classes are absent and that weight changes with the patch size. Averaging over the present
classes only makes each present class's Dice weight independent of how many classes are absent. Stray predictions of
an absent class are then not seen by the Dice at all (as in nnU-Net they hardly were); the cross entropy still
penalizes them.

Presence is decided at the granularity of the Dice terms, like mmsegmentation's per_image switch:
  * batch_dice=True: one Dice per class over the batch (over all GPUs under DDP, as in nnU-Net); classes present
    anywhere in the batch are averaged
  * batch_dice=False: one Dice per (sample, class); the pairs whose class is present in that sample are averaged
Background is excluded or included by do_bg as in nnU-Net. Voxels excluded by the loss mask (ignore label) do not count
towards presence. If no class is present at all, the Dice term is 0 (still part of the graph).
"""
import torch

from nnunetv2.training.loss.dice import global_sum
from nnunetv2.training.loss.dice_statistics import PerSampleStatisticsDiceLoss


class PresentClassDiceLoss(PerSampleStatisticsDiceLoss):
    def forward(self, x, y, loss_mask=None):
        intersect, sum_pred, sum_gt = self._per_sample_statistics(x, y, loss_mask)

        if self.batch_dice:
            # as MemoryEfficientSoftDiceLoss: this rank's samples first, then over the ranks
            intersect = intersect.sum(0, dtype=torch.float32)
            sum_pred = sum_pred.sum(0, dtype=torch.float32)
            sum_gt = sum_gt.sum(0, dtype=torch.float32)
            if self.ddp:
                intersect = global_sum(intersect)
                sum_pred = global_sum(sum_pred)
                sum_gt = global_sum(sum_gt)

        dc = (2 * intersect + self.smooth) / (sum_gt + sum_pred + float(self.smooth)).clamp_min(1e-8)
        # masked mean instead of indexing, so that the shape does not depend on the data (torch.compile)
        present = (sum_gt > 0).to(dc.dtype)
        return -(dc * present).sum() / present.sum().clamp_min(1)
