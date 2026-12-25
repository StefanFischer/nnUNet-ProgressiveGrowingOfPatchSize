"""
Deep supervision with the class fractions of each low-resolution voxel.

nnU-Net builds the target of a low-resolution output by taking one voxel of each block (DownsampleSegForDSTransform).
Here a low-resolution voxel's target is the fraction of each class among the full-resolution voxels of its block
(average pooling of the one-hot segmentation), and the loss of the low-resolution outputs is

  * cross entropy against these fractions, on every voxel: -sum_c fraction_c * log softmax(logits)_c. Its minimum is
    reached where the softmax equals the fractions, so the network learns the class average of the block
  * Dice only on pure voxels (one class has fraction 1, i.e. all full-resolution voxels of the block have that class),
    with that class as target; mixed blocks are left out of the Dice (loss_mask)

The full-resolution output keeps nnU-Net's Dice + CE against the label map. Dice and CE are weighted as in nnU-Net
(weight_dice, weight_ce of the loss), the outputs as in nnU-Net's deep supervision.

  * the targets of the low-resolution outputs are float tensors with one channel per class (num_classes x the voxels of
    that output), so data loading moves more data than with label maps; for datasets with very many classes that can
    matter
  * only label (softmax) training without an ignore label: region-based training and ignore labels are refused
  * labels must be 0 .. num_classes - 1 (nnU-Net's convention), the scales must divide the patch size

Soft Dice (soft_ds_dice = 'soft', the _SoftDice trainers): the Dice of the low-resolution outputs on every voxel, with
the class fractions as targets, instead of on the pure voxels only. Plain soft Dice, 2 sum(p t) / (sum p + sum t),
accepts fractional targets but does not learn them: its gradient for a voxel is positive where t > Dice / 2 and
negative below, so it pushes every prediction to 0 or 1 (a majority vote at a threshold of about Dice / 2). This uses
the Dice semimetric loss instead (Wang & Blaschko et al., "Dice Semimetric Losses: Optimizing the Dice Score with Soft
Labels", MICCAI 2023), which replaces 2 sum(p t) by sum p + sum t - sum |p - t|:

    Dice = (sum p + sum t - sum |p - t| + smooth) / (sum p + sum t + smooth)

For hard targets (t in {0, 1}) this is exactly nnU-Net's soft Dice (p + 1 - (1 - p) = 2 p, and p - p = 0); for
fractional targets it is 1 if and only if p = t, so its optimum is the class fractions, like that of the cross
entropy. The Dice keeps the settings of the wrapped Dice loss (nonlinearity, batch Dice, background, smooth, DDP).
"""
import math
from typing import List, Tuple, Union

import torch
import torch.nn.functional as F
from batchgeneratorsv2.transforms.base.basic_transform import SegOnlyTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from torch import nn

from nnunetv2.training.loss.dice import global_sum
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Bottleneck import \
    _StageNormLogMixin


def class_fractions(labels: torch.Tensor, num_classes: int, ratios) -> torch.Tensor:
    """
    The fraction of every class in each block of size ratios of a label map (spatial dims only, values 0 ..
    num_classes - 1): (num_classes, *spatial // ratios) float32. Equals average pooling the one-hot labels with
    kernel = stride = ratios, but counts every voxel into its (class, block) bin, written directly in the class-first
    layout of the result: no one-hot map of the full resolution, and the counting time grows with the number of
    voxels, not with the number of classes.
    """
    spatial = labels.shape
    new_shape = [i // r for i, r in zip(spatial, ratios)]
    num_blocks = math.prod(new_shape)
    block = torch.zeros((), dtype=torch.long)
    for axis, (n, r, nb) in enumerate(zip(spatial, ratios, new_shape)):
        view = [1] * len(spatial)
        view[axis] = n
        block = block * nb + (torch.arange(n) // r).view(view)
    key = (labels.long() * num_blocks + block).flatten()
    # whole counts (exact in float32 up to 2 ** 24 voxels per block), divided once: a pure block is exactly 1
    fractions = torch.zeros(num_classes * num_blocks, dtype=torch.float32)
    fractions.scatter_add_(0, key, torch.ones(key.numel(), dtype=torch.float32))
    fractions /= math.prod(ratios)
    return fractions.view(num_classes, *new_shape)


def _pool_fractions(fractions: torch.Tensor, ratios) -> torch.Tensor:
    """Class fractions of blocks made of ratios blocks of equal size: their average."""
    pool = {1: F.avg_pool1d, 2: F.avg_pool2d, 3: F.avg_pool3d}[fractions.ndim - 1]
    return pool(fractions, kernel_size=list(ratios), stride=list(ratios))


class SoftDownsampleSegForDSTransform(SegOnlyTransform):
    """
    Scale 1: the segmentation as it is. Lower scales: the fraction of every class in each block (num_classes channels,
    float32), i.e. the one-hot segmentation average pooled with kernel = stride = block size (class_fractions).
    """
    def __init__(self, ds_scales: Union[List, Tuple], num_classes: int):
        super().__init__()
        self.ds_scales = ds_scales
        self.num_classes = int(num_classes)

    def _apply_to_segmentation(self, segmentation: torch.Tensor, **params) -> List[torch.Tensor]:
        assert segmentation.shape[0] == 1, 'one segmentation channel expected'
        spatial = segmentation.shape[1:]
        labels = None
        previous = None  # (ratios, fractions) of the last scale computed
        results = []
        for s in self.ds_scales:
            if not isinstance(s, (tuple, list)):
                s = [s] * len(spatial)
            assert len(s) == len(spatial)
            if all(i == 1 for i in s):
                results.append(segmentation)
                continue
            new_shape = [round(i * j) for i, j in zip(spatial, s)]
            assert all(n > 0 and i % n == 0 for i, n in zip(spatial, new_shape)), \
                f'deep supervision scale {s} does not divide the patch {tuple(spatial)}'
            ratios = [i // n for i, n in zip(spatial, new_shape)]
            if labels is None:
                labels = segmentation[0].long()
                assert labels.min() >= 0 and labels.max() < self.num_classes, \
                    f'labels must be in 0 .. {self.num_classes - 1}, got {int(labels.min())} .. {int(labels.max())}'
            # pool the previous (finer) fractions where the blocks nest and that reads fewer values than counting the
            # full resolution again; the result is the same up to float rounding (pure blocks stay exactly 1)
            if previous is not None and all(r % p == 0 for r, p in zip(ratios, previous[0])) and \
                    previous[1].numel() <= labels.numel():
                fractions = _pool_fractions(previous[1], [r // p for r, p in zip(ratios, previous[0])])
            else:
                fractions = class_fractions(labels, self.num_classes, ratios)
            previous = (ratios, fractions)
            results.append(fractions)
        return results


def replace_ds_downsampling(transforms: ComposeTransforms, make_transform) -> ComposeTransforms:
    """Replaces the DownsampleSegForDSTransform of nnU-Net's transforms (if any) by make_transform(ds_scales)."""
    replaced = 0
    for i, t in enumerate(transforms.transforms):
        if isinstance(t, DownsampleSegForDSTransform):
            transforms.transforms[i] = make_transform(t.ds_scales)
            replaced += 1
    assert replaced <= 1, 'found more than one DownsampleSegForDSTransform'
    return transforms


def soft_dice_semimetric(x: torch.Tensor, target: torch.Tensor, do_bg: bool = True, batch_dice: bool = False,
                         smooth: float = 1., ddp: bool = True) -> torch.Tensor:
    """
    Negative Dice semimetric loss (module docstring) of probabilities x (b, c, ...) against soft targets (b, c, ...),
    with the reductions of MemoryEfficientSoftDiceLoss (per sample and class, or summed over the batch, and over all
    ranks under DDP); mean over classes (and samples).
    """
    axes = tuple(range(2, x.ndim))
    x = x.float()
    target = target.float()
    if not do_bg:
        x, target = x[:, 1:], target[:, 1:]
    sum_pred = x.sum(axes)
    sum_gt = target.sum(axes)
    abs_diff = (x - target).abs().sum(axes)
    if batch_dice:
        sum_pred, sum_gt, abs_diff = sum_pred.sum(0), sum_gt.sum(0), abs_diff.sum(0)
        if ddp:
            sum_pred, sum_gt, abs_diff = global_sum(sum_pred), global_sum(sum_gt), global_sum(abs_diff)
    dc = (sum_pred + sum_gt - abs_diff + smooth) / (sum_pred + sum_gt + smooth).clamp_min(1e-8)
    return -dc.mean()


class SoftTargetDCandCE(nn.Module):
    """
    nnU-Net's DC_and_CE_loss for label-map targets (b, 1, ...); for class-fraction targets (b, num_classes, ...) cross
    entropy against the fractions on all voxels, and the Dice either of the wrapped loss on the pure voxels only
    (dice_mode 'pure') or the Dice semimetric against the fractions on all voxels (dice_mode 'soft').
    """
    def __init__(self, dc_and_ce: nn.Module, dice_mode: str = 'pure'):
        super().__init__()
        if dice_mode not in ('pure', 'soft'):
            raise ValueError(f"dice_mode must be 'pure' or 'soft', got {dice_mode!r}")
        self.dc_and_ce = dc_and_ce
        self.dice_mode = dice_mode

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.shape[1] == 1:
            return self.dc_and_ce(net_output, target)
        weight_ce, weight_dice = self.dc_and_ce.weight_ce, self.dc_and_ce.weight_dice
        target = target.float()
        result = 0
        if weight_ce != 0:
            log_probs = torch.log_softmax(net_output.float(), dim=1)
            ce = -(target * log_probs).sum(1).mean()
            result = result + weight_ce * ce
        if weight_dice != 0 and self.dice_mode == 'soft':
            dc_loss = self.dc_and_ce.dc
            probs = dc_loss.apply_nonlin(net_output) if dc_loss.apply_nonlin is not None else net_output
            dc = soft_dice_semimetric(probs, target, do_bg=dc_loss.do_bg, batch_dice=dc_loss.batch_dice,
                                      smooth=dc_loss.smooth, ddp=dc_loss.ddp)
            result = result + weight_dice * dc
        elif weight_dice != 0:
            max_fraction, hard = target.max(dim=1, keepdim=True)
            # a pure block has one class with fraction 1 (exact: the fractions are sums of 1 / block size)
            pure = max_fraction >= 1 - 1e-6
            dc = self.dc_and_ce.dc(net_output, hard, loss_mask=pure)
            result = result + weight_dice * dc
        return result


class SoftDeepSupervisionMixin:
    """Deep supervision with class fractions (module docstring). Mix in first. soft_ds_dice: 'pure' (Dice on the pure
    voxels only) or 'soft' (Dice semimetric against the fractions on all voxels)."""
    soft_ds_dice = 'pure'

    def _check_soft_deep_supervision(self):
        if self.label_manager.has_regions:
            raise RuntimeError(f'{self.__class__.__name__}: soft deep supervision is only implemented for label '
                               f'(softmax) training, not for regions')
        if self.label_manager.has_ignore_label:
            raise RuntimeError(f'{self.__class__.__name__}: soft deep supervision does not support ignore labels')

    def _soft_ds_transform(self, ds_scales):
        return SoftDownsampleSegForDSTransform(ds_scales, self.label_manager.num_segmentation_heads)

    def get_training_transforms(self, *args, **kwargs):
        # a staticmethod in nnUNetTrainer, called as self.get_training_transforms(...)
        self._check_soft_deep_supervision()
        return replace_ds_downsampling(super().get_training_transforms(*args, **kwargs), self._soft_ds_transform)

    def get_validation_transforms(self, *args, **kwargs):
        self._check_soft_deep_supervision()
        return replace_ds_downsampling(super().get_validation_transforms(*args, **kwargs), self._soft_ds_transform)

    def _build_loss(self):
        self._check_soft_deep_supervision()
        dc_and_ce_class = self.dc_and_ce_class
        set_on_instance = 'dc_and_ce_class' in self.__dict__

        def soft_target_dc_and_ce(*args, **kwargs):
            return SoftTargetDCandCE(dc_and_ce_class(*args, **kwargs), dice_mode=self.soft_ds_dice)

        # nnUNetTrainer._build_loss builds its loss with self.dc_and_ce_class (then compiles it and wraps it for deep
        # supervision): hand it the wrapped loss only for that
        self.dc_and_ce_class = soft_target_dc_and_ce
        try:
            return super()._build_loss()
        finally:
            if set_on_instance:
                self.dc_and_ce_class = dc_and_ce_class
            else:
                del self.dc_and_ce_class  # back to the class attribute


class nnUNetTrainer_SoftDeepSupervision(_StageNormLogMixin, SoftDeepSupervisionMixin, nnUNetTrainer):
    """
    nnUNetTrainer with deep supervision on class fractions (module docstring). Logs the conv weight RMS and max |w| of
    every stage to stage_weight_norms.jsonl after every epoch (_StageNormLogMixin), as the PGPS versions do.
    """


class SoftDiceMixin:
    """Soft deep supervision with the Dice semimetric on all voxels (module docstring). Mix in before
    SoftDeepSupervisionMixin."""
    soft_ds_dice = 'soft'


class nnUNetTrainer_SoftDeepSupervision_SoftDice(SoftDiceMixin, nnUNetTrainer_SoftDeepSupervision):
    """nnUNetTrainer_SoftDeepSupervision with the Dice semimetric against the class fractions on all voxels."""
