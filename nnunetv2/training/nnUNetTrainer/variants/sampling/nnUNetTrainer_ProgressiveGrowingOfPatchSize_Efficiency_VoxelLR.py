"""
PGPS-Efficiency with a voxel-based poly learning rate (_VoxelLR trainers).

nnU-Net's poly schedule decays the learning rate with the fraction of epochs done: lr = initial_lr * (1 - e / E) ** 0.9.
PGPS-Efficiency keeps the batch size fixed while the patch grows, so the early epochs see very few voxels (BTCV: the
first 37 % of the epochs see 2 % of all training voxels, with a bottleneck of 1 voxel in x and y), and two thirds of
the voxels come in the last quarter, when the learning rate is between 0.0026 and 0.0004. The deep stages only have
something to learn from once the patches are large, and by then the learning rate has mostly decayed.

Here the same poly schedule runs on the fraction of training voxels seen before the epoch instead:

    lr = initial_lr * (1 - V(epochs before e) / V(all epochs)) ** 0.9,   V = batch_size * prod(patch_size) per epoch

The small-patch stages then train at an almost constant high learning rate, and the large-patch stages get the decay
that CPS has over its whole run. For PGPS-Performance, which keeps batch_size * prod(patch_size) about constant, this is
nnU-Net's schedule again. Curriculum, compute, architecture and weight decay are unchanged.
"""
import numpy as np

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_NoStandardize1x1x1 import \
    _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin, _DeepSupervisionLowestMixin


def pgps_stage_per_epoch(num_epochs: int, num_stages: float, num_patch_sizes: int) -> list:
    """The stage of every epoch, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency.run_training sets it."""
    epochs_per_stage = int(num_epochs / num_stages)
    stages, stage = [], 0
    for epoch in range(num_epochs):
        if epoch != 0 and epoch % epochs_per_stage == 0:
            stage = min(stage + 1, num_patch_sizes - 1)
        stages.append(stage)
    return stages


def voxel_fraction_per_epoch(stages: list, patch_sizes: list, batch_sizes: list) -> np.ndarray:
    """Fraction of all training voxels seen before each epoch (num_iterations_per_epoch is the same for all epochs)."""
    voxels = np.array([batch_sizes[s] * float(np.prod(patch_sizes[s])) for s in stages])
    seen_before = np.concatenate([[0.], np.cumsum(voxels)[:-1]])
    return seen_before / voxels.sum()


class VoxelPolyLRScheduler(PolyLRScheduler):
    """
    PolyLRScheduler whose progress is a fraction of voxels instead of epochs. progress(epoch) is provided by the
    trainer; before it is known (the scheduler is built before run_training plans the curriculum) the epoch fraction is
    used, which gives initial_lr at epoch 0 like the voxel fraction.
    """
    def __init__(self, optimizer, initial_lr: float, max_steps: int, progress, exponent: float = 0.9):
        self.progress = progress
        super().__init__(optimizer, initial_lr, max_steps, exponent)

    def step(self, current_step=None):
        if current_step is None or current_step == -1:
            current_step = self.ctr
            self.ctr += 1
        frac = self.progress(current_step)
        if frac is None:
            frac = current_step / self.max_steps
        new_lr = self.initial_lr * (1 - frac) ** self.exponent
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = new_lr
        self._last_lr = [group['lr'] for group in self.optimizer.param_groups]


class _VoxelLRMixin(object):
    """Voxel-based poly learning rate for PGPS-Efficiency (module docstring). Mix in before the trainer."""
    def configure_optimizers(self):
        optimizer, _ = super().configure_optimizers()
        self._voxel_fraction = None
        return optimizer, VoxelPolyLRScheduler(optimizer, self.initial_lr, self.num_epochs, self._voxel_lr_progress)

    def _voxel_lr_progress(self, epoch: int):
        if self._voxel_fraction is None:
            # the curriculum is planned in run_training; until then fall back to the epoch fraction
            if getattr(self, 'patch_sizes', None) is None or getattr(self, 'num_pool_per_axis', None) is None:
                return None
            # number of stages exactly as run_training computes it
            num_stages = sum(np.ceil((self.original_patch_size[d] - self.patch_sizes[0][d]) /
                                     (2 ** self.num_pool_per_axis[d])) for d in range(3)) + 1
            stages = pgps_stage_per_epoch(self.num_epochs, num_stages, len(self.patch_sizes))
            self._voxel_fraction = voxel_fraction_per_epoch(stages, self.patch_sizes, self.batch_sizes)
            starts = [0] + [e for e in range(1, self.num_epochs) if stages[e] != stages[e - 1]]
            self.print_to_log_file('Voxel-based poly learning rate. At the start of each patch size stage: ' + ', '.join(
                f'epoch {e} (stage {stages[e]}): {100 * self._voxel_fraction[e]:.1f} % of voxels seen, lr '
                f'{self.initial_lr * (1 - self._voxel_fraction[e]) ** 0.9:.5f}' for e in starts))
        return float(self._voxel_fraction[min(epoch, self.num_epochs - 1)])


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR(
        _VoxelLRMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency with the voxel-based poly learning rate (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR_1Percent(
        _VoxelLRMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR_10Percent(
        _VoxelLRMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR_NoStandardize1x1x1_NoWDGates(
        _VoxelLRMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """Voxel-based poly learning rate, no standardization at 1 x 1 x 1 and no weight decay on the gates (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR_NoStandardize1x1x1_NoWDGates_10Percent(
        _VoxelLRMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR_NoStandardize1x1x1_NoWDGates_DSLowest(
        _VoxelLRMixin, _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """As above, with deep supervision also on the lowest decoder output (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR_NoStandardize1x1x1_NoWDGates_DSLowest_10Percent(
        _VoxelLRMixin, _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass
