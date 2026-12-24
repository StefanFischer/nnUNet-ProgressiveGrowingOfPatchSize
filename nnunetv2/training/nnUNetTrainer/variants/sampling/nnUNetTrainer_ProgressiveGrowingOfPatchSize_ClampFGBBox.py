"""
Foreground patches clamped to the same bounds as random patches (_ClampFGBBox trainers).

nnUNetDataLoader.get_bbox draws the lower corner of a random patch uniformly from [lbs, ubs], so a random patch reaches
into the padding by at most half of need_to_pad on each side. A foreground patch is centred on a foreground voxel
without any bound (selected_voxel - patch_size // 2): when that voxel lies near the border of the case, up to half the
patch lies in the padding, at both borders. Foreground patches therefore contain clearly more padding than random ones
(Prostate, final patch: 22 % against 6 %), and the padding becomes associated with foreground. nnU-Net 2.6 clamped the
lower border only (max(lbs, voxel - patch_size // 2)).

Here every lower corner is clipped to [lbs, ubs], at both borders. Random patches are unchanged (they already lie in that
range). A foreground patch is shifted towards the inside of the case just far enough, so it contains no more padding
than a random patch can, and its foreground voxel stays inside the patch: the shift is at most what is needed to keep
the patch within [lbs, ubs + patch_size), which contains the voxel.
"""
import numpy as np
import torch

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop import \
    nnUNetDataLoaderSplitCrop, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS import \
    _nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling


def clamp_bbox_lbs(bbox_lbs, data_shape, patch_size, need_to_pad):
    """Clip a patch's lower corner to the range nnUNetDataLoader.get_bbox draws random patches from."""
    need_to_pad = np.array(need_to_pad).copy()
    for d in range(len(data_shape)):
        # as in get_bbox: a case smaller than the patch is padded on both sides
        if need_to_pad[d] + data_shape[d] < patch_size[d]:
            need_to_pad[d] = patch_size[d] - data_shape[d]
    lbs = [- need_to_pad[d] // 2 for d in range(len(data_shape))]
    ubs = [data_shape[d] + need_to_pad[d] // 2 + need_to_pad[d] % 2 - patch_size[d] for d in range(len(data_shape))]
    return [int(min(max(bbox_lbs[d], lbs[d]), ubs[d])) for d in range(len(data_shape))]


class _ClampFGBBoxLoaderMixin(object):
    """Loader mixin: get_bbox as in the parent loader, then the lower corner clipped to [lbs, ubs] (module docstring)."""
    def get_bbox(self, identifier, data_shape, force_fg, overwrite_class=None, verbose=False):
        bbox_lbs, _ = super().get_bbox(identifier, data_shape, force_fg, overwrite_class, verbose)
        bbox_lbs = clamp_bbox_lbs(bbox_lbs, data_shape, self.patch_size, self.need_to_pad)
        return bbox_lbs, [bbox_lbs[d] + self.patch_size[d] for d in range(len(data_shape))]


# module-level classes, so that the loaders stay picklable for the augmenter's worker processes
class nnUNetDataLoaderClampFG(_ClampFGBBoxLoaderMixin, nnUNetDataLoader):
    pass


class nnUNetDataLoaderSplitCropClampFG(_ClampFGBBoxLoaderMixin, nnUNetDataLoaderSplitCrop):
    pass


_CLAMPED_LOADER = {
    nnUNetDataLoader: nnUNetDataLoaderClampFG,
    nnUNetDataLoaderSplitCrop: nnUNetDataLoaderSplitCropClampFG,
}


class _TrainDataloaderHookMixin(object):
    """
    nnUNetTrainer.get_dataloaders with the training dataloader built by _get_train_dataloader, for trainers that do not
    have that hook yet (nnUNetTrainer, PGPS Efficiency and Performance). The default hook builds nnU-Net's loader.
    """
    get_dataloaders = _nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling.get_dataloaders

    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        return nnUNetDataLoader(dataset_tr, self.batch_size,
                                initial_patch_size,
                                self.configuration_manager.patch_size,
                                self.label_manager,
                                oversample_foreground_percent=self.oversample_foreground_percent,
                                sampling_probabilities=None, pad_sides=None, transforms=transforms,
                                probabilistic_oversampling=self.probabilistic_oversampling)


class _ClampFGBBoxMixin(object):
    """
    Trainer mixin: the training dataloader of the parent trainer, with foreground patches clamped (module docstring).
    Validation is not changed. Put it before _TrainDataloaderHookMixin or before a trainer that has
    _get_train_dataloader.
    """
    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        dl = super()._get_train_dataloader(dataset_tr, initial_patch_size, transforms)
        if type(dl) not in _CLAMPED_LOADER:
            raise NotImplementedError(f'_ClampFGBBoxMixin has no clamped version of {type(dl).__name__}')
        # same attributes, only get_bbox differs
        dl.__class__ = _CLAMPED_LOADER[type(dl)]
        return dl


class nnUNetTrainer_ClampFGBBox(_ClampFGBBoxMixin, _TrainDataloaderHookMixin, nnUNetTrainer):
    """CPS (plain nnU-Net) with foreground patches clamped at both borders."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox(
        _ClampFGBBoxMixin, _TrainDataloaderHookMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency with foreground patches clamped at both borders (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_1Percent(
        _ClampFGBBoxMixin, _TrainDataloaderHookMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ClampFGBBox(
        _ClampFGBBoxMixin, _TrainDataloaderHookMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance):
    """PGPS-Performance with foreground patches clamped at both borders (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox(
        _ClampFGBBoxMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Split-crop PGPS (Performance) with foreground patches clamped at both borders (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_1Percent(
        _ClampFGBBoxMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    pass
