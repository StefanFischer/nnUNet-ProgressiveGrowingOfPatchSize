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

_FGJitter trainers: foreground patches additionally jittered (before the clamp). Centred on its foreground voxel, a
foreground patch always shows the foreground in its centre, while sliding-window prediction (step size 0.5) sees every
voxel anywhere within +-25 % of a tile's centre, weighted by the Gaussian importance map (sigma = 1/8 of the tile). The
centre is therefore shifted along each axis by an integer offset of at most 25 % of the final patch size (the patch the
network is trained on after the augmentation crop: the current stage's patch in PGPS, the plans' patch in CPS), drawn
with the same Gaussian weights as compute_gaussian (sigma = final patch size / 8, so the cut-off at 25 % is 2 sigma; no
offset is most likely). Before the rotation and scaling of the augmentation the foreground voxel therefore stays inside
the central half of the final patch. Random patches are not jittered; a case without any foreground, where nnU-Net falls
back to a random patch even when foreground is forced, is jittered too (then clamped), which changes nothing that
matters.
"""
from functools import lru_cache

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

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


@lru_cache(maxsize=None)
def fg_jitter_distribution(final_patch_size_1d: int, max_fraction: float = 0.25, sigma_scale: float = 1. / 8):
    """
    Integer offsets in [-floor(max_fraction * size), floor(max_fraction * size)] and their probabilities, proportional
    to the 1d profile of the sliding-window Gaussian (nnunetv2.inference.sliding_window_prediction.compute_gaussian,
    sigma = size * sigma_scale) at that distance from the tile centre.
    """
    size = int(final_patch_size_1d)
    max_offset = int(np.floor(max_fraction * size))
    offsets = np.arange(-max_offset, max_offset + 1)
    sigma = size * sigma_scale
    if max_offset == 0 or sigma <= 1e-15:
        return np.zeros(1, dtype=int), np.ones(1)
    # the same response compute_gaussian builds its map from; symmetric, so the side of the even-size centre is irrelevant
    delta = np.zeros(size)
    delta[size // 2] = 1
    response = gaussian_filter1d(delta, sigma, order=0, mode='constant', cval=0)
    weights = response[size // 2 + offsets]
    return offsets, weights / weights.sum()


def draw_fg_jitter(final_patch_size, max_fraction: float = 0.25):
    """One offset per axis, independently (the Gaussian map is the product of its 1d profiles)."""
    out = []
    for size in final_patch_size:
        offsets, p = fg_jitter_distribution(int(size), max_fraction)
        out.append(int(np.random.choice(offsets, p=p)) if len(offsets) > 1 else 0)
    return out


class _FGJitterLoaderMixin(object):
    """Loader mixin: foreground patches shifted by draw_fg_jitter (module docstring). Put it after the clamp mixin, so
    that the jittered patch is clamped."""
    fg_jitter_max_fraction = 0.25

    def get_bbox(self, identifier, data_shape, force_fg, overwrite_class=None, verbose=False):
        bbox_lbs, _ = super().get_bbox(identifier, data_shape, force_fg, overwrite_class, verbose)
        # the same condition under which nnUNetDataLoader.get_bbox centres the patch on a foreground voxel
        if force_fg or self.has_ignore:
            # final_patch_size has a leading 1 for 2d data, which never gets an offset
            jitter = draw_fg_jitter(self.final_patch_size[-len(data_shape):], self.fg_jitter_max_fraction)
            bbox_lbs = [int(bbox_lbs[d] + jitter[d]) for d in range(len(data_shape))]
        return bbox_lbs, [bbox_lbs[d] + self.patch_size[d] for d in range(len(data_shape))]


class nnUNetDataLoaderClampFGJitter(_ClampFGBBoxLoaderMixin, _FGJitterLoaderMixin, nnUNetDataLoader):
    pass


class nnUNetDataLoaderSplitCropClampFGJitter(_ClampFGBBoxLoaderMixin, _FGJitterLoaderMixin, nnUNetDataLoaderSplitCrop):
    pass


_CLAMPED_JITTER_LOADER = {
    nnUNetDataLoader: nnUNetDataLoaderClampFGJitter,
    nnUNetDataLoaderSplitCrop: nnUNetDataLoaderSplitCropClampFGJitter,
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
    _clamped_loader_map = _CLAMPED_LOADER

    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        dl = super()._get_train_dataloader(dataset_tr, initial_patch_size, transforms)
        if type(dl) not in self._clamped_loader_map:
            raise NotImplementedError(f'{type(self).__name__} has no clamped version of {type(dl).__name__}')
        # same attributes, only get_bbox differs
        dl.__class__ = self._clamped_loader_map[type(dl)]
        return dl


class _FGJitterMixin(object):
    """Trainer mixin, before _ClampFGBBoxMixin: foreground patches jittered, then clamped (module docstring)."""
    _clamped_loader_map = _CLAMPED_JITTER_LOADER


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


# combined with the bottleneck strategy: no standardization at 1 x 1 x 1 and no weight decay on the gates
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_NoStandardize1x1x1 import \
    _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin, _StageNormLogMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_NoStandardize1x1x1_NoWDGates(
        _ClampFGBBoxMixin, _TrainDataloaderHookMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency with clamped foreground patches, no standardization at 1 x 1 x 1 and no weight decay on the gates
    (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent(
        _ClampFGBBoxMixin, _TrainDataloaderHookMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin,
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    """As above, as a 1 % run with the full-run weight decay proxy."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_NoStandardize1x1x1_NoWDGates(
        _ClampFGBBoxMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Split-crop PGPS (Performance, foreground patient first) with clamped foreground patches, no standardization at
    1 x 1 x 1 and no weight decay on the gates (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent(
        _ClampFGBBoxMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """As above, as a 1 % run with the full-run weight decay proxy."""


# foreground patches jittered around their foreground voxel, then clamped (module docstring)
class nnUNetTrainer_ClampFGBBox_FGJitter(_FGJitterMixin, nnUNetTrainer_ClampFGBBox):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_FGJitter(
        _FGJitterMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_FGJitter_1Percent(
        _FGJitterMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ClampFGBBox_FGJitter(
        _FGJitterMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ClampFGBBox):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_FGJitter(
        _FGJitterMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_FGJitter_1Percent(
        _FGJitterMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_FGJitter_NoStandardize1x1x1_NoWDGates(
        _FGJitterMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_NoStandardize1x1x1_NoWDGates):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_FGJitter_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent(
        _FGJitterMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_ClampFGBBox_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_FGJitter_NoStandardize1x1x1_NoWDGates(
        _FGJitterMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_NoStandardize1x1x1_NoWDGates):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_FGJitter_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent(
        _FGJitterMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_ClampFGBBox_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent):
    pass
