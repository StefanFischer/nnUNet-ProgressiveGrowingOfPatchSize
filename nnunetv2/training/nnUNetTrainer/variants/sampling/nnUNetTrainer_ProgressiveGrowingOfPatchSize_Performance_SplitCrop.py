"""
############################## PGPS-curricula comment ##############################
PGPS (Performance) with split-crop batch creation, the default of the journal article's release
(https://github.com/StefanFischer/nnUNet-ProgressiveGrowingOfPatchSize/releases/tag/v2.6.2).

A batch of B patches (batch size of the current PGPS stage) is cut from only original_batch_size patients (the plans'
batch size, 2 by default), k = ceil(B / original_batch_size) consecutive patches per patient (sample j belongs to
patient j // k; the last patient gets the remainder). Patients alternate between exclusively foreground and exclusively
random patches, starting with foreground: with the default batch size of 2, one patient gives only foreground crops and
the other only random crops. Starting with foreground means that an uneven batch size gives one more foreground than
random crop (e.g. B = 5: 3 foreground, 2 random). The release started with random instead (B = 5: 3 random,
2 foreground); the _Original trainers do that. The _Balanced trainers alternate from batch to batch (3 + 2 foreground
+ random, then 2 + 3, ...), which keeps the foreground share at 50% on average at every stage. Every patient is loaded once per batch, which also keeps dataloading cheap for the
large batches of the early stages.

  * at the final stage (B = original_batch_size, k = 1) this is nnU-Net's batch: one foreground and one random patch
    from two patients (oversample_foreground_percent = 0.5)
  * the foreground share is fixed by the alternation (half of the patients); oversample_foreground_percent and
    probabilistic oversampling are not used for training batches, as in the release
  * validation uses nnU-Net's dataloader at the final patch size and batch size: one random and one foreground patch
    from two patients, i.e. the same as split-crop with k = 1

Unlike the release, the patches are placed by master's nnUNetDataLoader.get_bbox (lazy foreground locations, foreground
patches clamped to the random range, min_patch_range), the same as in all other trainers of this branch, so that this
trainer differs from nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance (single-crop: one patient per patch) only
in the batch creation.
"""
from math import ceil

import numpy as np
import torch

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS import \
    _nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling


class _ReuseConsecutiveCase:
    """
    Dataset proxy for one batch: load_case of the same identifier twice in a row returns the case loaded before
    instead of opening (or, for .npz, decompressing) it again. Everything else goes to the dataset.
    """
    def __init__(self, dataset):
        self._dataset = dataset
        self._identifier = None
        self._case = None

    def load_case(self, identifier):
        if identifier != self._identifier:
            self._case = self._dataset.load_case(identifier)
            self._identifier = identifier
        return self._case

    def __getattr__(self, name):
        return getattr(self._dataset, name)


class nnUNetDataLoaderSplitCrop(nnUNetDataLoader):
    """
    nnUNetDataLoader with split-crop batches (module docstring): ceil(batch_size / crops_per_volume) patients with
    crops_per_volume = ceil(batch_size / original_batch_size) consecutive patches each, patients alternating between
    only foreground and only random patches. The first patient (and every second one after it) gets foreground
    patches, or random patches with first_patient_fg=False (the release's order).

    balance_uneven=True alternates which kind the first patient gets from batch to batch: the first_patient_fg kind in
    the 1st, 3rd, ... batch, the other in the 2nd, 4th, ... An uneven batch (e.g. B = 5) then has 3 foreground + 2
    random patches and the next one 2 + 3, so the foreground share is 50% on average at every stage, as at the final stage (B = 2). A batch
    that is already balanced keeps its counts; only the roles of its patients swap. Every worker of the multithreaded
    augmenter has its own copy of the loader, so the alternation is per worker, offset by thread_id so that neighbouring
    workers start with opposite kinds.
    """
    def __init__(self, *args, original_batch_size: int = 2, balance_uneven: bool = False,
                 first_patient_fg: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        if original_batch_size < 1:
            raise ValueError(f'original_batch_size must be >= 1, got {original_batch_size}')
        self.original_batch_size = original_batch_size
        self.crops_per_volume = ceil(self.batch_size / original_batch_size)
        self.balance_uneven = balance_uneven
        self.first_patient_fg = first_patient_fg
        self._first_patient_fg = first_patient_fg
        self._num_batches_generated = 0
        # the patient decides, not the position in the batch: replaces nnU-Net's (probabilistic) oversampling
        self.get_do_oversample = self._split_crop_force_fg

    def _split_crop_force_fg(self, sample_idx: int) -> bool:
        return ((sample_idx // self.crops_per_volume) % 2 == 0) == self._first_patient_fg

    def get_indices(self):
        # one case per patient (drawn as nnU-Net draws cases), repeated for each of its patches
        n_patients = ceil(self.batch_size / self.crops_per_volume)
        cases = np.random.choice(self.indices, n_patients, replace=True, p=self.sampling_probabilities)
        return [cases[j // self.crops_per_volume] for j in range(self.batch_size)]

    def generate_train_batch(self):
        if self.balance_uneven:
            self._first_patient_fg = self.first_patient_fg == ((self._num_batches_generated + self.thread_id) % 2 == 0)
            self._num_batches_generated += 1
        dataset = self._data
        self._data = _ReuseConsecutiveCase(dataset)
        try:
            return super().generate_train_batch()
        finally:
            self._data = dataset


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop(
        _nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling):
    """PGPS (Performance) with split-crop batch creation as in the journal article (module docstring)."""
    # see nnUNetDataLoaderSplitCrop; True in the _Balanced trainers
    split_crop_balance_uneven = False
    # True: the first patient of a batch gives foreground patches. False: random first, as in the release (_Original)
    split_crop_first_patient_fg = True

    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        return nnUNetDataLoaderSplitCrop(dataset_tr, self.batch_size,
                                         initial_patch_size,
                                         self.configuration_manager.patch_size,
                                         self.label_manager,
                                         oversample_foreground_percent=self.oversample_foreground_percent,
                                         sampling_probabilities=None, pad_sides=None, transforms=transforms,
                                         probabilistic_oversampling=self.probabilistic_oversampling,
                                         original_batch_size=self.original_batch_size,
                                         balance_uneven=self.split_crop_balance_uneven,
                                         first_patient_fg=self.split_crop_first_patient_fg)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Short debug run, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Short debug run, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 1


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Balanced(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """
    Split-crop with a 50% foreground share at every stage: an uneven batch alternates from batch to batch between one
    more foreground and one more random patch, starting with foreground (balance_uneven of nnUNetDataLoaderSplitCrop).
    Plain split-crop always gives the extra patch to the first patient, which is the foreground one.
    """
    split_crop_balance_uneven = True


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Balanced_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    split_crop_balance_uneven = True


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Balanced_10Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    split_crop_balance_uneven = True


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Original(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """
    Split-crop in the order of the journal article's release: the first patient of a batch gives random patches, so an
    uneven batch has one more random than foreground patch (B = 5: 3 random + 2 foreground). The final stage (B = 2)
    is the same as plain split-crop: one random and one foreground patch.
    """
    split_crop_first_patient_fg = False


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Original_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    split_crop_first_patient_fg = False


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Original_10Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    split_crop_first_patient_fg = False

"""
Split-crop with a manually defined first patch size (start_patch_size of
nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance): the curriculum skips the smaller stages and grows from
start_patch_size in the usual minimal steps up to the plans' patch size. start_patch_size must be a multiple of the
minimal patch size (2 ** num_pool per axis) and at most the plans' patch size, else training stops with a ValueError.
Made for BTCV (Dataset011: patch size 48 x 192 x 192, minimal patch and step 8 x 32 x 32); stages and first batch:

    start            stages  epochs/stage  first batch (split-crop)
    8 x 32 x 32      16      62            432 = 2 patients x 216   (SplitCrop, minimal patch size)
    16 x 64 x 64     13      76            54 = 2 x 27
    24 x 96 x 96     10      100           16 = 2 x 8
    32 x 128 x 128   7       142           6 = 2 x 3

For another start size, subclass nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop and set
start_patch_size.
"""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start16x64x64(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    start_patch_size = (16, 64, 64)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start16x64x64_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    start_patch_size = (16, 64, 64)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start16x64x64_10Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start16x64x64):
    """10 % of the training iterations (25 per epoch, 1000 epochs, same curriculum), as
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent"""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 1


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start24x96x96(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    start_patch_size = (24, 96, 96)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start24x96x96_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    start_patch_size = (24, 96, 96)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start32x128x128(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    start_patch_size = (32, 128, 128)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start32x128x128_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    start_patch_size = (32, 128, 128)

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_MedianComponentPS_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    start_patch_size = (16, 128, 128)


class _AdamMixin:
    """
    nnU-Net's Adam recipe (nnUNetTrainerAdam1en3: AdamW with amsgrad, weight decay 3e-5, initial lr 1e-3, PolyLR)
    instead of SGD with momentum 0.99 and lr 1e-2. Mix in first.
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # after super().__init__(): the PGPS trainers set initial_lr = 1e-2 there, which is an SGD learning rate
        self.initial_lr = 1e-3

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.initial_lr, weight_decay=self.weight_decay,
                                      amsgrad=True)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Adam(
        _AdamMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Split-crop PGPS (Performance) trained with AdamW (amsgrad, lr 1e-3) instead of SGD."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Adam_1Percent(
        _AdamMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Adam."""

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Adam_10Percent(
        _AdamMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Adam."""



from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainer_GroupNorm import GroupNormMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_GroupNorm(
        GroupNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """
    Split-crop PGPS (Performance) with GroupNorm instead of InstanceNorm (nnUNetTrainer_GroupNorm.py): at the smallest
    patch sizes the bottleneck is 1 x 1 x 1, where InstanceNorm passes no gradient to the convs before it.
    Baseline: nnUNetTrainer_GroupNorm.
    """


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_GroupNorm_1Percent(
        GroupNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_GroupNorm."""


from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainer_LayerNorm import LayerNormMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_LayerNorm(
        LayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """
    Split-crop PGPS (Performance) with LayerNorm over the channels of every voxel instead of InstanceNorm
    (nnUNetTrainer_LayerNorm.py): independent of the patch size, so the 1 x 1 x 1 bottleneck of the smallest patches
    is normalized like any other and the norm is the same in every stage. Baseline: nnUNetTrainer_LayerNorm.
    """


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_LayerNorm_1Percent(
        LayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_LayerNorm."""



from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainer_LayerNorm import FullLayerNormMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_FullLayerNorm(
        FullLayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """
    Split-crop PGPS (Performance) with full LayerNorm (over channels and voxels of each sample) instead of
    InstanceNorm (nnUNetTrainer_LayerNorm.py): the 1 x 1 x 1 bottleneck of the smallest patches still has C values per
    statistic. Baseline: nnUNetTrainer_FullLayerNorm.
    """


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_FullLayerNorm_1Percent(
        FullLayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_FullLayerNorm."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_FullLayerNorm_10Percent(
        FullLayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    """10 % run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_FullLayerNorm."""



from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainer_GroupNorm import \
    BottleneckGroupNormMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_BottleneckGroupNorm(
        BottleneckGroupNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """
    Split-crop PGPS (Performance) with InstanceNorm in every stage but the bottleneck, which gets GroupNorm
    (nnUNetTrainer_GroupNorm.py): at the smallest patch sizes the bottleneck is 1 x 1 x 1, where InstanceNorm maps
    every channel to its bias and passes no gradient to the convs before it; GroupNorm normalizes over the channels
    of a group and keeps both. Baseline: nnUNetTrainer_BottleneckGroupNorm.
    """


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_BottleneckGroupNorm_1Percent(
        BottleneckGroupNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_BottleneckGroupNorm."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_BottleneckGroupNorm_10Percent(
        BottleneckGroupNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    """10 % of the iterations of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_BottleneckGroupNorm."""
