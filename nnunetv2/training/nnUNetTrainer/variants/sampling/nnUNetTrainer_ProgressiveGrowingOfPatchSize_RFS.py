"""
############################## PGPS-curricula comment ##############################
Progressive Growing of Patch Size + Repeat Factor Sampling (RFS)

PGPS improves the class balance *within* a sample: small patches contain proportionally more foreground. This trainer
adds balancing on the *dataset* level. Classical nnU-Net training uses a batch size of 2 with one forced-foreground
patch, so each iteration sees at most one foreground class picked on purpose and the per-class rate is dictated by
how often a class occurs in the dataset. PGPS trains with much larger batches in the early stages (many forced-fg
patches per batch), so the composition of the batch becomes something we can steer.

Repeat Factor Sampling (Gupta et al., "LVIS: A Dataset for Large Vocabulary Instance Segmentation", CVPR 2019):
    f_c = fraction of training cases that contain class c
    r_c = max(1, sqrt(t / f_c))                     class-level repeat factor, t = self.rfs_threshold
    r_i = max_{c in case i} r_c                      case-level repeat factor
Cases are drawn with probability proportional to r_i (instead of uniformly), which is the stochastic equivalent of
repeating case i r_i times per epoch. Classes present in more than a fraction t of the cases are not oversampled.

Extension for multi-class cases (self.rfs_class_weighting, on by default): RFS alone over-samples a case that
contains a rare class, but nnU-Net then centers a forced-fg patch on a class drawn *uniformly* among the classes of
that case. In a case with 12 frequent vessels and 1 rare one, only 1/13 of the extra patches would go to the rare
class. With class weighting the forced-fg class is drawn with probability proportional to r_c instead.

Class-aware sampling (nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware) is the stronger alternative: every
forced-fg patch draws a foreground class uniformly, then a case containing it uniformly, so all classes get the same
share of forced-fg patches regardless of their frequency (RFS only dampens the imbalance, by sqrt).

Only the training dataloader is affected; validation keeps uniform case sampling so that the pseudo dice still
reflects the data distribution.
"""
from collections import Counter
from math import sqrt
from typing import Dict, Hashable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.utilities.file_and_folder_operations import join, save_json

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDAOrd0 import \
    nnUNetTrainer_DASegOrd0_NoMirroring
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainer_chunkedLoss import ChunkedLossMixin
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance
from nnunetv2.training.nnUNetTrainer.variants.validation.nnUNetTrainer_streamingValidation import \
    StreamingValidationMixin
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

ClassKey = Union[int, Tuple[int, ...]]


def compute_repeat_factors(case_classes: Dict[str, Sequence[ClassKey]], threshold: float) \
        -> Tuple[Dict[str, float], Dict[ClassKey, float], Dict[ClassKey, float]]:
    """
    Repeat factors as in LVIS (Gupta et al. 2019).

    case_classes: case identifier -> foreground classes (or regions) present in that case
    threshold: t. Classes occurring in a fraction < t of the cases are oversampled.

    Returns (case_repeat_factors, class_repeat_factors, class_frequencies). Cases without foreground get r_i = 1.
    """
    if threshold <= 0:
        raise ValueError(f'The RFS threshold must be > 0, got {threshold}')
    num_cases = len(case_classes)
    if num_cases == 0:
        raise ValueError('Cannot compute repeat factors without cases')
    occurrences = Counter(c for classes in case_classes.values() for c in set(classes))
    class_frequencies = {c: occurrences[c] / num_cases for c in occurrences}
    class_repeat_factors = {c: max(1.0, sqrt(threshold / f)) for c, f in class_frequencies.items()}
    case_repeat_factors = {i: max((class_repeat_factors[c] for c in classes), default=1.0)
                           for i, classes in case_classes.items()}
    return case_repeat_factors, class_repeat_factors, class_frequencies


def foreground_class_weights(eligible_classes: Sequence[ClassKey],
                             class_repeat_factors: Optional[Dict[ClassKey, float]]) -> np.ndarray:
    """Probabilities of picking each of eligible_classes as the center of a forced-fg patch."""
    if class_repeat_factors is None:
        w = np.ones(len(eligible_classes))
    else:
        w = np.array([class_repeat_factors.get(c, 1.0) for c in eligible_classes], dtype=np.float64)
    return w / w.sum()


def expected_foreground_class_shares(case_classes: Dict[str, Sequence[ClassKey]],
                                     case_probabilities: Dict[str, float],
                                     class_repeat_factors: Optional[Dict[ClassKey, float]]) -> Dict[ClassKey, float]:
    """
    Expected fraction of forced-foreground patches centered on each class, given how cases are drawn and how the
    class is picked within a case (uniformly if class_repeat_factors is None). For logging only.
    """
    shares = Counter()
    p_with_fg = 0.
    for i, classes in case_classes.items():
        if len(classes) == 0:
            continue
        p_with_fg += case_probabilities[i]
        for c, w in zip(classes, foreground_class_weights(classes, class_repeat_factors)):
            shares[c] += case_probabilities[i] * w
    return {c: s / p_with_fg for c, s in shares.items()} if p_with_fg > 0 else {}


class nnUNetDataLoaderRFS(nnUNetDataLoader):
    """
    nnUNetDataLoader that picks the class of forced-foreground patches with probability proportional to its repeat
    factor instead of uniformly. Case-level RFS needs no change here: it is passed in as sampling_probabilities.
    """
    def __init__(self, *args, class_repeat_factors: Optional[Dict[ClassKey, float]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_repeat_factors = class_repeat_factors

    def _draw_foreground_class(self, identifier: str) -> Optional[ClassKey]:
        eligible = self._data.foreground_locations.eligible_classes(identifier)
        # same rule as nnUNetDataLoader.get_bbox: the annotated-classes key only counts if nothing else is there
        if len(eligible) > 1:
            eligible = [c for c in eligible if not (isinstance(c, tuple) and c == self.annotated_classes_key)]
        if len(eligible) == 0 or (len(eligible) == 1 and eligible[0] == self.annotated_classes_key):
            return None  # let get_bbox apply its own fallback
        p = foreground_class_weights(eligible, self.class_repeat_factors)
        return eligible[np.random.choice(len(eligible), p=p)]

    def get_bbox(self, identifier: str, data_shape: np.ndarray, force_fg: bool,
                 overwrite_class: Union[int, Tuple[int, ...]] = None, verbose: bool = False):
        if force_fg and overwrite_class is None and self.class_repeat_factors is not None:
            overwrite_class = self._draw_foreground_class(identifier)
        return super().get_bbox(identifier, data_shape, force_fg, overwrite_class, verbose)


class nnUNetDataLoaderClassAware(nnUNetDataLoader):
    """
    Class-aware sampling (Shen et al., "Relay Backpropagation for Effective Learning of Deep Convolutional Neural
    Networks", ECCV 2016) for the forced-foreground samples of a batch: each of them first draws a foreground class
    uniformly, then a case containing that class uniformly, and is centered on a voxel of that class. Every class
    therefore gets the same share of forced-fg patches, however rare it is.

    The other (random) samples of the batch draw their case uniformly as usual, so that they keep showing the
    dataset as it is.

    The batchgenerators loop is: get_indices() once per batch, then get_do_oversample(j) and get_bbox() for each
    sample j in order. Case and class depend on whether a sample is forced-fg, so get_indices decides all three for
    the whole batch, and get_do_oversample / get_bbox replay that decision.
    """
    def __init__(self, *args, cases_per_class: Dict[ClassKey, Sequence[str]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        if cases_per_class is None:
            raise ValueError('nnUNetDataLoaderClassAware needs cases_per_class')
        # classes without any case cannot be sampled
        self.cases_per_class = {c: list(ids) for c, ids in cases_per_class.items() if len(ids) > 0}
        self.cas_classes = list(self.cases_per_class.keys())
        self._decide_force_fg = self.get_do_oversample  # nnU-Net's rule (fixed fraction or probabilistic)
        self.get_do_oversample = self._replay_force_fg
        self._batch_force_fg = None
        self._batch_classes = None
        self._current_sample = None

    def get_indices(self):
        self._batch_force_fg = [bool(self._decide_force_fg(j)) for j in range(self.batch_size)]
        self._batch_classes = [None] * self.batch_size
        keys = []
        for j, force_fg in enumerate(self._batch_force_fg):
            if force_fg and len(self.cas_classes) > 0:
                c = self.cas_classes[np.random.choice(len(self.cas_classes))]
                cases = self.cases_per_class[c]
                keys.append(cases[np.random.choice(len(cases))])
                self._batch_classes[j] = c
            else:
                keys.append(self.indices[np.random.choice(len(self.indices))])
        return keys

    def _replay_force_fg(self, sample_idx: int) -> bool:
        self._current_sample = sample_idx
        return self._batch_force_fg[sample_idx]

    def get_bbox(self, identifier: str, data_shape: np.ndarray, force_fg: bool,
                 overwrite_class: Union[int, Tuple[int, ...]] = None, verbose: bool = False):
        if force_fg and overwrite_class is None and self._current_sample is not None:
            overwrite_class = self._batch_classes[self._current_sample]
        return super().get_bbox(identifier, data_shape, force_fg, overwrite_class, verbose)


class _nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling(nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance):
    """
    Shared base of the dataset-level balancing trainers below: nnUNetTrainer.get_dataloaders with the training
    dataloader built by _get_train_dataloader. Not meant to be trained by itself.
    """
    def _collect_case_classes(self, dataset) -> Dict[str, List[ClassKey]]:
        fg_locations = dataset.foreground_locations
        annotated_classes_key = self.label_manager.annotated_classes_key
        return {i: [c for c in fg_locations.eligible_classes(i) if c != annotated_classes_key]
                for i in dataset.identifiers}

    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        raise NotImplementedError

    def get_dataloaders(self):
        """
        Same as nnUNetTrainer.get_dataloaders, except that the training dataloader comes from _get_train_dataloader.
        """
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = self._get_train_dataloader(dataset_tr, initial_patch_size, tr_transforms)
        dl_val = nnUNetDataLoader(dataset_val, self.batch_size,
                                  self.configuration_manager.patch_size,
                                  self.configuration_manager.patch_size,
                                  self.label_manager,
                                  oversample_foreground_percent=self.oversample_foreground_percent,
                                  sampling_probabilities=None, pad_sides=None, transforms=val_transforms,
                                  probabilistic_oversampling=self.probabilistic_oversampling)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, None)
            mt_gen_val = SingleThreadedAugmenter(dl_val, None)
        else:
            mt_gen_train = NonDetMultiThreadedAugmenter(data_loader=dl_tr, transform=None,
                                                        num_processes=allowed_num_processes,
                                                        num_cached=max(6, allowed_num_processes // 2), seeds=None,
                                                        pin_memory=self.device.type == 'cuda', wait_time=0.002)
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS(_nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # t in r_c = max(1, sqrt(t / f_c)). LVIS uses 1e-3, but it has classes in 1 of 100k images. Medical datasets
        # have tens to hundreds of cases, so f_c >= 1 / num_cases and t must be much larger to have any effect:
        # t = 0.5 oversamples classes present in fewer than half of the training cases (f_c = 0.1 -> r_c = 2.24).
        self.rfs_threshold = 0.5
        # also weight the class of a forced-fg patch within a case by r_c (see module docstring)
        self.rfs_class_weighting = True

        # computed once from the training split in get_dataloaders, reused for every patch size stage
        self._rfs_case_sampling_probabilities = None
        self._rfs_class_repeat_factors = None

    def initialize(self):
        super().initialize()
        self.logger.update_config({"rfs": {"rfs_threshold": self.rfs_threshold,
                                           "rfs_class_weighting": self.rfs_class_weighting}})

    def _setup_repeat_factor_sampling(self, dataset_tr):
        if self._rfs_case_sampling_probabilities is not None:
            return
        case_classes = self._collect_case_classes(dataset_tr)
        case_rf, class_rf, class_freq = compute_repeat_factors(case_classes, self.rfs_threshold)

        identifiers = list(dataset_tr.identifiers)
        p = np.array([case_rf[i] for i in identifiers], dtype=np.float64)
        p /= p.sum()
        self._rfs_case_sampling_probabilities = p
        self._rfs_class_repeat_factors = class_rf if self.rfs_class_weighting else None

        # report what this does to the share of forced-fg patches per class, compared to default nnU-Net sampling
        p_uniform = {i: 1 / len(identifiers) for i in identifiers}
        p_rfs = dict(zip(identifiers, p.tolist()))
        share_default = expected_foreground_class_shares(case_classes, p_uniform, None)
        share_rfs = expected_foreground_class_shares(case_classes, p_rfs, self._rfs_class_repeat_factors)

        self.print_to_log_file('######################### Repeat Factor Sampling #########################')
        self.print_to_log_file(f'threshold t = {self.rfs_threshold}, class weighting within cases: '
                               f'{self.rfs_class_weighting}, {len(identifiers)} training cases, '
                               f'{sum(r > 1 for r in case_rf.values())} of them oversampled')
        self.print_to_log_file('class | case frequency f_c | repeat factor r_c | '
                               'share of forced-fg patches default -> RFS', add_timestamp=False)
        for c in sorted(class_freq, key=lambda k: class_freq[k]):
            self.print_to_log_file(f'{c} | {class_freq[c]:.3f} | {class_rf[c]:.2f} | '
                                   f'{share_default.get(c, 0):.3f} -> {share_rfs.get(c, 0):.3f}',
                                   add_timestamp=False)
        self.print_to_log_file('##########################################################################')

        if self.global_rank == 0 and self.output_folder is not None:
            save_json({
                'threshold': self.rfs_threshold,
                'class_weighting': self.rfs_class_weighting,
                'classes': {str(c): {'case_frequency': class_freq[c], 'repeat_factor': class_rf[c],
                                     'expected_fg_share_default': share_default.get(c, 0),
                                     'expected_fg_share_rfs': share_rfs.get(c, 0)} for c in class_freq},
                'case_repeat_factors': case_rf,
            }, join(self.output_folder, 'repeat_factor_sampling.json'), sort_keys=False)

    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        self._setup_repeat_factor_sampling(dataset_tr)
        return nnUNetDataLoaderRFS(dataset_tr, self.batch_size,
                                   initial_patch_size,
                                   self.configuration_manager.patch_size,
                                   self.label_manager,
                                   oversample_foreground_percent=self.oversample_foreground_percent,
                                   sampling_probabilities=self._rfs_case_sampling_probabilities,
                                   pad_sides=None, transforms=transforms,
                                   probabilistic_oversampling=self.probabilistic_oversampling,
                                   class_repeat_factors=self._rfs_class_repeat_factors)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS_CaseOnly(nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS):
    """Ablation: plain LVIS RFS on cases, forced-fg class still drawn uniformly within the case."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.rfs_class_weighting = False


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS_t0p1(nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS):
    """Only oversample classes present in fewer than 10% of the training cases."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.rfs_threshold = 0.1


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS_t1(nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS):
    """Oversample every class that is missing from at least one training case."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.rfs_threshold = 1.0


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware(_nnUNetTrainer_ProgressiveGrowingOfPatchSize_TrainSampling):
    """
    Class-aware sampling for the forced-foreground samples: pick a foreground class uniformly, then a training case
    containing it uniformly, then center the patch on that class (see nnUNetDataLoaderClassAware). The random
    samples of each batch are unchanged. Validation is unchanged.
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # computed once from the training split, reused for every patch size stage
        self._cas_cases_per_class = None

    def _setup_class_aware_sampling(self, dataset_tr):
        if self._cas_cases_per_class is not None:
            return
        case_classes = self._collect_case_classes(dataset_tr)
        cases_per_class = {}
        for i, classes in case_classes.items():
            for c in set(classes):
                cases_per_class.setdefault(c, []).append(i)
        self._cas_cases_per_class = cases_per_class

        identifiers = list(dataset_tr.identifiers)
        share_default = expected_foreground_class_shares(case_classes, {i: 1 / len(identifiers) for i in identifiers},
                                                         None)
        self.print_to_log_file('######################### Class-Aware Sampling #########################')
        self.print_to_log_file(f'{len(cases_per_class)} foreground classes in {len(identifiers)} training cases, '
                               f'each gets a share of {1 / max(1, len(cases_per_class)):.3f} of the forced-fg patches')
        if len(cases_per_class) == 0:
            self.print_to_log_file('WARNING: no foreground in the training cases, falling back to default sampling')
        self.print_to_log_file('class | cases containing it | share of forced-fg patches with default sampling',
                               add_timestamp=False)
        for c in sorted(cases_per_class, key=lambda k: len(cases_per_class[k])):
            self.print_to_log_file(f'{c} | {len(cases_per_class[c])} | {share_default.get(c, 0):.3f}',
                                   add_timestamp=False)
        self.print_to_log_file('########################################################################')

        if self.global_rank == 0 and self.output_folder is not None:
            save_json({str(c): {'num_cases': len(ids), 'expected_fg_share_default': share_default.get(c, 0),
                                'expected_fg_share_class_aware': 1 / len(cases_per_class)}
                       for c, ids in cases_per_class.items()},
                      join(self.output_folder, 'class_aware_sampling.json'), sort_keys=False)

    def _get_train_dataloader(self, dataset_tr, initial_patch_size, transforms) -> nnUNetDataLoader:
        self._setup_class_aware_sampling(dataset_tr)
        return nnUNetDataLoaderClassAware(dataset_tr, self.batch_size,
                                          initial_patch_size,
                                          self.configuration_manager.patch_size,
                                          self.label_manager,
                                          oversample_foreground_percent=self.oversample_foreground_percent,
                                          sampling_probabilities=None, pad_sides=None, transforms=transforms,
                                          probabilistic_oversampling=self.probabilistic_oversampling,
                                          cases_per_class=self._cas_cases_per_class)


############################## TotalSegmentator ##############################
# TotalSegmentator has separate classes for left and right structures (lungs, kidneys, ribs, vertebrae sides, ...).
# A mirrored image with unmirrored labels teaches the network to confuse them, so these variants train without mirror
# augmentation and predict without test-time mirroring, like nnUNetTrainerNoMirroring. With ~117 classes in partial
# body CTs, many classes are absent from most cases, which is where dataset-level balancing matters most.

class _NoMirroringMixin:
    """Disables mirror augmentation during training and mirroring at inference. Put it first in the bases."""
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS_NoMirroring(_NoMirroringMixin,
                                                                   nnUNetTrainer_ProgressiveGrowingOfPatchSize_RFS):
    """PGPS + repeat factor sampling for TotalSegmentator: no mirroring."""
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware_NoMirroring(
        _NoMirroringMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware):
    """PGPS + class-aware sampling for TotalSegmentator: no mirroring."""
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware_DASegOrd0_NoMirroring_SV(
        StreamingValidationMixin, ChunkedLossMixin, nnUNetTrainer_DASegOrd0_NoMirroring,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware):
    """
    PGPS + class-aware sampling with the many-class recipe of nnUNetTrainer_DASegOrd0_NoMirroring_SV
    (documentation/how-to/run-inference-streaming.md): segmentation resampled with order 0 in the spatial
    augmentation, no mirroring, batch-chunked loss, streaming final validation.
    """


from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainer_pairedBatchDice import PairedBatchDiceMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware_DASegOrd0_NoMirroring_PairedBatchDice_SV(
        PairedBatchDiceMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClassAware_DASegOrd0_NoMirroring_SV):
    """Many-class PGPS + class-aware sampling with the paired batch Dice (see the Performance variant)."""
