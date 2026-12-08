"""
############################## PGPS-curricula comment ##############################
PGPS (Performance) with a constant ratio of patches per patient to patients in every batch, and a batch Dice per patient.

Observations this trainer builds on:
  * one-patch-per-patient batches (OTO, single-crop) work for small volumes (patch covers the volume, batch_dice=False:
    Prostate, Brain, Hippocampus) but not for large volumes (patch covers < 10 % of the volume, batch_dice=True)
  * pooling the Dice over the patches of each patient separately helps PGPS-Performance on small volumes

Hypotheses:
  * pool the Dice (batch Dice) over a set of patches when that set resembles one real patient volume
  * the ratio K / P of patches per patient to patients should stay constant over the PGPS stages, at nnU-Net's
    standard batch of 2 patients x 1 patch: K / P = 0.5 (patches_per_patient_ratio)

Batch layout: for a batch of B patches, K consecutive patches per patient and P = ceil(B / K) patients (the last
patient gets the remainder), with K chosen so that K / P is as close to r = patches_per_patient_ratio as integers allow.
With r = 0.5 the final stage (B = 2) is exactly nnU-Net's 2 x 1, and larger batches grow both: e.g. B = 18 -> 6 x 3,
B = 300 -> 25 x 12. Split-crop instead keeps P = original batch size (K / P grows from 0.5 to > 50 over the stages),
single-crop keeps K = 1 (K / P = 1 / B).

Foreground: as nnU-Net assigns it within a batch: the first round(B * (1 - oversample_foreground_percent)) samples are
random, the rest forced foreground. With K / P = 0.5 most patients are therefore random-only or foreground-only (as in
split-crop and in nnU-Net's 2 x 1 batch), and at most one patient straddles the boundary.

Loss: nnU-Net's CE and deep supervision, with the Dice pooled per patient of this layout (RatioPerPatientBatchDiceLoss).
Validation keeps the split-crop loader at the final patch size (one patch per patient), and the Dice switches to one
group per patch there, i.e. nnU-Net's per-sample Dice.
"""
from functools import partial
from math import ceil, log
from typing import Callable, Union

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    PerPatientBatchDiceLoss, nnUNetDataLoader, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA


def ratio_patches_per_patient(batch_size: int, ratio: float) -> int:
    """
    Patches per patient K for a batch of batch_size patches with K / P as close to ratio as integers allow (in log
    space), where P = ceil(batch_size / K) patients; ties go to the smaller K (more patients). Sample j belongs to
    patient j // K. The dataloader and the loss both use this, so that they agree on the patients.
    """
    if ratio <= 0:
        raise ValueError(f'ratio must be > 0, got {ratio}')
    return min(range(1, batch_size + 1), key=lambda k: abs(log(k / ceil(batch_size / k)) - log(ratio)))


def power_patches_per_patient(batch_size: int, exponent: float = 1 / 3, min_patients: int = 1) -> int:
    """
    Patches per patient K for a batch of batch_size patches with P ~ batch_size ** exponent patients, and more patches
    per patient than patients (K > P, with P = ceil(batch_size / K)): P = round(batch_size ** exponent) is reduced
    until that holds. Exponent 1 / 3 gives K ~ P ** 2, i.e. K / P ~ batch_size ** (1 / 3) grows with the batch.
    If that leaves fewer than min_patients patients, the batch is split over min(batch_size, min_patients) patients
    instead (K > P is then given up): with min_patients = 2, B = 2 is nnU-Net's 2 patients x 1 patch.
    """
    if not 0 <= exponent < 0.5:
        raise ValueError(f'exponent must be in [0, 0.5) so that K > P for large batches, got {exponent}')
    if min_patients < 1:
        raise ValueError(f'min_patients must be >= 1, got {min_patients}')
    k = batch_size
    n_patients = max(1, round(batch_size ** exponent))
    while n_patients > 1:
        k_candidate = ceil(batch_size / n_patients)
        if k_candidate > ceil(batch_size / k_candidate):
            k = k_candidate
            break
        n_patients -= 1
    if ceil(batch_size / k) < min_patients:
        k = ceil(batch_size / min(batch_size, min_patients))
    return k


def _as_patches_per_patient(layout: Union[float, Callable[[int], int]]) -> Callable[[int], int]:
    """a ratio for ratio_patches_per_patient, or a function batch size -> patches per patient"""
    if callable(layout):
        return layout
    ratio_patches_per_patient(1, layout)  # validates the ratio
    return partial(ratio_patches_per_patient, ratio=layout)


def patient_layout(batch_size: int, ratio: Union[float, Callable[[int], int]], oversample_foreground_percent: float,
                   foreground_per_patient: bool = False):
    """
    -> (patient index, forced foreground) of every sample. Patient j // K, K = ratio_patches_per_patient(batch_size,
    ratio), or K = ratio(batch_size) if ratio is a function (e.g. power_patches_per_patient). Foreground as
    in nnUNetDataLoader._oversample_last_XX_percent over the whole batch: the first
    round(batch_size * (1 - oversample_foreground_percent)) samples are random, the rest forced foreground.
    foreground_per_patient = True instead makes every patient fully random or fully foreground, alternating per patient
    (starting with random) as in split-crop.
    """
    k = _as_patches_per_patient(ratio)(batch_size)
    if foreground_per_patient:
        # whole patients, alternating as in split-crop: patient 0 random-only, patient 1 foreground-only, ...
        # (oversample_foreground_percent is then implied: 0.5 of the patients, (P // 2) / P with P odd)
        return [(j // k, (j // k) % 2 == 1) for j in range(batch_size)]
    n_random = round(batch_size * (1 - oversample_foreground_percent))
    return [(j // k, j >= n_random) for j in range(batch_size)]


class RatioPerPatientBatchDiceLoss(PerPatientBatchDiceLoss):
    """
    PerPatientBatchDiceLoss for batches laid out by ratio_patches_per_patient. one_patch_per_patient = True makes every
    sample its own patient (nnU-Net's per-sample Dice), for batches of a one-patch-per-patient loader (validation).
    """
    def __init__(self, apply_nonlin=None, batch_dice: bool = False, do_bg: bool = True, smooth: float = 1.,
                 ddp: bool = True, ratio: Union[float, Callable[[int], int]] = 0.5):
        # ratio: K / P for ratio_patches_per_patient, or a function batch size -> patches per patient
        super().__init__(apply_nonlin=apply_nonlin, batch_dice=batch_dice, do_bg=do_bg, smooth=smooth, ddp=ddp)
        self.patches_per_patient = _as_patches_per_patient(ratio)
        self.one_patch_per_patient = False

    def _groups(self, batch_size: int) -> torch.Tensor:
        if self.one_patch_per_patient:
            return torch.arange(batch_size)
        return torch.arange(batch_size) // self.patches_per_patient(batch_size)


class nnUNetDataLoaderPatientRatio(nnUNetDataLoader):
    """The PGPS dataloader with the patient layout of patient_layout instead of split-crop."""
    def __init__(self, *args, patches_per_patient_ratio: Union[float, Callable[[int], int]] = 0.5,
                 foreground_per_patient: bool = False, **kwargs):
        # patches_per_patient_ratio: K / P for ratio_patches_per_patient, or a function batch size -> patches per patient
        super().__init__(*args, **kwargs)
        self.patches_per_patient_ratio = _as_patches_per_patient(patches_per_patient_ratio)
        self.foreground_per_patient = foreground_per_patient

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        layout = patient_layout(self.batch_size, self.patches_per_patient_ratio, self.oversample_foreground_percent,
                                self.foreground_per_patient)

        keys = []
        current_patient = None
        for j, (patient, force_fg) in enumerate(layout):
            if patient != current_patient:
                # the case of patient p is the key drawn for its first slot
                key = selected_keys[j]
                data, seg, seg_prev, properties = self._data.load_case(key)
                current_patient = patient
            keys.append(key)

            shape = data.shape[1:]
            # old_crop=False: the eligible classes are looked up again for every patch. A patient's first patch can be
            # random, and get_bbox only caches the eligible classes on foreground patches, so caching could reuse the
            # previous patient's classes
            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'], old_crop=False)
            bbox = [[lb, ub] for lb, ub in zip(bbox_lbs, bbox_ubs)]

            data_all[j] = crop_and_pad_nd(data, bbox, 0)
            seg_cropped = crop_and_pad_nd(seg, bbox, -1)
            if seg_prev is not None:
                seg_cropped = np.vstack((seg_cropped, crop_and_pad_nd(seg_prev, bbox, -1)[None]))
            seg_all[j] = seg_cropped

        if self.patch_size_was_2d:
            data_all = data_all[:, :, 0]
            seg_all = seg_all[:, :, 0]

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    images = []
                    segs = []
                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                    else:
                        seg_all = torch.stack(segs)
                    del segs, images
        return {'data': data_all, 'target': seg_all, 'keys': keys}


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientRatio(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance):
    # r = patches per patient / patients in a batch (module docstring); 0.5 is nnU-Net's 2 patients x 1 patch
    patches_per_patient_ratio = 0.5
    # False: foreground over the whole batch as in nnU-Net (one patient may mix); True: alternating whole patients
    foreground_per_patient = False

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # after super().__init__(), which resets it to 0.33: half of the batch is forced foreground, as 1 of 2 in nnU-Net
        self.oversample_foreground_percent = 0.5
        self._patient_dice = None

    def _patient_layout(self) -> Union[float, Callable[[int], int]]:
        """K / P for ratio_patches_per_patient, or a picklable function batch size -> patches per patient"""
        return self.patches_per_patient_ratio

    def _patient_layout_description(self) -> str:
        return f'patches per patient / patients ~ {self.patches_per_patient_ratio}'

    def plan_batch_size(self):
        super().plan_batch_size()
        self.print_to_log_file(f'Patient layout per stage ({self._patient_layout_description()}):')
        patches_per_patient = _as_patches_per_patient(self._patient_layout())
        for patch_size, batch_size in zip(self.patch_sizes, self.batch_sizes):
            k = patches_per_patient(batch_size)
            p = ceil(batch_size / k)
            self.print_to_log_file(f'  patch size {list(patch_size)}, batch size {batch_size}: {p} patients x {k} '
                                   f'patches (last patient {batch_size - (p - 1) * k})', add_timestamp=False)

    def get_dataloaders(self):
        """nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance.get_dataloaders with the patient-ratio training
        loader; the validation loader is unchanged."""
        assert not self.probabilistic_oversampling, 'the patient layout fixes which patches are forced foreground'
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

        dl_tr = nnUNetDataLoaderPatientRatio(dataset_tr, self.batch_size, self.original_batch_size,
                                             initial_patch_size,
                                             self.configuration_manager.patch_size,
                                             self.label_manager,
                                             oversample_foreground_percent=self.oversample_foreground_percent,
                                             sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                             probabilistic_oversampling=self.probabilistic_oversampling,
                                             patches_per_patient_ratio=self._patient_layout(),
                                             foreground_per_patient=self.foreground_per_patient)
        dl_val = nnUNetDataLoader(dataset_val, self.batch_size, self.original_batch_size,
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

    def _build_loss(self):
        # the stock loss (CE, deep supervision weights, ignore label, regions), with only the Dice module replaced
        loss = super()._build_loss()
        inner = loss.loss if isinstance(loss, DeepSupervisionWrapper) else loss
        stock_dice = getattr(inner.dc, '_orig_mod', inner.dc)  # unwrap torch.compile
        self._patient_dice = RatioPerPatientBatchDiceLoss(apply_nonlin=stock_dice.apply_nonlin,
                                                          do_bg=stock_dice.do_bg, smooth=stock_dice.smooth,
                                                          ratio=self._patient_layout())
        inner.dc = torch.compile(self._patient_dice) if self._do_i_compile() else self._patient_dice
        self.print_to_log_file(f'Dice: batch Dice per patient, {self._patient_layout_description()}; per-sample Dice '
                               f'in validation. Plans batch_dice='
                               f'{self.configuration_manager.batch_dice} is not used')
        return loss

    def on_train_epoch_start(self):
        if self._patient_dice is not None:
            self._patient_dice.one_patch_per_patient = False
        super().on_train_epoch_start()

    def on_validation_epoch_start(self):
        # the validation loader takes one patch per patient
        if self._patient_dice is not None:
            self._patient_dice.one_patch_per_patient = True
        super().on_validation_epoch_start()


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientRatio_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientRatio):
    """Short debug run, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientScaling(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientRatio):
    """
    As PatientRatio, but more patches per patient (K) than patients (P), and K / P growing with the batch:
    P ~ B ** patients_exponent (power_patches_per_patient). The default exponent 1 / 3 gives K ~ P ** 2. As soon as
    that would give fewer patients than nnU-Net's batch (original_batch_size, 2), the batch is split over 2 patients,
    so that the final stage (B = 2) is nnU-Net's standard: one random and one foreground patient.

        B      300     100     37      18     10     5      3          2
        P x K  7 x 43  5 x 20  3 x 13  3 x 6  2 x 5  2 x 3  2 x (2,1)  2 x 1

    Every stage shows few patients, each as a large set of patches (closer to one real volume, as in split-crop at the
    early stages), while the number of patients still grows slowly with the batch instead of staying at 2. The final
    stage (B = 2) is nnU-Net's 2 x 1. Foreground per whole patient (foreground_per_patient): every
    patient is fully random or fully foreground, alternating as in split-crop (patient 0 random, 1 foreground, ...).
    With an odd number of patients there is one more random patient (e.g. 3 x 13: 2 random, 1 foreground patient).
    """
    patients_exponent = 1 / 3
    foreground_per_patient = True

    def _patient_layout(self):
        return partial(power_patches_per_patient, exponent=self.patients_exponent,
                       min_patients=self.original_batch_size)

    def _patient_layout_description(self) -> str:
        return (f'patients ~ batch size ** {self.patients_exponent:.3g}, patches per patient > patients, at least '
                f'{self.original_batch_size} patients')


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientScaling_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_PatientScaling):
    """Short debug run, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1
