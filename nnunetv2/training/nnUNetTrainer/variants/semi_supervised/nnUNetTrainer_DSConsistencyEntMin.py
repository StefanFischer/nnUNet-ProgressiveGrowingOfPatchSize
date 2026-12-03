"""
Semi-supervised nnU-Net: entropy minimization on voxels whose predictions are consistent across the deep supervision
outputs.

Data: put unlabeled images into nnUNet_raw/DatasetXXX/imagesTrUnlabeled (same naming as imagesTr). Planning adds an
ignore label to the preprocessed dataset.json, preprocessing stores unlabeled cases with all-ignore segmentations and
lists them in nnUNet_preprocessed/DatasetXXX/unlabeled_cases.json. See
nnunetv2/dataset_conversion/create_semi_supervised_dataset.py to create such a dataset from an MSD task.

Training batch: even positions = labeled case with foreground patch, odd positions = random case from
labeled + unlabeled union with random patch location.

Loss: L = L_sup(DC+CE, deep supervision, ignore label masked) + lambda(t) * L_ent
  L_ent = mean normalized softmax entropy of the full resolution output over "stable" voxels, where stable means the
  argmax predictions of the first `consistency_num_scales` deep supervision outputs agree (nearest neighbor upsampling).
  lambda(t) uses a sigmoid ramp-up: lambda_max * exp(-5 (1 - t)^2) over the first ent_rampup_fraction of training.
"""
from typing import List

import numpy as np
import torch
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from torch import autocast
from torch import distributed as dist

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.data_loader_semi_supervised import nnUNetDataLoaderSemiSupervised
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.loss.ds_consistency_entropy import ds_consistency_entropy_loss, \
    compute_ds_stability_mask, masked_entropy
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context


class nnUNetTrainer_DSConsistencyEntMin(nnUNetTrainer):
    STAT_KEYS = ('n_vox', 'n_stable', 'n_unl', 'n_unl_stable',
                 'n_lab_stable', 'n_lab_stable_correct', 'n_lab_unstable', 'n_lab_unstable_correct')

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        ### semi-supervised hyperparameters
        self.lambda_ent_max = 1.0
        self.ent_rampup_fraction = 0.1  # fraction of num_epochs over which lambda ramps up (sigmoid)
        # number of deep supervision outputs (highest resolution first) that must agree. None = all but the lowest
        self.consistency_num_scales = None
        self.normalize_entropy = True  # entropy / log(C)
        self.ent_on_labeled_voxels = True  # False: entropy only on voxels with ignore label (= unlabeled)
        self.p_unlabeled = None  # odd batch positions: P(unlabeled). None = uniform over labeled + unlabeled union

        self.current_lambda_ent = 0.
        self.extra_log_keys = ('train_sup_losses', 'train_ent_losses', 'lambda_ent', 'stable_fraction',
                               'stable_fraction_unlabeled', 'acc_stable_labeled', 'acc_unstable_labeled')

    # ------------------------------------------------------------------------------------------------ setup
    def initialize(self):
        super().initialize()
        assert not self.label_manager.has_regions, f'{self.__class__.__name__} does not support region-based training'
        assert self.label_manager.has_ignore_label, 'expected an ignore label in dataset.json (added automatically ' \
                                                    'during planning if imagesTrUnlabeled exists)'
        assert self.enable_deep_supervision, 'deep supervision is required for the consistency criterion'
        assert not self.is_cascaded, 'cascade is not supported'
        num_outputs = len(self._get_deep_supervision_scales())
        if self.consistency_num_scales is None:
            self.consistency_num_scales = num_outputs - 1
        assert 2 <= self.consistency_num_scales <= num_outputs, \
            f'consistency_num_scales must be in [2, {num_outputs}], got {self.consistency_num_scales}'
        self.print_to_log_file(f'Semi-supervised DS consistency entropy minimization: lambda_max={self.lambda_ent_max}, '
                               f'rampup_fraction={self.ent_rampup_fraction}, consistency over the first '
                               f'{self.consistency_num_scales}/{num_outputs} DS outputs, '
                               f'normalize_entropy={self.normalize_entropy}, '
                               f'ent_on_labeled_voxels={self.ent_on_labeled_voxels}, p_unlabeled={self.p_unlabeled}')

    def do_split(self):
        tr_keys, val_keys = super().do_split()  # labeled cases only
        unlabeled = self.get_unlabeled_identifiers()
        if len(unlabeled) == 0:
            self.print_to_log_file('WARNING: no unlabeled cases found (unlabeled_cases.json). Training uses only '
                                   'labeled data, entropy minimization is applied to the labeled patches.')
        self.print_to_log_file(f'Semi-supervised split: {len(tr_keys)} labeled + {len(unlabeled)} unlabeled training '
                               f'cases, {len(val_keys)} labeled validation cases')
        return list(tr_keys) + list(unlabeled), val_keys

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        deep_supervision_scales = self._get_deep_supervision_scales()
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=None, ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(deep_supervision_scales, is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=None, ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        unlabeled = set(self.get_unlabeled_identifiers())
        labeled_ids = [i for i in dataset_tr.identifiers if i not in unlabeled]
        unlabeled_ids = [i for i in dataset_tr.identifiers if i in unlabeled]

        dl_tr = nnUNetDataLoaderSemiSupervised(dataset_tr, self.batch_size, initial_patch_size,
                                               self.configuration_manager.patch_size, self.label_manager,
                                               labeled_identifiers=labeled_ids, unlabeled_identifiers=unlabeled_ids,
                                               p_unlabeled=self.p_unlabeled, transforms=tr_transforms)
        dl_val = nnUNetDataLoader(dataset_val, self.batch_size, self.configuration_manager.patch_size,
                                  self.configuration_manager.patch_size, self.label_manager,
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
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val, transform=None,
                                                      num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda', wait_time=0.002)
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val

    # ------------------------------------------------------------------------------------------------ schedule
    def get_lambda_ent(self, epoch: int) -> float:
        rampup_epochs = max(1, int(round(self.ent_rampup_fraction * self.num_epochs)))
        t = float(np.clip(epoch / rampup_epochs, 0., 1.))
        return float(self.lambda_ent_max * np.exp(-5. * (1. - t) ** 2))

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.current_lambda_ent = self.get_lambda_ent(self.current_epoch)

    # ------------------------------------------------------------------------------------------------ training
    def train_step(self, batch: dict) -> dict:
        data = batch['data'].to(self.device, non_blocking=True)
        target = [i.to(self.device, non_blocking=True) for i in batch['target']]

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            l_sup = self.loss(output, target)
            # entropy is computed in float32 inside ds_consistency_entropy_loss
            if self.ent_on_labeled_voxels:
                l_ent, stable, pred = ds_consistency_entropy_loss(output, self.consistency_num_scales,
                                                                  self.normalize_entropy)
            else:
                stable, pred = compute_ds_stability_mask(output, self.consistency_num_scales)
                stable_for_loss = stable & (target[0][:, 0] == self.label_manager.ignore_label)
                l_ent = masked_entropy(output[0], stable_for_loss, self.normalize_entropy)
            l = l_sup + self.current_lambda_ent * l_ent

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        with torch.no_grad():
            t = target[0][:, 0]
            unl = t == self.label_manager.ignore_label
            lab = ~unl
            correct = pred == t
            stats = {
                'n_vox': stable.numel(),
                'n_stable': stable.sum(),
                'n_unl': unl.sum(),
                'n_unl_stable': (stable & unl).sum(),
                'n_lab_stable': (stable & lab).sum(),
                'n_lab_stable_correct': (stable & lab & correct).sum(),
                'n_lab_unstable': (~stable & lab).sum(),
                'n_lab_unstable_correct': (~stable & lab & correct).sum(),
            }
            stats = {k: float(v) for k, v in stats.items()}

        return {'loss': l.detach().cpu().numpy(), 'loss_sup': l_sup.detach().cpu().numpy(),
                'loss_ent': l_ent.detach().cpu().numpy(), **stats}

    def _log_extra(self, key: str, value):
        logs = self.logger.my_fantastic_logging
        if key not in logs:
            # e.g. continuing from a checkpoint that was created without these keys
            logs[key] = [np.nan] * self.current_epoch
        self.logger.log(key, value, self.current_epoch)

    def on_train_epoch_end(self, train_outputs: List[dict]):
        super().on_train_epoch_end(train_outputs)
        sup = np.mean([o['loss_sup'] for o in train_outputs])
        ent = np.mean([o['loss_ent'] for o in train_outputs])
        sums = np.array([sum(o[k] for o in train_outputs) for k in self.STAT_KEYS], dtype=np.float64)
        if self.is_ddp:
            world_size = dist.get_world_size()
            gathered = [None] * world_size
            dist.all_gather_object(gathered, (sup, ent, sums))
            sup = np.mean([g[0] for g in gathered])
            ent = np.mean([g[1] for g in gathered])
            sums = np.sum([g[2] for g in gathered], axis=0)
        s = dict(zip(self.STAT_KEYS, sums))
        div = lambda a, b: a / b if b > 0 else np.nan
        self._log_extra('train_sup_losses', sup)
        self._log_extra('train_ent_losses', ent)
        self._log_extra('lambda_ent', self.current_lambda_ent)
        self._log_extra('stable_fraction', div(s['n_stable'], s['n_vox']))
        self._log_extra('stable_fraction_unlabeled', div(s['n_unl_stable'], s['n_unl']))
        self._log_extra('acc_stable_labeled', div(s['n_lab_stable_correct'], s['n_lab_stable']))
        self._log_extra('acc_unstable_labeled', div(s['n_lab_unstable_correct'], s['n_lab_unstable']))

    def on_epoch_end(self):
        logs = self.logger.my_fantastic_logging
        r = lambda k: np.round(logs[k][-1], decimals=4)
        self.print_to_log_file(f"lambda_ent {r('lambda_ent')}, sup_loss {r('train_sup_losses')}, "
                               f"ent_loss {r('train_ent_losses')}")
        self.print_to_log_file(f"stable fraction {r('stable_fraction')} (unlabeled voxels: "
                               f"{r('stable_fraction_unlabeled')}), acc on labeled voxels: stable "
                               f"{r('acc_stable_labeled')} / unstable {r('acc_unstable_labeled')}")
        super().on_epoch_end()


class nnUNetTrainer_DSConsistencyAllEntMin(nnUNetTrainer_DSConsistencyEntMin):
    """
    Stability criterion over ALL deep supervision outputs (including the lowest resolution one): a voxel is used for
    entropy minimization only if every output predicts the same class.

    nnU-Net normally gives the lowest DS output a loss weight of 0, so its segmentation layer is never trained and its
    predictions are random. Here it gets a regular weight (1 / 2^i like the other outputs, normalized) so that the
    agreement with it is meaningful.
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.consistency_num_scales = len(self._get_deep_supervision_scales())

    def _build_loss(self):
        loss = super()._build_loss()
        num_outputs = len(self._get_deep_supervision_scales())
        weights = np.array([1 / (2 ** i) for i in range(num_outputs)])
        loss.weight_factors = tuple(weights / weights.sum())
        return loss
