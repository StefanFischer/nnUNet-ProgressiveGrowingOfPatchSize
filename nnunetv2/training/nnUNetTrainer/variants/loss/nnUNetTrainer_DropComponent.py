import numpy as np
import torch
from torch import nn

from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.loss.drop_component_utils import (
    _component_drop_mask,
    _multiclass_component_drop_mask,
)


class DropComponentLoss(nn.Module):
    def __init__(self, loss: nn.Module, has_regions: bool, ignore_label: int = -1):
        super().__init__()
        self.loss = loss
        self.has_regions = has_regions
        self.ignore_label = ignore_label

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.has_regions:
            region_target = target[:, :net_output.shape[1]]
            drop = _component_drop_mask(region_target, net_output.shape[1])
            if target.shape[1] == net_output.shape[1] + 1:
                region_target = target.clone()
            else:
                region_target = torch.cat((region_target, torch.zeros_like(drop, dtype=target.dtype)), dim=1)
            region_target[:, :-1] = torch.where(drop, torch.zeros_like(region_target[:, :-1]), region_target[:, :-1])
            region_target[:, -1:] = torch.where(drop, torch.ones_like(region_target[:, -1:]), region_target[:, -1:])
            return self.loss(net_output, region_target)

        drop = _multiclass_component_drop_mask(target, net_output.shape[1] - 1)
        masked_target = target.clone()
        masked_target[drop.expand_as(masked_target)] = self.ignore_label
        return self.loss(net_output, masked_target)

class nnUNetTrainer_DropComponent(nnUNetTrainer):

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        """used for debugging plans etc"""
        super().__init__(plans, configuration, fold, dataset_json, device)

        #### hyperparameters for warmup
        self.num_iterations_per_epoch = 3  # lin increase whole network
        self.num_val_iterations_per_epoch = 1
        self.num_epochs = 1000
        self.initial_lr = 1e-2 # had 1e-3 before
        self.oversample_foreground_percent = 0.33
        self.batch_size = 2

    def _build_loss(self):
        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss(
                {},
                {'batch_dice': self.configuration_manager.batch_dice, 'do_bg': True,
                 'smooth': 1e-5, 'ddp': self.is_ddp},
                use_ignore_label=True,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
            has_regions = True
        else:
            ignore_label = self.label_manager.ignore_label if self.label_manager.has_ignore_label else -1
            loss = DC_and_CE_loss(
                {'batch_dice': self.configuration_manager.batch_dice, 'smooth': 1e-5,
                 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                ignore_label=ignore_label, dice_class=MemoryEfficientSoftDiceLoss,
            )
            has_regions = False

        loss = DropComponentLoss(loss, has_regions, ignore_label if not has_regions else -1)
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2 ** i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss



class nnUNetTrainer_DropComponent_10Percent(nnUNetTrainer_DropComponent):

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        """used for debugging plans etc"""
        super().__init__(plans, configuration, fold, dataset_json, device)

        #### hyperparameters for warmup
        self.num_iterations_per_epoch = 25  # lin increase whole network
        self.num_val_iterations_per_epoch = 1
        self.num_epochs = 1000
        self.initial_lr = 1e-2 # had 1e-3 before
        self.oversample_foreground_percent = 0.33
        self.batch_size = 2