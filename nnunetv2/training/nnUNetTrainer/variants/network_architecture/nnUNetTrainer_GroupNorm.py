"""
GroupNorm instead of InstanceNorm in nnU-Net's default architectures (PlainConvUNet, ResidualEncoderUNet, ...).

Why: InstanceNorm normalizes every channel over the spatial voxels of one sample. Where a feature map has a single
voxel (the bottleneck at PGPS's smallest patch size: the minimal patch size is 2 ** num_pool per axis, so the bottleneck
is 1 x 1 x 1) it maps every channel to its learned bias, whatever the conv before it computes, and that conv gets no
gradient at all; only weight decay acts on it. With 2 or 4 voxels the normalized output is little more than a sign.
GroupNorm normalizes over the voxels of a group of channels, so even a 1 x 1 x 1 feature map keeps the relative
activations of the channels within each group.

Groups: num_groups (32, as in Wu & He, GroupNorm, 2018) per norm, reduced where a layer has too few channels so that
every group holds at least min_channels_per_group channels (2: one channel per group would be InstanceNorm again) and
the groups divide the channels evenly. For nnU-Net's 32, 64, 128, 256, 320 channels: 16 x 2, 32 x 2, 32 x 4, 32 x 8,
32 x 10 (groups x channels per group).

The trainer rewrites norm_op / norm_op_kwargs of the plans' architecture (like nnUNetTrainerBN), also in the plans it
saves with the model, so plans.json names the GroupNorm and inference builds the same network.
"""
from copy import deepcopy

import torch
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


def group_count(num_channels: int, num_groups: int = 32, min_channels_per_group: int = 2) -> int:
    """The largest number of groups <= num_groups that divides num_channels into groups of at least
    min_channels_per_group channels (1 group if num_channels < 2 * min_channels_per_group)."""
    if num_channels < 1 or num_groups < 1 or min_channels_per_group < 1:
        raise ValueError(f'invalid group configuration: {num_channels} channels, {num_groups} groups, '
                         f'{min_channels_per_group} channels per group')
    for g in range(min(num_groups, num_channels // min_channels_per_group), 0, -1):
        if num_channels % g == 0:
            return g
    return 1


class GroupNormNd(nn.GroupNorm):
    """
    nn.GroupNorm with the signature of the norms the architectures instantiate, norm_op(num_channels, **kwargs), for
    any number of spatial dimensions (GroupNorm does not depend on it).
    """
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, num_groups: int = 32,
                 min_channels_per_group: int = 2, device=None, dtype=None):
        super().__init__(group_count(num_features, num_groups, min_channels_per_group), num_features, eps=eps,
                         affine=affine, device=device, dtype=dtype)


class NormSwapMixin:
    """
    Builds the plans' architecture with another norm (_norm_class, _norm_kwargs) in place of its norm, also in the
    plans the trainer saves with the model. Mix in first. Subclasses: GroupNormMixin, LayerNormMixin
    (nnUNetTrainer_LayerNorm.py).
    """
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Also into the trainer's plans, which on_train_start saves as the model's plans.json: get_configuration hands
        # the trainer a copy, so build_network_architecture alone would leave the saved plans at the original norm,
        # and code that rebuilds the network from plans.json alone would get the wrong norm (same parameter shapes,
        # so loading the weights would not even fail). Written as the configuration's own 'architecture', which
        # takes precedence over an inherited one.
        self._use_norm(self.configuration_manager.network_arch_init_kwargs)
        self.plans_manager.plans['configurations'][self.configuration_name]['architecture'] = \
            deepcopy(self.configuration_manager.configuration['architecture'])

    @classmethod
    def _norm_class(cls) -> type:
        raise NotImplementedError

    @classmethod
    def _norm_kwargs(cls) -> dict:
        raise NotImplementedError

    @classmethod
    def _use_norm(cls, arch_init_kwargs: dict) -> None:
        if 'norm_op' not in arch_init_kwargs.keys():
            raise RuntimeError("'norm_op' not found in arch_init_kwargs. This does not look like an architecture "
                               "whose norm I can replace. This trainer only works with default nnU-Net architectures.")
        norm = cls._norm_class()
        arch_init_kwargs['norm_op'] = norm.__module__ + '.' + norm.__name__
        arch_init_kwargs['norm_op_kwargs'] = cls._norm_kwargs()

    @classmethod
    def build_network_architecture(cls, plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        # also here, for inference: the predictor builds the network through the trainer class, from plans.json
        cls._use_norm(configuration_manager.network_arch_init_kwargs)
        return nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                                        num_output_channels, enable_deep_supervision)


class GroupNormMixin(NormSwapMixin):
    """
    Builds the plans' architecture with GroupNormNd in place of its norm. Mix in first. gn_num_groups and
    gn_min_channels_per_group set the groups (module docstring).
    """
    gn_num_groups = 32
    gn_min_channels_per_group = 2

    @classmethod
    def _norm_class(cls) -> type:
        return GroupNormNd

    @classmethod
    def _norm_kwargs(cls) -> dict:
        return {'eps': 1e-5, 'affine': True, 'num_groups': cls.gn_num_groups,
                'min_channels_per_group': cls.gn_min_channels_per_group}


class nnUNetTrainer_GroupNorm(GroupNormMixin, nnUNetTrainer):
    """nnU-Net (CPS) with GroupNorm instead of InstanceNorm: the baseline for the PGPS GroupNorm trainers."""


class nnUNetTrainer_GroupNorm_1Percent(nnUNetTrainer_GroupNorm):
    """Short debug run, as nnUNetTrainer_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1


def bottleneck_to_group_norm(network: nn.Module, num_groups: int = 32, min_channels_per_group: int = 2) -> nn.Module:
    """
    Replaces the InstanceNorms of the bottleneck (the last encoder stage) by GroupNormNd and leaves every other norm as
    it is. A conv block holds its norm twice (as .norm and inside .all_modules, which forward uses), so each norm is
    replaced by one new module wherever it is referenced. The parameters keep their names (weight, bias), so the
    state dict has the same keys as with InstanceNorm.
    """
    new_norms = {}
    for parent in network.encoder.stages[-1].modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.modules.instancenorm._InstanceNorm):
                if id(child) not in new_norms:
                    new_norms[id(child)] = GroupNormNd(child.num_features, eps=child.eps, affine=child.affine,
                                                       num_groups=num_groups,
                                                       min_channels_per_group=min_channels_per_group)
                setattr(parent, name, new_norms[id(child)])
    if not new_norms:
        raise RuntimeError('found no InstanceNorm in the bottleneck (network.encoder.stages[-1]) to replace')
    return network


class BottleneckGroupNormMixin:
    """
    InstanceNorm everywhere, GroupNorm in the bottleneck (the last encoder stage) only. Mix in first. gn_num_groups and
    gn_min_channels_per_group set the groups (module docstring); for 320 channels: 32 groups of 10.

    The plans cannot express a norm per stage, so plans.json keeps naming InstanceNorm: code that rebuilds the network
    must go through this class's build_network_architecture, as nnU-Net's predictor does (it looks the trainer up by
    the name stored in the checkpoint). A rebuild from plans.json alone would load the GroupNorm weights into
    InstanceNorms without an error, as the parameter shapes are the same.
    """
    gn_num_groups = 32
    gn_min_channels_per_group = 2

    @classmethod
    def build_network_architecture(cls, plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        network = nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                                           num_output_channels, enable_deep_supervision)
        return bottleneck_to_group_norm(network, cls.gn_num_groups, cls.gn_min_channels_per_group)


class nnUNetTrainer_BottleneckGroupNorm(BottleneckGroupNormMixin, nnUNetTrainer):
    """nnU-Net (CPS) with GroupNorm in the bottleneck only: the baseline for the PGPS BottleneckGroupNorm trainers."""
