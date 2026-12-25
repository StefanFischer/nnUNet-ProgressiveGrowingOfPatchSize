"""
############################## PGPS-curricula comment ##############################
PGPS whose InstanceNorms do not standardize a single-voxel input: where a feature map is 1 x 1 x 1 (the bottleneck at
the smallest patch sizes of the curriculum), the norm only applies its learned scale and shift, y = weight * x + bias.
Wherever the input has more than one voxel per channel it is plain InstanceNorm.

Why: with one voxel InstanceNorm subtracts the value from itself, so every channel is mapped to its bias, the output
carries no information and the convs in front of it get no gradient; only weight decay acts on them. Without the
standardization the bottleneck passes its conv outputs on and is trained in these stages too.

  * every InstanceNorm of the network is replaced; only those that see a single voxel behave differently
  * the parameters (weight, bias) are those of InstanceNorm, with the same names, and there are no buffers, so the
    state dict is that of the plain network. Validation and inference run at the final patch size, where no norm sees a
    single voxel, so there the network computes exactly what the InstanceNorm network computes
  * the conv output is passed on unscaled at 1 x 1 x 1, so its scale (which shrinks with weight decay) now matters
    there, unlike behind a standardizing norm

Trainers: PGPS-Performance with split crop, foreground patient first (SplitCrop), and PGPS-Efficiency; full, 1 %, 10 %
and _WDProxy_1Percent (3 iterations per epoch with weight decay x 250 / 3, _OnePercentWDProxyMixin). All append the RMS
and max |w| of every stage's conv weights to stage_weight_norms.jsonl after every epoch (_StageNormLogMixin).

_NoWDGates_WDProxy_1Percent: in addition no weight decay on the gates (the norms' weight / bias and the decoder's
transposed convs; _NoWeightDecayMixin, no_wd_scope = 'gates'), so that the deep path can recover at larger patches.

_NoWDGates_SoftDeepSupervision_SoftDice_WDProxy_1Percent: in addition soft deep supervision with the Dice semimetric
(loss/nnUNetTrainer_SoftDeepSupervision.py): the low-resolution outputs learn the class fractions of their blocks, CE
and Dice both on all voxels.

_DSLowest: deep supervision also on the lowest decoder output, which nnU-Net weights 0; its weight continues the
geometric series of the others (1 / 2 ** i, then normalized; _DeepSupervisionLowestMixin). With class fractions as
targets this output learns the class mix of its large blocks.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent, \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Bottleneck import \
    _StageNormLogMixin, _OnePercentWDProxyMixin, _NoWeightDecayMixin, _DeepSupervisionLowestMixin
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager
from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainer_SoftDeepSupervision import SoftDeepSupervisionMixin, \
    SoftDiceMixin


class InstanceNormNoStandardize1x1x1(nn.Module):
    """InstanceNorm; at a single voxel per channel only weight * x + bias (module docstring)."""
    is_norm_layer = True  # its weight / bias are norm gates (_NoWeightDecayMixin, no_wd_scope 'gates')
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if math.prod(x.shape[2:]) > 1:
            return F.instance_norm(x, None, None, self.weight, self.bias, True, 0., self.eps)
        if not self.affine:
            return x
        shape = (1, -1) + (1,) * (x.ndim - 2)
        return x * self.weight.view(shape).to(x.dtype) + self.bias.view(shape).to(x.dtype)

    def extra_repr(self) -> str:
        return f'{self.num_features}, eps={self.eps}, affine={self.affine}'


def instance_norm_to_no_standardize_1x1x1(network: nn.Module) -> nn.Module:
    """
    Replaces every InstanceNorm of the network by an InstanceNormNoStandardize1x1x1 with the same parameters. A conv
    block holds its norm twice (as .norm and inside .all_modules), so each norm is replaced by one new module wherever
    it is referenced. Weight and bias keep their names.
    """
    new_norms = {}
    for parent in network.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.modules.instancenorm._InstanceNorm):
                if id(child) not in new_norms:
                    new = InstanceNormNoStandardize1x1x1(child.num_features, eps=child.eps, affine=child.affine)
                    if child.affine:
                        with torch.no_grad():
                            new.weight.copy_(child.weight)
                            new.bias.copy_(child.bias)
                    new_norms[id(child)] = new
                setattr(parent, name, new_norms[id(child)])
    if not new_norms:
        raise RuntimeError('found no InstanceNorm in the network to replace')
    return network


class NoStandardize1x1x1Mixin:
    """InstanceNorm without standardization at 1 x 1 x 1 (module docstring). Mix in first."""
    @classmethod
    def build_network_architecture(cls, plans_manager: PlansManager,
                                   configuration_manager: ConfigurationManager,
                                   num_input_channels: int,
                                   num_output_channels: int,
                                   enable_deep_supervision: bool = True) -> nn.Module:
        network = nnUNetTrainer.build_network_architecture(plans_manager, configuration_manager, num_input_channels,
                                                           num_output_channels, enable_deep_supervision)
        return instance_norm_to_no_standardize_1x1x1(network)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1(
        NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """PGPS (Performance, split crop, foreground patient first), no standardization of single-voxel feature maps."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_1Percent(
        NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_10Percent(
        NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_WDProxy_1Percent(
        NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1(
        NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency, no standardization of single-voxel feature maps."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_1Percent(
        NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_10Percent(
        NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_WDProxy_1Percent(
        NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class _NoWDGatesMixin(_NoWeightDecayMixin):
    """No weight decay on the gates (module docstring). Mix in first."""
    no_wd_scope = 'gates'


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Split-crop PGPS (Performance, foreground patient first): no standardization at 1 x 1 x 1 and no weight decay on
    the gates, as a 1 % run with the full-run weight decay proxy."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    """PGPS-Efficiency: no standardization at 1 x 1 x 1 and no weight decay on the gates, as a 1 % run with the
    full-run weight decay proxy."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_DSLowest_WDProxy_1Percent(
        _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin,
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent
    with deep supervision also on the lowest decoder output (nnU-Net's hard deep supervision, no soft targets)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_DSLowest_WDProxy_1Percent(
        _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _OnePercentWDProxyMixin,
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    """nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_WDProxy_1Percent with deep
    supervision also on the lowest decoder output (nnU-Net's hard deep supervision, no soft targets)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_SoftDeepSupervision_SoftDice_WDProxy_1Percent(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, SoftDiceMixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        SoftDeepSupervisionMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """Split-crop PGPS (Performance, foreground patient first): no standardization at 1 x 1 x 1, no weight decay on
    the gates and soft deep supervision with the Dice semimetric, as a 1 % run with the full-run weight decay proxy."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_SoftDeepSupervision_SoftDice_WDProxy_1Percent(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, SoftDiceMixin, _OnePercentWDProxyMixin, _StageNormLogMixin,
        SoftDeepSupervisionMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    """PGPS-Efficiency: no standardization at 1 x 1 x 1, no weight decay on the gates and soft deep supervision with
    the Dice semimetric, as a 1 % run with the full-run weight decay proxy."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_SoftDeepSupervision_SoftDice_DSLowest_WDProxy_1Percent(
        _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, SoftDiceMixin, _OnePercentWDProxyMixin,
        _StageNormLogMixin, SoftDeepSupervisionMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_1Percent):
    """nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_SoftDeepSupervision_SoftDice_WDProxy_1Percent with deep supervision also on
    the lowest decoder output."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency: no standardization at 1 x 1 x 1 and no weight decay on the gates (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_1Percent(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_10Percent(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates(
        _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Split-crop PGPS (Performance, foreground patient first): no standardization at 1 x 1 x 1 and no weight decay on
    the gates (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoStandardize1x1x1_NoWDGates_DSLowest(
        _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency: no standardization at 1 x 1 x 1, no weight decay on the gates and deep supervision also on the
    lowest decoder output (full run)."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoStandardize1x1x1_NoWDGates_DSLowest(
        _DeepSupervisionLowestMixin, _NoWDGatesMixin, NoStandardize1x1x1Mixin, _StageNormLogMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Split-crop PGPS (Performance, foreground patient first): no standardization at 1 x 1 x 1, no weight decay on the
    gates and deep supervision also on the lowest decoder output (full run)."""
