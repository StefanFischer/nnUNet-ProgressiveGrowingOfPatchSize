"""
LayerNorm instead of InstanceNorm in nnU-Net's default architectures (PlainConvUNet, ResidualEncoderUNet, ...).

The LayerNorm of conv nets such as ConvNeXt and MedNeXt: every voxel is normalized over its channels, with a learned
scale and shift per channel. Its statistics do not depend on the spatial size at all, unlike InstanceNorm (over the
voxels of one channel) and GroupNorm (over the voxels of a group of channels):
  * a 1 x 1 x 1 feature map (the bottleneck at PGPS's smallest patch size) is normalized like any other, and the conv
    before it gets gradient (with InstanceNorm it gets none, see nnUNetTrainer_GroupNorm.py)
  * a voxel is normalized the same way whatever the patch size, so the norm behaves identically in every PGPS stage
    and in inference at the final patch size
In exchange it does not remove the per-channel offsets and scales of an image (contrast, brightness) the way
InstanceNorm does.

Full LayerNorm (FullLayerNormNd, nnUNetTrainer_FullLayerNorm): the LayerNorm of Ba et al., over the channels and all
voxels of one sample together, with a learned scale and shift per channel (GroupNorm with one group). At a 1 x 1 x 1
feature map it has the C channel values per statistic, like the channel LayerNorm above; at larger feature maps it keeps
the relative activations of the voxels, which the channel LayerNorm normalizes away voxel by voxel.
"""
import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainer_GroupNorm import NormSwapMixin


class LayerNormNd(nn.Module):
    """
    LayerNorm over the channel axis (axis 1) of an (N, C, *spatial) tensor, for any number of spatial dimensions, with
    the signature of the norms the architectures instantiate, norm_op(num_channels, **kwargs). Uses F.layer_norm,
    which autocast runs in float32.
    """
    is_norm_layer = True  # its weight / bias are norm gates (_NoWeightDecayMixin, no_wd_scope 'gates')
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, device=None, dtype=None):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features, device=device, dtype=dtype))
            self.bias = nn.Parameter(torch.zeros(num_features, device=device, dtype=dtype))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # channels last for layer_norm, back afterwards (contiguous again for the next conv)
        y = F.layer_norm(x.movedim(1, -1), (self.num_features,), self.weight, self.bias, self.eps)
        return y.movedim(-1, 1).contiguous()

    def extra_repr(self) -> str:
        return f'{self.num_features}, eps={self.eps}, affine={self.affine}'


class FullLayerNormNd(nn.GroupNorm):
    """
    LayerNorm over the channels and all spatial voxels of each sample, with a learned scale and shift per channel:
    nn.GroupNorm with a single group, with the signature norm_op(num_channels, **kwargs) of the architectures.
    """
    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True, device=None, dtype=None):
        super().__init__(1, num_features, eps=eps, affine=affine, device=device, dtype=dtype)


class LayerNormMixin(NormSwapMixin):
    """Builds the plans' architecture with LayerNormNd in place of its norm. Mix in first."""
    @classmethod
    def _norm_class(cls) -> type:
        return LayerNormNd

    @classmethod
    def _norm_kwargs(cls) -> dict:
        return {'eps': 1e-5, 'affine': True}


class nnUNetTrainer_LayerNorm(LayerNormMixin, nnUNetTrainer):
    """nnU-Net (CPS) with LayerNorm instead of InstanceNorm: the baseline for the PGPS LayerNorm trainers."""


class nnUNetTrainer_LayerNorm_1Percent(nnUNetTrainer_LayerNorm):
    """Short debug run, as nnUNetTrainer_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1


class FullLayerNormMixin(NormSwapMixin):
    """Builds the plans' architecture with FullLayerNormNd in place of its norm. Mix in first."""
    @classmethod
    def _norm_class(cls) -> type:
        return FullLayerNormNd

    @classmethod
    def _norm_kwargs(cls) -> dict:
        return {'eps': 1e-5, 'affine': True}


class nnUNetTrainer_FullLayerNorm(FullLayerNormMixin, nnUNetTrainer):
    """nnU-Net (CPS) with full LayerNorm instead of InstanceNorm: the baseline for the PGPS FullLayerNorm trainers."""


class nnUNetTrainer_FullLayerNorm_1Percent(nnUNetTrainer_FullLayerNorm):
    """Short debug run, as nnUNetTrainer_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1
