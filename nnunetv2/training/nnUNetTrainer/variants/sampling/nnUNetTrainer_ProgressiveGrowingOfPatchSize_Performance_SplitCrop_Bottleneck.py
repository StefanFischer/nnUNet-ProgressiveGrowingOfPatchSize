"""
Split-crop PGPS variants against the shrinking ("dead") bottleneck.

Every conv in the U-Net is followed by an InstanceNorm, so the network output does not depend on the scale of those
conv weights. Their only forces are the gradient (which, being orthogonal to the weights, can only make them grow)
and weight decay (which shrinks them). In the first PGPS stages the bottleneck feature map has 1 to a few voxels; an
InstanceNorm over a single voxel maps every channel to its bias, so the bottleneck convs get exactly zero gradient
and weight decay (amplified 100x by momentum 0.99) is the only thing acting on them. If the conv output variance falls
below the norm's eps (1e-5), the stage stops passing signal: it is dead.

None of the variants changes the architecture, the norm or the number of features:

    _SplitCrop_NoWDConv          no weight decay on the conv weights that feed an InstanceNorm (all stages)
    _SplitCrop_NoWDBottleneck    no weight decay on the bottleneck's conv weights only
    _SplitCrop_Start8x128x128    Dataset005 Prostate: start at a 2x2x2 bottleneck instead of 1x1x1

All trainers here, including the plain _SplitCrop_NormLog baseline, append the RMS and max |w| of every stage's conv
weights to stage_weight_norms.jsonl in the output folder after every epoch (and once before training, epoch -1). The
log does not change training.
"""
import json
import os

import torch
from dynamic_network_architectures.building_blocks.simple_conv_blocks import ConvDropoutNormReLU
from torch import nn
from torch._dynamo import OptimizedModule

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import SGD_HAS_FUSED, zero_missing_momentum_buffers
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop


def _unwrap(network: nn.Module) -> nn.Module:
    if hasattr(network, 'module') and not isinstance(network, OptimizedModule):  # DDP
        network = network.module
    if isinstance(network, OptimizedModule):
        network = network._orig_mod
    return network


def stage_modules(network: nn.Module):
    """[(name, module)] for every encoder stage (encoder.0 ... encoder.N, the last one is the bottleneck) and every
    decoder stage (decoder.0 is the deepest)."""
    network = _unwrap(network)
    out = [(f'encoder.{i}', s) for i, s in enumerate(network.encoder.stages)]
    out += [(f'decoder.{i}', s) for i, s in enumerate(network.decoder.stages)]
    return out


def normalized_conv_parameters(module: nn.Module):
    """Weights (and biases) of the convs that feed an InstanceNorm: the network output does not depend on their
    scale."""
    params = []
    for m in module.modules():
        if isinstance(m, ConvDropoutNormReLU) and isinstance(m.norm, nn.modules.instancenorm._InstanceNorm):
            params += [p for p in m.conv.parameters()]
    return params


class _StageNormLogMixin:
    """Appends per-stage conv weight RMS and max |w| to stage_weight_norms.jsonl after every epoch."""
    def _log_stage_norms(self, epoch: int):
        if self.global_rank != 0:
            return
        # the PGPS trainers keep the stage's patch size in self.patch_size; their configuration manager holds the final
        # one during the first stage (it is reset after the validation dataloader is built)
        patch_size = getattr(self, 'patch_size', None)
        if patch_size is None:
            patch_size = self.configuration_manager.patch_size
        entry = {'epoch': epoch, 'stage': int(getattr(self, 'stage', -1)),
                 'patch_size': [int(i) for i in patch_size],
                 'lr': float(self.optimizer.param_groups[0]['lr'])}
        with torch.no_grad():
            for name, module in stage_modules(self.network):
                ws = [m.conv.weight.detach().float() for m in module.modules() if isinstance(m, ConvDropoutNormReLU)]
                sq = sum(float((w ** 2).sum()) for w in ws)
                n = sum(w.numel() for w in ws)
                entry[name] = {'rms': (sq / n) ** 0.5, 'max': max(float(w.abs().max()) for w in ws)}
        with open(os.path.join(self.output_folder, 'stage_weight_norms.jsonl'), 'a') as f:
            f.write(json.dumps(entry) + '\n')

    def on_train_start(self):
        super().on_train_start()
        if self.current_epoch == 0:
            self._log_stage_norms(-1)

    def on_epoch_end(self):
        epoch = self.current_epoch  # on_epoch_end increments it
        super().on_epoch_end()
        self._log_stage_norms(epoch)


class _NoWeightDecayMixin:
    """SGD as in nnUNetTrainer, but the conv weights that feed an InstanceNorm in the stages chosen by no_wd_scope get
    no weight decay. 'all': every encoder and decoder stage. 'bottleneck': the last encoder stage only. 'gates': not
    the convs but what sets the scale of each path, which the norms do not cancel: the affine parameters of every
    norm (gamma, beta) and the decoder's transposed convs."""
    no_wd_scope = 'all'

    def _no_wd_parameters(self):
        network = _unwrap(self.network)
        if self.no_wd_scope == 'gates':
            params, seen = [], set()
            for m in network.modules():
                # custom norm modules (not subclasses of torch's norms) mark themselves with is_norm_layer = True
                if isinstance(m, (nn.modules.instancenorm._InstanceNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm)) \
                        or getattr(m, 'is_norm_layer', False) \
                        or isinstance(m, (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)):
                    for p in m.parameters(recurse=False):
                        if id(p) not in seen:
                            seen.add(id(p))
                            params.append(p)
            return params
        if self.no_wd_scope == 'all':
            modules = [m for _, m in stage_modules(network)]
        elif self.no_wd_scope == 'bottleneck':
            modules = [network.encoder.stages[-1]]
        else:
            raise ValueError(f'unknown no_wd_scope {self.no_wd_scope}')
        params, seen = [], set()
        for module in modules:
            for p in normalized_conv_parameters(module):
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    def configure_optimizers(self):
        no_wd = self._no_wd_parameters()
        no_wd_ids = {id(p) for p in no_wd}
        rest = [p for p in self.network.parameters() if id(p) not in no_wd_ids]
        self.print_to_log_file(f'No weight decay ({self.no_wd_scope}) on {len(no_wd)} tensors, '
                               f'{sum(p.numel() for p in no_wd)} parameters')
        fused = self.device.type == 'cuda' and SGD_HAS_FUSED
        optimizer = torch.optim.SGD([{'params': rest, 'weight_decay': self.weight_decay},
                                     {'params': no_wd, 'weight_decay': 0.}],
                                    self.initial_lr, weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True, **({'fused': True} if fused else {}))
        zero_missing_momentum_buffers(optimizer)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler


class _TenPercentMixin:
    """25 training iterations (10 % of 250) and 1 validation iteration per epoch; 1000 epochs, same curriculum."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 1


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NormLog(
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Baseline: plain split-crop PGPS, with the stage norm log."""
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NormLog_10Percent(
        _TenPercentMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NormLog):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDConv(
        _NoWeightDecayMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    no_wd_scope = 'all'


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDConv_10Percent(
        _TenPercentMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDConv):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDBottleneck(
        _NoWeightDecayMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    no_wd_scope = 'bottleneck'


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDBottleneck_10Percent(
        _TenPercentMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDBottleneck):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start8x128x128(
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """Dataset005 Prostate (minimal patch 4 x 64 x 64): the bottleneck starts at 2 x 2 x 2 instead of 1 x 1 x 1."""
    start_patch_size = (8, 128, 128)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start8x128x128_10Percent(
        _TenPercentMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_Start8x128x128):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates(
        _NoWeightDecayMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """No weight decay on the gates of the plain U-Net: the norms' gamma / beta and the decoder's transposed convs.
    The PlainConv counterpart of "open gates without weight decay" for ResEnc. The conv weights keep their weight
    decay: the InstanceNorm after them cancels their scale."""
    no_wd_scope = 'gates'


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates_10Percent(
        _TenPercentMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates):
    pass


from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_NormLog(_StageNormLogMixin, nnUNetTrainer):
    """Control: standard nnU-Net (constant patch size), with the stage norm log."""
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWD(
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop):
    """No weight decay at all. The decoder's transposed convs are not followed by a norm, so weight decay shrinking
    them while the deep path carries no information (first PGPS stages) silences the deep path for good; keeping the
    conv weights alone (_NoWDConv) does not revive it."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.weight_decay = 0.


"""
1 % proxy of the full-length weight decay ("WDProxy"): 3 iterations per epoch (1 % of 250) with weight decay scaled by
250 / 3, so that a parameter without gradient shrinks as much as in a full run (to ~0.02 of its value, instead of
0.95 in an unscaled 1 % run). Meant to screen whether the deep path's gates stay open, in about 15 minutes per run.
It is not a Dice proxy: the larger weight decay also acts on the healthy layers.
"""
import numpy as np

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper


class _OnePercentWDProxyMixin:
    """3 iterations and 1 validation iteration per epoch, weight decay x (250 / 3)."""
    full_iterations_per_epoch = 250

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1
        self.weight_decay = self.weight_decay * self.full_iterations_per_epoch / self.num_iterations_per_epoch


class _DeepSupervisionLowestMixin:
    """Deep supervision on the lowest decoder output too, which nnU-Net weights 0. ds_lowest_weight is its weight
    before normalization; None continues the geometric series (1 / 2 ** i) of the other outputs."""
    ds_lowest_weight = None

    def _build_loss(self):
        loss = super()._build_loss()
        if not self.enable_deep_supervision:
            return loss
        n = len(self._get_deep_supervision_scales())
        weights = np.array([1 / (2 ** i) for i in range(n)])
        if self.ds_lowest_weight is not None:
            weights[-1] = self.ds_lowest_weight
        weights = weights / weights.sum()
        return DeepSupervisionWrapper(loss.loss, weights)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_WDProxy_1Percent(
        _OnePercentWDProxyMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NormLog):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates_WDProxy_1Percent(
        _OnePercentWDProxyMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_DSLowest_WDProxy_1Percent(
        _DeepSupervisionLowestMixin, _OnePercentWDProxyMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NormLog):
    pass


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates_DSLowest_WDProxy_1Percent(
        _DeepSupervisionLowestMixin, _OnePercentWDProxyMixin,
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop_NoWDGates):
    pass


class nnUNetTrainer_NormLog_WDProxy_1Percent(_OnePercentWDProxyMixin, nnUNetTrainer_NormLog):
    """Control: plain nnU-Net under the same proxy."""
    pass


from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoWDGates(
        _NoWeightDecayMixin, _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS-Efficiency without weight decay on the gates of the plain U-Net (the norms' gamma / beta and the decoder's
    transposed convs); the conv weights keep their weight decay. Full length: 250 iterations x 1000 epochs."""
    no_wd_scope = 'gates'


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NormLog(
        _StageNormLogMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """Baseline for _Efficiency_NoWDGates: plain PGPS-Efficiency, with the same stage norm log."""
    pass
