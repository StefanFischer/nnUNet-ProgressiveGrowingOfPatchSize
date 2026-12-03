import torch
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

class EntropyLoss(nn.Module):
    def __init__(self):
        super(EntropyLoss, self).__init__()


    def forward(self, net_output: torch.Tensor, target: torch.Tensor, eps=1e-8):
        """
        Entropy minimization loss for unlabeled data.

        logits: Tensor (B, C, Z, Y, X)
        returns: scalar entropy loss
        """
        #net_output = net_output[1:]

        probs = F.softmax(net_output, dim=1)
        log_probs = torch.log(probs + eps)

        #print(probs.shape)

        entropy = -torch.sum(probs * log_probs, dim=1)  # (B, Z, Y, X)
        return entropy.mean()


class nnUNetTrainerEntropyMinimizationLoss(nnUNetTrainer):
    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        loss = EntropyLoss()

        # we give each output a weight which decreases exponentially (division by 2) as the resolution decreases
        # this gives higher resolution outputs more weight in the loss
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0

            # we don't use the lowest 2 outputs. Normalize weights so that they sum to 1
            weights = weights / weights.sum()
            # now wrap the loss
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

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
        self.num_epochs = 100
        self.initial_lr = 1e-3 # had 1e-3 before
        self.oversample_foreground_percent = 1.0
        self.batch_size = 24