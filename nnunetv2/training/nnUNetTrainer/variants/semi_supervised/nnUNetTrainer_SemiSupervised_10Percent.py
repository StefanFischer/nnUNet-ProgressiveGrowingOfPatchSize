"""
Shortened schedule (10% of the default 250 iterations/epoch, 1000 epochs kept so that the poly LR schedule and the
epoch-based lambda ramp-up are unchanged). Same convention as the *_1Percent trainers in nnUNetTrainer.py.
"""
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.nnUNetTrainer.variants.semi_supervised.nnUNetTrainer_DSConsistencyEntMin import \
    nnUNetTrainer_DSConsistencyEntMin, nnUNetTrainer_DSConsistencyAllEntMin


class nnUNetTrainer_DSConsistencyEntMin_10Percent(nnUNetTrainer_DSConsistencyEntMin):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 5
        self.num_epochs = 1000


class nnUNetTrainer_10Percent(nnUNetTrainer):
    """labeled-only baseline with the same schedule (unlabeled cases are excluded by nnUNetTrainer.do_split)"""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 5
        self.num_epochs = 1000


class nnUNetTrainer_DSConsistencyAllEntMin_10Percent(nnUNetTrainer_DSConsistencyAllEntMin):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 5
        self.num_epochs = 1000
