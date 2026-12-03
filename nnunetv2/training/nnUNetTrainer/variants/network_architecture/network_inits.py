import inspect
import multiprocessing
import os
import shutil
import sys
import warnings
from copy import deepcopy
from datetime import datetime
from time import time, sleep
from typing import Tuple, Union, List

import os
import nibabel as nib
import numpy as np
import torch
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.utilities.file_and_folder_operations import join, load_json, isfile, save_json, maybe_mkdir_p
from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.nnunet.random_binary_operator import ApplyRandomBinaryOperatorTransform
from batchgeneratorsv2.transforms.nnunet.remove_connected_components import \
    RemoveRandomConnectedComponentFromOneHotEncodingTransform
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform
from torch import autocast, nn
from torch import distributed as dist
from torch._dynamo import OptimizedModule
from torch.cuda import device_count
from torch import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP

from nnunetv2.configuration import ANISO_THRESHOLD, default_num_processes
from nnunetv2.evaluation.evaluate_predictions import compute_metrics_on_folder
from nnunetv2.inference.export_prediction import export_prediction_from_logits, resample_and_save
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.paths import nnUNet_preprocessed, nnUNet_results
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
#from nnunetv2.training.logging.nnunet_logger import nnUNetLogger
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss, DC_and_BCE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.crossval_split import generate_crossval_split
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.file_path_utilities import check_workers_alive_and_busy
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.helpers import empty_cache, dummy_context
from nnunetv2.utilities.label_handling.label_handling import convert_labelmap_to_one_hot, determine_num_input_channels
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

def grid_3d():
    x, y, z = np.meshgrid([-1,0,1], [-1,0,1], [-1,0,1], indexing='ij')
    return x, y, z

def fix_nnunet_identity(model):
    """
    Recursively finds all Conv layers and fixes the first kernel as identity.
    """
    analytic = differential_filter_bank()  # (12,3,3,3)
    n_fixed = analytic.shape[0]
    for name, module in model.named_children():
        print(name)
        # Check if the module is a Convolutional layer
        if isinstance(module, (nn.Conv2d, nn.Conv3d)):
            
            # 1. Initial manual set to Identity
            with torch.no_grad():
                if module.kernel_size[0] != 3:
                    return

                # Insert analytic kernels into first output channels
                for oc in range(n_fixed):
                    #print(module.weight.size())
                    #print(module.bias.size())
                    #print(analytic.shape)
                    #print()
                    module.weight[oc, 0] = analytic[oc]
                    module.bias[oc] = 0.0

            # 2. Register a Forward Pre-Hook
            # This 'erases' any optimizer updates (like Weight Decay) 
            # right before the math happens.
            def fix_weight_hook(m, input):
                with torch.no_grad():
                    if module.kernel_size[0] != 3:
                        return

                    # Insert analytic kernels into first output channels
                    for oc in range(n_fixed):
                        module.weight[oc, 0] = analytic[oc]
                        #module.bias[oc] = 0.0

            if module.kernel_size[0] != 3:
                #module.register_forward_pre_hook(fix_weight_hook)
                print(f"Fixed identity kernel for: {name}")

        else:
            # 3. If it has children (Sequential, Bottleneck, etc.), go deeper
            fix_nnunet_identity(module)

def differential_filter_bank():
    x, y, z = grid_3d()
    filters = []

    # Identity
    ident = np.zeros((3,3,3)); ident[1,1,1] = 1
    filters.append(ident)

    # Gaussian blur (σ≈0.8)
    g = np.exp(-(x**2 + y**2 + z**2)/(2*0.8**2))
    g /= g.sum()
    filters.append(g)

    # First derivatives
    dx = x
    dy = y
    dz = z
    filters += [dx, dy, dz]

    # Second derivatives
    dxx = x**2 - x.mean()
    dyy = y**2 - y.mean()
    dzz = z**2 - z.mean()
    dxy = x*y
    dxz = x*z
    dyz = y*z
    filters += [dxx, dyy, dzz, dxy, dxz, dyz]

    # Laplacian
    lap = dxx + dyy + dzz
    filters.append(lap)

    # Normalize filters
    filters = [f / np.linalg.norm(f) for f in filters]

    return torch.tensor(filters, dtype=torch.float32)

class nnUNetTrainer_IdentityInit(nnUNetTrainer):


    def on_train_start(self):
        if not self.was_initialized:
            self.initialize()

        # dataloaders must be instantiated here (instead of __init__) because they need access to the training data
        # which may not be present  when doing inference
        self.dataloader_train, self.dataloader_val = self.get_dataloaders()

        maybe_mkdir_p(self.output_folder)

        # make sure deep supervision is on in the network
        self.set_deep_supervision_enabled(self.enable_deep_supervision)

        self.print_plans()
        empty_cache(self.device)

        # maybe unpack
        if self.local_rank == 0:
            self.dataset_class.unpack_dataset(
                self.preprocessed_dataset_folder,
                overwrite_existing=False,
                num_processes=max(1, round(get_allowed_n_proc_DA() // 2)),
                verify=True)

        if self.is_ddp:
            dist.barrier()

        # copy plans and dataset.json so that they can be used for restoring everything we need for inference
        save_json(self.plans_manager.plans, join(self.output_folder_base, 'plans.json'), sort_keys=False)
        save_json(self.dataset_json, join(self.output_folder_base, 'dataset.json'), sort_keys=False)

        # we don't really need the fingerprint but its still handy to have it with the others
        shutil.copy(join(self.preprocessed_dataset_folder_base, 'dataset_fingerprint.json'),
                    join(self.output_folder_base, 'dataset_fingerprint.json'))

        # produces a pdf in output folder
        self.plot_network_architecture()

        self._save_debug_information()
        fix_nnunet_identity(self.network)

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
        self.num_val_iterations_per_epoch = 5
        self.num_epochs = 100
        self.initial_lr = 1e-2 # had 1e-3 before
        self.oversample_foreground_percent = 0.33
        self.batch_size = 2


class nnUNetTrainer_IdentityInit_Baseline(nnUNetTrainer):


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
        self.num_val_iterations_per_epoch = 5
        self.num_epochs = 100
        self.initial_lr = 1e-2 # had 1e-3 before
        self.oversample_foreground_percent = 0.33
        self.batch_size = 2
