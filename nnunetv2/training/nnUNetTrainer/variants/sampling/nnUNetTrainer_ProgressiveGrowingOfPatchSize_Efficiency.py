from typing import Union, Tuple, List
import os
import numpy as np
import torch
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
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

# pgps imports
from nnunetv2.training.dataloading.data_loader import DataLoader, nnUNetBaseDataset
from nnunetv2.utilities.label_handling.label_handling import LabelManager
import warnings
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from threadpoolctl import threadpool_limits
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.label_handling.label_handling import convert_labelmap_to_one_hot, determine_num_input_channels
from torch.nn.parallel import DistributedDataParallel as DDP


"""
############################## PGPS-curricula comment ##############################
Here we overwrite pytorch's _verify_spatial_size() function. This allows us to also use (1x1x1)-sized vectors in the bottleneck of the UNet.
Originally, pytorch would prevent normalization over 1-sized tensors. But this does not hurt/create any problems for the curriculum.
"""

import torch.nn.functional as F
F.original_verify_spatial_size = F._verify_spatial_size

def _verify_spatial_size(size: list[int]) -> None:
    # patch original function for one more patch size stage in UNet
    return

    # original method:
    # Verify that there is > 1 spatial element for instance norm calculation.
    size_prods = 1
    for i in range(2, len(size)):
        size_prods *= size[i]
    if size_prods == 1:
        raise ValueError(
            f"Expected more than 1 spatial element when training, got input size {size}"
        )

F._verify_spatial_size = _verify_spatial_size



from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    _PGPSDataloaderShutdownMixin, _finish_augmenter


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency(_PGPSDataloaderShutdownMixin, nnUNetTrainer):
    # first patch size of the curriculum. None: the minimal processable patch size (2 ** num_pool per axis). Otherwise
    # a multiple of that size per axis, at most the plans' patch size; it then grows in the same minimal steps
    start_patch_size = None



    def initialize(self):
        if not self.was_initialized:
            ## DDP batch size and oversampling can differ between workers and needs adaptation
            # we need to change the batch size in DDP because we don't use any of those distributed samplers
            self._set_batch_size_and_oversample()

            self.num_input_channels = determine_num_input_channels(self.plans_manager, self.configuration_manager,
                                                                   self.dataset_json)

            self.network = self.build_network_architecture(
                self.plans_manager,
                self.configuration_manager,
                self.num_input_channels,
                self.label_manager.num_segmentation_heads,
                self.enable_deep_supervision
            ).to(self.device)
            # compile network for free speedup
            if self._do_i_compile():
                self.print_to_log_file('Using torch.compile...')
                self.network = torch.compile(self.network, dynamic=False) # needed for PGPS to recompile each time a new patch/batch size is started

            self.optimizer, self.lr_scheduler = self.configure_optimizers()
            # if ddp, wrap in DDP wrapper
            if self.is_ddp:
                self.network = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.network)
                self.network = DDP(self.network, device_ids=[self.local_rank])

            self.loss = self._build_loss()

            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

            # torch 2.2.2 crashes upon compiling CE loss
            # if self._do_i_compile():
            #     self.loss = torch.compile(self.loss)
            self.was_initialized = True
        else:
            raise RuntimeError("You have called self.initialize even though the trainer was already initialized. "
                               "That should not happen.")

    def plan_batch_size(self):
        """
        ############################## PGPS-curricula comment ##############################
        compute maximal possible batch size for each patch size stage, such that the number of input voxels per input tensor such that GPU memory limit is never exceeded.
        Input tensor size is limited by np.prod(original batch size * original patch size)
        """

        def compute_batch_size(cur_ps, max_ps):
            bs = self.original_batch_size
            return bs

        patch_size_increment = self.min_patch_size
        max_patch_size = self.original_patch_size
        if self.start_patch_size is None:
            cur_patch_size = self.min_patch_size
        else:
            cur_patch_size = np.array(self.start_patch_size)
            if len(cur_patch_size) != 3 or np.any(cur_patch_size % patch_size_increment != 0) or \
                    np.any(cur_patch_size > np.array(max_patch_size)) or np.any(cur_patch_size < 1):
                raise ValueError(f'start_patch_size {cur_patch_size.tolist()} must be a multiple of the minimal patch '
                                 f'size {np.array(patch_size_increment).tolist()} per axis and at most the patch size '
                                 f'{list(max_patch_size)}')
        patch_sizes = [cur_patch_size]
        batch_sizes = [compute_batch_size(cur_patch_size, max_patch_size)]
        # axes that already start at the final size do not grow
        patch_size_state = np.where(np.array(cur_patch_size) >= np.array(max_patch_size), 1000, 1).astype(float)

        # Increase the patch size such that smallest patch size dimension (numerical value) is increased first. This usually results in a higher average batchsize than increasing it naively (x>y>z>x>y>z...)
        while np.any(patch_size_state == 1):
            # first increase axis with lowest value
            i = np.argmin((cur_patch_size + patch_size_increment) * patch_size_state)
            add = np.zeros(3)
            add[i] = 1
            cur_patch_size = cur_patch_size + (add * patch_size_increment)
            if cur_patch_size[i] >= max_patch_size[i]:
                patch_size_state[i] = 1000

            bs = compute_batch_size(cur_patch_size, max_patch_size)
            batch_sizes.append(int(bs))
            patch_sizes.append(cur_patch_size.astype(int))
            print(cur_patch_size)
        self.batch_sizes = batch_sizes
        self.patch_sizes = patch_sizes

        self.print_to_log_file("All processable patchsizes:")
        self.print_to_log_file(patch_sizes)
        self.print_to_log_file("According batchsizes: ")
        self.print_to_log_file(batch_sizes)
        self.print_to_log_file("Num of patch size stages: " + str(len(batch_sizes)))


    def run_training(self):
        """
        ############################## PGPS-curricula comment ##############################
        training loop for Progressive Growing Of Patch Size:
        1. We start training on minimal possible patch size (depends on network architecture/num of pooling operations)
        2. We increase the patch size stepwise linearly during training using the minimal possible patch size steps (depends on network architecture/num of pooling operations)
        3. We use the final patch size as inference patch size

        Minimal Patch Size: minimal patch size that does result in 1x1x1 vector in bottleneck (depends on network architecture/num of pooling operations)
        Patch Size Steps: we take the minimal possible patch size update (only even integer shapes in all network stages are allowed in network processing)
        Maximal Patch Size: we take the same patch size as standard nnUNet planning (nnUNet maximizes the patch size that can fit with a batch size of 2 into a GPU memory of 11GB)
        """

        self.on_train_start()
        self.initialized = False

        self.print_to_log_file(
            '######################### Progressive Growing of Patchsize Training Config #########################')
        self.print_to_log_file('Original patch size: ' + str(self.configuration_manager.patch_size))
        self.print_to_log_file('Original batch size: ' + str(self.configuration_manager.batch_size))

        num_pool_per_axis = np.sum(np.array(self.configuration_manager.pool_op_kernel_sizes) == 2,
                                   axis=0).tolist()  # get number of pooling operations per axis

        self.print_to_log_file('num_pool_per_axis defines smallest processable patch size: ' + str(num_pool_per_axis))
        self.min_patch_size = np.array(
            [2 ** (num_pool_per_axis[0]), 2 ** (num_pool_per_axis[1]), 2 ** (num_pool_per_axis[2])])
        self.print_to_log_file(
            'Minimal possible patch size and minimal possible patch size increments: ' + str(self.min_patch_size))
        self.num_pool_per_axis = num_pool_per_axis
        self.stage = 0

        # plan patch size scheduler: which patch size increments
        self.plan_batch_size()
        self.min_patch_size = self.patch_sizes[0]

        self.print_to_log_file('Minimal USED patch size: ' + str(self.min_patch_size))

        num_stages = np.ceil(
            (self.original_patch_size[0] - self.min_patch_size[0]) / (2 ** num_pool_per_axis[0])) + np.ceil(
            (self.original_patch_size[1] - self.min_patch_size[1]) / (2 ** num_pool_per_axis[1])) + np.ceil(
            (self.original_patch_size[2] - self.min_patch_size[2]) / (2 ** num_pool_per_axis[2])) + 1
        self.print_to_log_file('Number of different patchsize phases : ' + str(num_stages))
        self.print_to_log_file(
            '######################### Progressive Growing of Patchsize Training Config #########################')

        if self.current_epoch != 0:
            # case of continuing network training
            print("continue training: from epoch: " + str(self.current_epoch))

            # Reproduce the stage a run from scratch has at this epoch. Epoch 0 starts stage 0 without an
            # increment (see the `not self.initialized` branch below), and a boundary at current_epoch itself is
            # handled by the `elif` in the epoch loop, so only boundaries in [1, current_epoch) count here.
            epochs_per_stage = int(self.num_epochs / num_stages)
            for completed_epoch in range(1, self.current_epoch):
                if ((completed_epoch % epochs_per_stage) == 0):
                    self.stage = self.stage + 1
            self.stage = min(self.stage, len(self.patch_sizes) - 1)

            print("continue with stage: " + str(self.stage))
            # increase patch size in minimal possible steps, for each patchsize-phase same number of epochs

            self.patch_size = self.patch_sizes[self.stage]
            self.batch_size = self.batch_sizes[self.stage]

            self.configuration_manager.set_patch_size(self.patch_size)
            self.print_to_log_file('New Patch Size : ' + str(self.patch_size))

            self.configuration_manager.set_batch_size(self.batch_size)
            self.print_to_log_file('New Batch Size : ' + str(self.batch_size))
            _finish_augmenter(getattr(self, 'dataloader_train_cur_patch_size', None))
            _finish_augmenter(getattr(self, 'dataloader_val_max_patch_size', None))
            self.dataloader_train_cur_patch_size, self.dataloader_val_max_patch_size = self.get_dataloaders()

            self.initialized = True
        else:
            print("Training from scratch")

        for epoch in range(self.current_epoch, self.num_epochs):
            if not self.initialized:
                # initialize training with smallest possible patchsize (depends on num of pooling operations)

                self.patch_size = self.min_patch_size
                self.print_to_log_file('Current patchsize : ' + str(self.patch_size))
                self.configuration_manager.set_patch_size(self.patch_size)
                self.batch_size = self.batch_sizes[self.stage]
                self.configuration_manager.set_batch_size(self.batch_size)
                self.print_to_log_file('Current batchsize : ' + str(self.batch_size))
                _finish_augmenter(getattr(self, 'dataloader_train_cur_patch_size', None))
                self.dataloader_train_cur_patch_size, unused_val_loader = self.get_dataloaders()
                _finish_augmenter(unused_val_loader)
                # Maximal Patch Size Validation
                self.patch_size = self.original_patch_size
                self.configuration_manager.set_patch_size(self.patch_size)
                self.batch_size = self.original_batch_size
                self.configuration_manager.set_batch_size(self.batch_size)
                self.dataloader_train_max_patch_size, self.dataloader_val_max_patch_size = self.get_dataloaders()
                # the max-patch-size train loader is never iterated: do not keep its workers alive
                _finish_augmenter(self.dataloader_train_max_patch_size)
                self.initialized = True

                self.patch_size = self.min_patch_size

            elif ((self.current_epoch % int(self.num_epochs / num_stages)) == 0):

                self.stage = self.stage + 1

                if self.stage == len(self.patch_sizes):
                    self.stage = self.stage - 1

                # increase patch size in minimal possible steps, for each patchsize-phase around same number of epochs (1000 epochs / number of possible patch sizes)
                # final maximal patch size is trained for residuals (1000 epochs / number of possible patch sizes + 1000 epochs % number of possible patch sizes)

                self.patch_size = self.patch_sizes[self.stage]
                current_patch_size = self.patch_size
                self.batch_size = self.batch_sizes[self.stage]

                self.configuration_manager.set_patch_size(self.patch_size)
                self.print_to_log_file("Starting a new patch size phase!")
                self.print_to_log_file('New Patch Size : ' + str(self.patch_size))

                self.configuration_manager.set_batch_size(self.batch_size)
                self.print_to_log_file('New Batch Size : ' + str(self.batch_size))
                _finish_augmenter(getattr(self, 'dataloader_train_cur_patch_size', None))
                self.dataloader_train_cur_patch_size, unused_val_loader = self.get_dataloaders()
                _finish_augmenter(unused_val_loader)

            # training process: train on progressive patchsize
            self.on_epoch_start()
            self.on_train_epoch_start()
            train_outputs = []
            for batch_id in range(int(self.num_iterations_per_epoch)):
                train_outputs.append(self.train_step(next(self.dataloader_train_cur_patch_size)))
            self.on_train_epoch_end(train_outputs)

            # validation process: evaluate current weights on final maximal patchsize
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for batch_id in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(self.validation_step(next(self.dataloader_val_max_patch_size)))
            self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()

        # test model on test split
        self.configuration_manager.set_patch_size(self.original_patch_size)
        self.configuration_manager.set_batch_size(self.original_batch_size)
        self.on_train_end()

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # this potentially can help handling very large numbers of files opened. could be helpful for extremely large batch sizes (>1000)
        os.environ["nnUNet_keep_files_open"] = "True"

        super().__init__(plans, configuration, fold, dataset_json, device)

        # original value of oversample_foreground_percent=0.33 is overwritten to 0.5, as nnU-Net falls back to a oversample_foreground_percent=0.5 for batchsize=2 (one forced foreground patch and one random/background patch)
        # to ensure a smooth class balance trajectory, we keep it oversample_foreground_percent=0.5 throughout the whole training
        # set after super().__init__(), which resets it to 0.33
        self.oversample_foreground_percent = 0.5

        self.original_patch_size = self.configuration_manager.patch_size
        self.original_batch_size = self.configuration_manager.batch_size

        ### Some hyperparameters for you to fiddle with
        self.initial_lr = 1e-2
        self.weight_decay = 3e-5
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50
        self.num_epochs = 1000
        self.current_epoch = 0

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent(nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # this potentially can help handling very large numbers of files opened. could be helpful for extremely large batch sizes (>1000)
        os.environ["nnUNet_keep_files_open"] = "True"

        super().__init__(plans, configuration, fold, dataset_json, device)

        # original value of oversample_foreground_percent=0.33 is overwritten to 0.5, as nnU-Net falls back to a oversample_foreground_percent=0.5 for batchsize=2 (one forced foreground patch and one random/background patch)
        # to ensure a smooth class balance trajectory, we keep it oversample_foreground_percent=0.5 throughout the whole training
        # set after super().__init__(), which resets it to 0.33
        self.oversample_foreground_percent = 0.5

        self.original_patch_size = self.configuration_manager.patch_size
        self.original_batch_size = self.configuration_manager.batch_size

        ### Some hyperparameters for you to fiddle with
        self.initial_lr = 1e-2
        self.weight_decay = 3e-5
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1
        self.num_epochs = 1000
        self.current_epoch = 0

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent(nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        # this potentially can help handling very large numbers of files opened. could be helpful for extremely large batch sizes (>1000)
        os.environ["nnUNet_keep_files_open"] = "True"

        super().__init__(plans, configuration, fold, dataset_json, device)

        # original value of oversample_foreground_percent=0.33 is overwritten to 0.5, as nnU-Net falls back to a oversample_foreground_percent=0.5 for batchsize=2 (one forced foreground patch and one random/background patch)
        # to ensure a smooth class balance trajectory, we keep it oversample_foreground_percent=0.5 throughout the whole training
        # set after super().__init__(), which resets it to 0.33
        self.oversample_foreground_percent = 0.5

        self.original_patch_size = self.configuration_manager.patch_size
        self.original_batch_size = self.configuration_manager.batch_size

        ### Some hyperparameters for you to fiddle with
        self.initial_lr = 1e-2
        self.weight_decay = 3e-5
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 1
        self.num_epochs = 1000
        self.current_epoch = 0


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_NoMirroring(nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

from nnunetv2.training.nnUNetTrainer.variants.loss.nnUNetTrainer_presentClassDice import PresentClassDiceMixin

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_PresentClassDice_10Percent(
        PresentClassDiceMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    """PGPS (Performance) with the Dice averaged over the classes present in the ground truth only
    (classes='present' of mmsegmentation's Lovasz loss), so that the Dice weight of the present classes does not
    shrink with the number of absent classes in the small-patch stages. batch_dice from the plans, CE unchanged."""

class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_PresentClassDice(
        PresentClassDiceMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """PGPS (Performance) with the Dice averaged over the classes present in the ground truth only
    (classes='present' of mmsegmentation's Lovasz loss), so that the Dice weight of the present classes does not
    shrink with the number of absent classes in the small-patch stages. batch_dice from the plans, CE unchanged."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_Start16x64x64(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """
    PGPS (Efficiency, constant batch size) starting at a 16 x 64 x 64 patch instead of the minimal processable one.
    Made for BTCV (Dataset011, patch size 48 x 192 x 192, pooling [3, 5, 5]: minimal patch and step 8 x 32 x 32): the
    curriculum skips the stages below 16 x 64 x 64 and grows from there in the usual steps (13 instead of 16 stages).
    Counterpart of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_Start16x64x64.
    """
    start_patch_size = (16, 64, 64)


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_Start16x64x64_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_Start16x64x64):
    """Short debug run, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_Start16x64x64_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1



from nnunetv2.training.nnUNetTrainer.variants.network_architecture.nnUNetTrainer_LayerNorm import FullLayerNormMixin


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_FullLayerNorm(
        FullLayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency):
    """
    PGPS (Efficiency) with full LayerNorm (over channels and voxels of each sample) instead of InstanceNorm
    (nnUNetTrainer_LayerNorm.py): the 1 x 1 x 1 bottleneck of the smallest patches still has C values per statistic.
    Baseline: nnUNetTrainer_FullLayerNorm.
    """


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_FullLayerNorm_1Percent(
        FullLayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_1Percent):
    """Short debug run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_FullLayerNorm."""


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_FullLayerNorm_10Percent(
        FullLayerNormMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_10Percent):
    """10 % run of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_FullLayerNorm."""
