"""
############################## PGPS-curricula comment ##############################
PGPS (Performance) with the dataloader of the published version
(https://github.com/StefanFischer/nnUNet-ProgressiveGrowingOfPatchSize/releases/tag/v2.6.2, commit 1e5ddbab):
generate_train_batch of its nnUNetDataLoader and its get_dataloaders, on top of nnU-Net 2.9.0's nnUNetDataLoader.

generate_train_batch is the release's, changed only where 2.9.0 has a different interface (marked "2.9.0:"):
load_case returns (data, seg, seg_prev) without the properties, and get_bbox takes the identifier of the loaded
patient (get_bbox(identifier, data_shape, force_fg)) instead of its class_locations, without old_crop. So the batch is
built as in the release: split-crop with the first patient giving random patches (B = 5: 3 random + 2 foreground),
each patient loaded once, the transforms applied per sample under threadpool_limits(1), and the same loader for
validation (B = 2: one random and one foreground patch). Everything else of the loader is nnU-Net 2.9.0's: patch
placement (foreground patches centered on the foreground voxel without clamping), foreground locations from
dataset.foreground_locations, 2D handling. get_dataloaders is the release's, unchanged except for the class name.
The training loop, curriculum, loss and optimizer are those of this branch's
nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance.
"""
from typing import Union, Tuple, List

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetBaseDataset, infer_dataset_class
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.label_handling.label_handling import LabelManager


class nnUNetDataLoaderPGPSRelease(nnUNetDataLoader):
    """
    nnU-Net 2.9.0's nnUNetDataLoader with the generate_train_batch of the published PGPS version (module docstring).
    Everything else (patch placement in get_bbox, oversampling, 2D handling) is nnU-Net's.
    """
    def __init__(self,
                 data: nnUNetBaseDataset,
                 batch_size: int,
                 original_batch_size: int,
                 patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
                 final_patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
                 label_manager: LabelManager,
                 oversample_foreground_percent: float = 0.0,
                 sampling_probabilities: Union[List[int], Tuple[int, ...], np.ndarray] = None,
                 pad_sides: Union[List[int], Tuple[int, ...]] = None,
                 probabilistic_oversampling: bool = False,
                 transforms=None):
        # the release's signature (original_batch_size third), so that get_dataloaders stays the release's
        super().__init__(data, batch_size, patch_size, final_patch_size, label_manager,
                         oversample_foreground_percent=oversample_foreground_percent,
                         sampling_probabilities=sampling_probabilities, pad_sides=pad_sides,
                         probabilistic_oversampling=probabilistic_oversampling, transforms=transforms)
        # used by the release's generate_train_batch
        self.original_batch_size = original_batch_size
        self.data_shape, self.seg_shape = self.determine_shapes()

    def determine_shapes(self):
        # the release's; nnU-Net 2.9.0 no longer has it, but generate_train_batch preallocates with these shapes
        # load one case
        # 2.9.0: load_case returns no properties
        data, seg, seg_prev = self._data.load_case(self._data.identifiers[0])
        num_color_channels = data.shape[0]

        data_shape = (self.batch_size, num_color_channels, *self.patch_size)
        channels_seg = seg.shape[0]
        if seg_prev is not None:
            channels_seg += 1
        seg_shape = (self.batch_size, channels_seg, *self.patch_size)
        return data_shape, seg_shape

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        # preallocate memory for data and seg
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)

        force_fg = True

        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)

            """
            ############################## PGPS-curricula comment ##############################

            here we update the batching strategy.
            default nnU-Net would create one crop/patch per patient
            this can lead to overfitting on small datasets AND also result in super expensive dataloading for very large batches
            > We create more patches/crops per patient and only load as many patients as are used for maximal patch size
            > this saves a lot of dataloading time!

            For batchsize=2 (normally used in patch-based segmentation for nnUNet) we only load 2 patients and create all crops from them
            For one patient we create only foreground patches
            For the other patient we create only background/random patches
            """

            crops_per_volume = np.ceil(self.batch_size / self.original_batch_size)
            if j % crops_per_volume == 0:
                # load only every n-th volume to reduce dataloading runtime
                # 2.9.0: load_case returns no properties; remember the identifier for the foreground locations
                data, seg, seg_prev = self._data.load_case(i)
                loaded_identifier = i
                # if old_crop we can keep old bbox
                old_crop = False
                # if new patient, we want to switch to load only foreground or only background now
                force_fg = not force_fg
            else:
                # here we keep on loading only foreground or background
                # if old_crop we can keep old bbox
                old_crop = True

            # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
            # self._data.load_case(i) (see nnUNetDataset.load_case)
            shape = data.shape[1:]

            # 2.9.0: get_bbox(identifier, data_shape, force_fg); it has no old_crop and determines the foreground classes
            # of the (same) patient again
            bbox_lbs, bbox_ubs = self.get_bbox(loaded_identifier, shape, force_fg)
            bbox = [[i, j] for i, j in zip(bbox_lbs, bbox_ubs)]

            # use ACVL utils for that. Cleaner.
            data_all[j] = crop_and_pad_nd(data, bbox, 0)

            seg_cropped = crop_and_pad_nd(seg, bbox, -1)
            if seg_prev is not None:
                seg_cropped = np.vstack((seg_cropped, crop_and_pad_nd(seg_prev, bbox, -1)[None]))
            seg_all[j] = seg_cropped

        if self.patch_size_was_2d:
            data_all = data_all[:, :, 0]
            seg_all = seg_all[:, :, 0]

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    images = []
                    segs = []
                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                    else:
                        seg_all = torch.stack(segs)
                    del segs, images
            return {'data': data_all, 'target': seg_all, 'keys': selected_keys}

        return {'data': data_all, 'target': seg_all, 'keys': selected_keys}


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ReleaseDataloader(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance):
    """PGPS (Performance) with the dataloader of the published version (module docstring)."""
    def get_dataloaders(self):
        # get_dataloaders of the release, unchanged except for the name of the dataloader class
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)

        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.configuration_manager.patch_size

        # needed for deep supervision: how much do we need to downscale the segmentation targets for the different
        # outputs?
        deep_supervision_scales = self._get_deep_supervision_scales()

        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # training pipeline
        tr_transforms = self.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes, do_dummy_2d_data_aug,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=self.label_manager.foreground_labels,
            regions=self.label_manager.foreground_regions if self.label_manager.has_regions else None,
            ignore_label=self.label_manager.ignore_label)

        # validation pipeline
        val_transforms = self.get_validation_transforms(deep_supervision_scales,
                                                        is_cascaded=self.is_cascaded,
                                                        foreground_labels=self.label_manager.foreground_labels,
                                                        regions=self.label_manager.foreground_regions if
                                                        self.label_manager.has_regions else None,
                                                        ignore_label=self.label_manager.ignore_label)

        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        dl_tr = nnUNetDataLoaderPGPSRelease(dataset_tr, self.batch_size, self.original_batch_size,
                                            initial_patch_size,
                                            self.configuration_manager.patch_size,
                                            self.label_manager,
                                            oversample_foreground_percent=self.oversample_foreground_percent,
                                            sampling_probabilities=None, pad_sides=None, transforms=tr_transforms,
                                            probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoaderPGPSRelease(dataset_val, self.batch_size, self.original_batch_size,
                                             self.configuration_manager.patch_size,
                                             self.configuration_manager.patch_size,
                                             self.label_manager,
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
            mt_gen_val = NonDetMultiThreadedAugmenter(data_loader=dl_val,
                                                      transform=None, num_processes=max(1, allowed_num_processes // 2),
                                                      num_cached=max(3, allowed_num_processes // 4), seeds=None,
                                                      pin_memory=self.device.type == 'cuda',
                                                      wait_time=0.002)
        # # let's get this party started
        _ = next(mt_gen_train)
        _ = next(mt_gen_val)
        return mt_gen_train, mt_gen_val


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ReleaseDataloader_1Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ReleaseDataloader):
    """Short debug run, as nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_1Percent."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 3
        self.num_val_iterations_per_epoch = 1


class nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ReleaseDataloader_10Percent(
        nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_ReleaseDataloader):
    """Short run with a tenth of the iterations."""
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 25
        self.num_val_iterations_per_epoch = 1
