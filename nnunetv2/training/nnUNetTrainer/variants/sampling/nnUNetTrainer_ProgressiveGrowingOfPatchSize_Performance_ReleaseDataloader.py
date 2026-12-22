"""
############################## PGPS-curricula comment ##############################
PGPS (Performance) with the dataloader of the published version
(https://github.com/StefanFischer/nnUNet-ProgressiveGrowingOfPatchSize/releases/tag/v2.6.2, commit 1e5ddbab):
nnUNetDataLoader and get_dataloaders of nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance.py, copied and changed
only where nnU-Net 2.9.0 has a different interface. Every such change is marked with "2.9.0:".

  * load_case returns (data, seg, seg_prev) without the properties; the foreground locations are no longer in
    properties['class_locations'] but in dataset.foreground_locations (eligible_classes(identifier) and
    sample(identifier, class), coordinates without the channel axis). get_bbox therefore gets the identifier of the
    loaded patient instead of class_locations.
  * the class key for annotated voxels comes from the label manager (label_manager.annotated_classes_key), so that it
    matches the keys of the foreground location store.

Everything else is the release's code: split-crop with the first patient giving random patches (B = 5: 3 random +
2 foreground), foreground patches centered on the foreground voxel and clamped only at the lower bound, the patient
loaded once and its foreground classes reused for its further crops (old_crop), the same loader for validation
(B = 2: one random and one foreground patch), and the transforms applied per sample under threadpool_limits(1).
The training loop, curriculum, loss and optimizer are those of this branch's
nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance.
"""
import warnings
from typing import Union, Tuple, List

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.data_loader import DataLoader
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetBaseDataset, infer_dataset_class
from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance import \
    nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.label_handling.label_handling import LabelManager


class nnUNetDataLoaderPGPSRelease(DataLoader):
    """nnUNetDataLoader of the published PGPS version (module docstring)."""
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
        """
        If we get a 2D patch size, make it pseudo 3D and remember to remove the singleton dimension before
        returning the batch
        """
        super().__init__(data, batch_size, 1, None, True,
                         False, True, sampling_probabilities)

        if len(patch_size) == 2:
            final_patch_size = (1, *patch_size)
            patch_size = (1, *patch_size)
            self.patch_size_was_2d = True
        else:
            self.patch_size_was_2d = False

        # this is used by DataLoader for sampling train cases!
        self.indices = data.identifiers

        self.oversample_foreground_percent = oversample_foreground_percent
        self.final_patch_size = final_patch_size
        self.patch_size = patch_size
        self.original_batch_size = original_batch_size
        # need_to_pad denotes by how much we need to pad the data so that if we sample a patch of size final_patch_size
        # (which is what the network will get) these patches will also cover the border of the images
        self.need_to_pad = (np.array(patch_size) - np.array(final_patch_size)).astype(int)
        if pad_sides is not None:
            if self.patch_size_was_2d:
                pad_sides = (0, *pad_sides)
            for d in range(len(self.need_to_pad)):
                self.need_to_pad[d] += pad_sides[d]
        self.num_channels = None
        self.pad_sides = pad_sides
        self.data_shape, self.seg_shape = self.determine_shapes()
        self.sampling_probabilities = sampling_probabilities
        # 2.9.0: the key of the foreground location store (release: tuple([-1] + label_manager.all_labels))
        self.annotated_classes_key = label_manager.annotated_classes_key
        self.has_ignore = label_manager.has_ignore_label
        self.get_do_oversample = self._oversample_last_XX_percent if not probabilistic_oversampling \
            else self._probabilistic_oversampling
        self.transforms = transforms

    def _oversample_last_XX_percent(self, sample_idx: int) -> bool:
        """
        determines whether sample sample_idx in a minibatch needs to be guaranteed foreground
        """
        return not sample_idx < round(self.batch_size * (1 - self.oversample_foreground_percent))

    def _probabilistic_oversampling(self, sample_idx: int) -> bool:
        return np.random.uniform() < self.oversample_foreground_percent

    def determine_shapes(self):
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

    # 2.9.0: identifier (of the loaded patient) instead of class_locations; the locations come from
    # self._data.foreground_locations
    def get_bbox(self, data_shape: np.ndarray, force_fg: bool, identifier: str,
                 overwrite_class: Union[int, Tuple[int, ...]] = None, verbose: bool = False, old_crop: bool = False):
        # in dataloader 2d we need to select the slice prior to this and also modify the class_locations to only have
        # locations for the given slice
        need_to_pad = self.need_to_pad.copy()
        dim = len(data_shape)
        fg_locations = self._data.foreground_locations  # 2.9.0

        for d in range(dim):
            # if case_all_data.shape + need_to_pad is still < patch size we need to pad more! We pad on both sides
            # always
            if need_to_pad[d] + data_shape[d] < self.patch_size[d]:
                need_to_pad[d] = self.patch_size[d] - data_shape[d]

        # we can now choose the bbox from -need_to_pad // 2 to shape - patch_size + need_to_pad // 2. Here we
        # define what the upper and lower bound can be to then sample form them with np.random.randint
        lbs = [- need_to_pad[i] // 2 for i in range(dim)]
        ubs = [data_shape[i] + need_to_pad[i] // 2 + need_to_pad[i] % 2 - self.patch_size[i] for i in range(dim)]

        # if not force_fg then we can just sample the bbox randomly from lb and ub. Else we need to make sure we get
        # at least one of the foreground classes in the patch
        if not force_fg and not self.has_ignore:
            bbox_lbs = [np.random.randint(lbs[i], ubs[i] + 1) for i in range(dim)]
        else:
            if not force_fg and self.has_ignore:
                selected_class = self.annotated_classes_key
                # 2.9.0: release: len(class_locations[selected_class]) == 0
                if selected_class not in fg_locations.eligible_classes(identifier):
                    # no annotated pixels in this case. Not good. But we can hardly skip it here
                    warnings.warn('Warning! No annotated pixels in image!')
                    selected_class = None
            elif force_fg:
                if overwrite_class is not None:
                    assert overwrite_class in fg_locations.class_keys, 'desired class ("overwrite_class") does not ' \
                                                                       'have class_locations (missing key)'
                # this saves us a np.unique. Preprocessing already did that for all cases. Neat.
                # class_locations keys can also be tuple
                if not old_crop:
                    # 2.9.0: release: [i for i in class_locations.keys() if len(class_locations[i]) > 0]
                    self.eligible_classes_or_regions = list(fg_locations.eligible_classes(identifier))

                # if we have annotated_classes_key locations and other classes are present, remove the annotated_classes_key from the list
                # strange formulation needed to circumvent
                # ValueError: The truth value of an array with more than one element is ambiguous. Use a.any() or a.all()
                tmp = [i == self.annotated_classes_key if isinstance(i, tuple) else False for i in self.eligible_classes_or_regions]
                if any(tmp):
                    if len(self.eligible_classes_or_regions) > 1:
                        self.eligible_classes_or_regions.pop(np.where(tmp)[0][0])

                if len(self.eligible_classes_or_regions) == 0:
                    # this only happens if some image does not contain foreground voxels at all
                    selected_class = None
                    if verbose:
                        print('case does not contain any foreground classes')
                else:
                    selected_class = self.eligible_classes_or_regions[np.random.choice(len(self.eligible_classes_or_regions))] if \
                        (overwrite_class is None or (overwrite_class not in self.eligible_classes_or_regions)) else overwrite_class
            else:
                raise RuntimeError('lol what!?')

            if selected_class is not None:
                # 2.9.0: release: class_locations[selected_class][np.random.choice(len(...))], a uniformly drawn voxel
                # with the channel axis first. sample() draws uniformly as well, without the channel axis
                selected_voxel = fg_locations.sample(identifier, selected_class)
                # selected voxel is center voxel. Subtract half the patch size to get lower bbox voxel.
                # Make sure it is within the bounds of lb and ub
                bbox_lbs = [max(lbs[i], selected_voxel[i] - self.patch_size[i] // 2) for i in range(dim)]  # 2.9.0: [i] instead of [i + 1]
            else:
                # If the image does not contain any foreground classes, we fall back to random cropping
                bbox_lbs = [np.random.randint(lbs[i], ubs[i] + 1) for i in range(dim)]

        bbox_ubs = [bbox_lbs[i] + self.patch_size[i] for i in range(dim)]

        return bbox_lbs, bbox_ubs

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

            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, loaded_identifier, old_crop=old_crop)  # 2.9.0: identifier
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
