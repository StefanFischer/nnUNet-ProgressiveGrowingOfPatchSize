from typing import Union, Tuple, List

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetBaseDataset
from nnunetv2.utilities.label_handling.label_handling import LabelManager


class nnUNetDataLoaderSemiSupervised(nnUNetDataLoader):
    """
    Batch composition for semi-supervised training. Samples alternate between two types:
      - even batch positions (0, 2, ...): a LABELED case with a forced foreground patch
      - odd batch positions (1, 3, ...): a case drawn from the union of labeled and unlabeled cases with a uniformly
        random patch location

    `data` must contain both labeled and unlabeled cases. Unlabeled cases are stored with segmentations that consist
    entirely of the ignore label (see DefaultPreprocessor.run_case_unlabeled), so the rest of the pipeline
    (augmentation, deep supervision targets, loss masking) works unchanged.

    p_unlabeled: probability with which the odd positions draw an unlabeled case. None (default) = uniform over the
    union, i.e. p_unlabeled = n_unlabeled / (n_labeled + n_unlabeled).
    """

    def __init__(self,
                 data: nnUNetBaseDataset,
                 batch_size: int,
                 patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
                 final_patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
                 label_manager: LabelManager,
                 labeled_identifiers: List[str],
                 unlabeled_identifiers: List[str],
                 p_unlabeled: Union[float, None] = None,
                 pad_sides: Union[List[int], Tuple[int, ...]] = None,
                 transforms=None):
        super().__init__(data, batch_size, patch_size, final_patch_size, label_manager,
                         oversample_foreground_percent=0.5, sampling_probabilities=None, pad_sides=pad_sides,
                         probabilistic_oversampling=False, transforms=transforms)
        assert batch_size >= 2, 'semi-supervised data loader needs a batch size of at least 2 (one labeled ' \
                                'foreground patch + one patch from labeled/unlabeled union)'
        assert len(labeled_identifiers) > 0, 'need at least one labeled case'
        ids = set(data.identifiers)
        assert all(i in ids for i in labeled_identifiers) and all(i in ids for i in unlabeled_identifiers)
        self.labeled_identifiers = list(labeled_identifiers)
        self.unlabeled_identifiers = list(unlabeled_identifiers)
        self.union_identifiers = self.labeled_identifiers + self.unlabeled_identifiers
        self.p_unlabeled = p_unlabeled

    def _random_bbox(self, data_shape) -> Tuple[List[int], List[int]]:
        # same bounds as nnUNetDataLoader.get_bbox, but always uniformly random (also if there is an ignore label)
        need_to_pad = self.need_to_pad.copy()
        dim = len(data_shape)
        for d in range(dim):
            if need_to_pad[d] + data_shape[d] < self.patch_size[d]:
                need_to_pad[d] = self.patch_size[d] - data_shape[d]
        lbs = [- need_to_pad[i] // 2 for i in range(dim)]
        ubs = [data_shape[i] + need_to_pad[i] // 2 + need_to_pad[i] % 2 - self.patch_size[i] for i in range(dim)]
        bbox_lbs = [np.random.randint(lbs[i], ubs[i] + 1) for i in range(dim)]
        bbox_ubs = [bbox_lbs[i] + self.patch_size[i] for i in range(dim)]
        return bbox_lbs, bbox_ubs

    def _sample_union_identifier(self) -> str:
        if self.p_unlabeled is None or len(self.unlabeled_identifiers) == 0:
            return self.union_identifiers[np.random.randint(len(self.union_identifiers))]
        if np.random.uniform() < self.p_unlabeled:
            return self.unlabeled_identifiers[np.random.randint(len(self.unlabeled_identifiers))]
        return self.labeled_identifiers[np.random.randint(len(self.labeled_identifiers))]

    def sample_keys(self):
        keys, force_fg = [], []
        for j in range(self.batch_size):
            if j % 2 == 0:
                keys.append(self.labeled_identifiers[np.random.randint(len(self.labeled_identifiers))])
                force_fg.append(True)
            else:
                keys.append(self._sample_union_identifier())
                force_fg.append(False)
        return keys, force_fg

    def generate_train_batch(self):
        selected_keys, force_fg_list = self.sample_keys()
        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)

        for j, (i, force_fg) in enumerate(zip(selected_keys, force_fg_list)):
            data, seg, seg_prev, properties = self._data.load_case(i)
            shape = data.shape[1:]
            if force_fg:
                bbox_lbs, bbox_ubs = self.get_bbox(shape, True, properties['class_locations'])
            else:
                bbox_lbs, bbox_ubs = self._random_bbox(shape)
            bbox = [[a, b] for a, b in zip(bbox_lbs, bbox_ubs)]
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
