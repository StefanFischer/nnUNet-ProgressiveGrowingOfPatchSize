import unittest

import numpy as np

from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_ClampFGBBox import \
    clamp_bbox_lbs


def _bounds(shape, patch, ntp):
    ntp = np.array(ntp).copy()
    for d in range(len(shape)):
        if ntp[d] + shape[d] < patch[d]:
            ntp[d] = patch[d] - shape[d]
    return [-ntp[d] // 2 for d in range(len(shape))], \
        [shape[d] + ntp[d] // 2 + ntp[d] % 2 - patch[d] for d in range(len(shape))], ntp


class TestClampFGBBox(unittest.TestCase):
    def test_foreground_patch_in_bounds_and_contains_voxel(self):
        rng = np.random.default_rng(0)
        for _ in range(20000):
            shape = rng.integers(1, 200, 3)
            final = rng.integers(1, 160, 3)
            initial = final + rng.integers(0, 60, 3)
            ntp0 = initial - final
            voxel = [int(rng.integers(0, s)) for s in shape]
            lbs = clamp_bbox_lbs([voxel[d] - initial[d] // 2 for d in range(3)], shape, initial, ntp0)
            lo, hi, ntp = _bounds(shape, initial, ntp0)
            for d in range(3):
                self.assertTrue(lo[d] <= lbs[d] <= hi[d])
                # the foreground voxel stays inside the (initial) patch
                self.assertTrue(lbs[d] <= voxel[d] < lbs[d] + initial[d])

    def test_random_patch_unchanged(self):
        rng = np.random.default_rng(1)
        for _ in range(5000):
            shape = rng.integers(1, 200, 3)
            final = rng.integers(1, 160, 3)
            initial = final + rng.integers(0, 60, 3)
            lo, hi, _ = _bounds(shape, initial, initial - final)
            b = [int(rng.integers(lo[d], hi[d] + 1)) for d in range(3)]
            self.assertEqual(clamp_bbox_lbs(b, shape, initial, initial - final), b)

    def test_interior_foreground_patch_unchanged(self):
        # far from the border the patch stays centred on the voxel
        b = [50 - 32, 100 - 64, 100 - 64]
        self.assertEqual(clamp_bbox_lbs(b, [100, 200, 200], [64, 128, 128], [16, 32, 32]), b)


if __name__ == '__main__':
    unittest.main()
