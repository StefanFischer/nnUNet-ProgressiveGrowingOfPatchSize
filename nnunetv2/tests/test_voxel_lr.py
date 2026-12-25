import unittest

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.variants.sampling.nnUNetTrainer_ProgressiveGrowingOfPatchSize_Efficiency_VoxelLR import \
    pgps_stage_per_epoch, voxel_fraction_per_epoch, VoxelPolyLRScheduler


class TestVoxelLR(unittest.TestCase):
    def test_stage_per_epoch_matches_run_training(self):
        # BTCV: 16 stages over 1000 epochs, int(1000 / 16) = 62 epochs per stage, the last stage takes the rest
        stages = pgps_stage_per_epoch(1000, 16., 16)
        self.assertEqual(stages[0], 0)
        self.assertEqual(stages[61], 0)
        self.assertEqual(stages[62], 1)
        self.assertEqual(stages[929], 14)
        self.assertEqual(stages[930], 15)
        self.assertEqual(stages[-1], 15)

    def test_voxel_fraction(self):
        stages = [0, 0, 1, 1]
        frac = voxel_fraction_per_epoch(stages, [(1, 1, 1), (3, 1, 1)], [2, 2])
        # voxels per epoch 2, 2, 6, 6 of 16
        np.testing.assert_allclose(frac, [0, 2 / 16, 4 / 16, 10 / 16])

    def test_constant_voxels_give_nnunet_poly(self):
        # constant batch_size * prod(patch_size) (PGPS-Performance, CPS): identical to nnU-Net's epoch-based schedule
        stages = pgps_stage_per_epoch(100, 4., 4)
        frac = voxel_fraction_per_epoch(stages, [(1, 1, 8), (2, 1, 4), (2, 2, 2), (4, 2, 1)], [1, 1, 1, 1])
        np.testing.assert_allclose(frac, np.arange(100) / 100)

    def test_scheduler(self):
        opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.01)
        sched = VoxelPolyLRScheduler(opt, 0.01, 10, lambda e: None if e < 2 else 0.5)
        sched.step(1)  # curriculum not known yet: epoch fraction
        self.assertAlmostEqual(opt.param_groups[0]['lr'], 0.01 * 0.9 ** 0.9)
        sched.step(5)
        self.assertAlmostEqual(opt.param_groups[0]['lr'], 0.01 * 0.5 ** 0.9)


if __name__ == '__main__':
    unittest.main()
