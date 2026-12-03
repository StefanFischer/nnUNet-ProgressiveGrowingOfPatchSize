"""
############################## PGPS-curricula comment ##############################
FLOP-matched Progressive Growing of Patch Size.

PGPS (Efficiency variant) trains with the original batch size on smaller patches for most of the training and thus
uses far fewer FLOPs than constant patch size (CPS) training. This mixin globally rescales the number of iterations per
epoch (same number for every epoch) such that the total training compute matches CPS training as closely as possible
WITHOUT EVER EXCEEDING it:

    N = floor( num_epochs * cps_iters * cps_cost_per_iter / sum_over_epochs(cost_per_iter(epoch)) )

FLOP model: nnU-Net is fully convolutional and all PGPS patch sizes are multiples of 2**num_pool per axis, so every
feature map (and thus forward + backward FLOPs, incl. deep supervision and loss) scales exactly linearly with the number
of input voxels. Cost per iteration is therefore proportional to batch_size * prod(patch_size).

This file intentionally does not import any trainer (the trainer modules monkey-patch torch.nn.functional globally).
"""
import numpy as np


class FLOPMatchedIterationsMixin:
    """
    Use as first base class: class X(FLOPMatchedIterationsMixin, nnUNetTrainer_ProgressiveGrowingOfPatchSize_...).
    Relies on the attributes set by the PGPS run_training(): patch_sizes, batch_sizes, min_patch_size,
    num_pool_per_axis, original_patch_size, original_batch_size, patch_size.
    """
    flop_matched_num_iterations = None  # int, identical for every epoch
    flop_matched_patch_sizes = None  # list[np.ndarray], patch size per epoch (for consistency checking)
    cps_num_iterations_per_epoch = None

    def _pgps_num_stages(self) -> float:
        # identical to the computation in PGPS run_training()
        return sum(
            np.ceil((self.original_patch_size[d] - self.min_patch_size[d]) / (2 ** self.num_pool_per_axis[d]))
            for d in range(len(self.original_patch_size))
        ) + 1

    def _build_flop_matched_iteration_schedule(self):
        # the configured iterations per epoch are those of the CPS reference
        self.cps_num_iterations_per_epoch = int(self.num_iterations_per_epoch)
        cps_cost_per_iter = int(self.original_batch_size) * int(np.prod(self.original_patch_size))
        total_cps = self.cps_num_iterations_per_epoch * cps_cost_per_iter * self.num_epochs

        # replicate the stage schedule of PGPS run_training() (training from scratch)
        period = int(self.num_epochs / self._pgps_num_stages())
        stage = 0
        patch_sizes, cost_per_iter_sum = [], 0
        for epoch in range(self.num_epochs):
            if epoch > 0 and epoch % period == 0:
                stage = min(stage + 1, len(self.patch_sizes) - 1)
            cost_per_iter_sum += int(self.batch_sizes[stage]) * int(np.prod(self.patch_sizes[stage]))
            patch_sizes.append(np.array(self.patch_sizes[stage]).astype(int))

        # integer floor division -> total compute never exceeds CPS
        n = total_cps // cost_per_iter_sum
        used = n * cost_per_iter_sum
        assert used <= total_cps

        self.flop_matched_num_iterations = int(n)
        self.flop_matched_patch_sizes = patch_sizes

        self.print_to_log_file('######################### FLOP-matched PGPS #########################')
        self.print_to_log_file(f'CPS reference: {self.cps_num_iterations_per_epoch} it/epoch, '
                               f'batch size {self.original_batch_size}, patch size {self.original_patch_size}')
        self.print_to_log_file(f'FLOP-matched iterations per epoch (all epochs): {n}')
        self.print_to_log_file(f'Total compute (voxels processed) PGPS / CPS: {used} / {total_cps} '
                               f'= {used / total_cps:.6f}')
        self.print_to_log_file('######################### FLOP-matched PGPS #########################')

    def on_train_epoch_start(self):
        if self.flop_matched_num_iterations is None:
            self._build_flop_matched_iteration_schedule()

        expected_ps = self.flop_matched_patch_sizes[self.current_epoch]
        if not np.array_equal(np.array(self.patch_size).astype(int), expected_ps):
            raise RuntimeError(f'FLOP-matched schedule out of sync with PGPS stage schedule at epoch '
                               f'{self.current_epoch}: training patch size {self.patch_size}, expected {expected_ps}')

        self.num_iterations_per_epoch = self.flop_matched_num_iterations
        super().on_train_epoch_start()
