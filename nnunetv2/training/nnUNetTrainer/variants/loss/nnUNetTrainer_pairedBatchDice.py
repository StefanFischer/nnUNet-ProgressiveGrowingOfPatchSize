"""
Trainers with the paired batch Dice (nnunetv2/training/loss/paired_batch_dice.py): nnU-Net's batch Dice computed per
(random patch, foreground patch) pair and averaged over the pairs, so that large objects do not dominate the Dice of
large (PGPS) batches. For a batch of one pair it is nnU-Net's batch Dice.
"""
from functools import partial

from nnunetv2.training.loss.paired_batch_dice import PairedBatchDiceLoss


class PairedBatchDiceMixin:
    """
    Uses PairedBatchDiceLoss as the Dice term, whatever batch_dice the plans say. Mix in first (before
    ChunkedLossMixin too): ``class MyTrainer_PairedBatchDice(PairedBatchDiceMixin, MyTrainer)``.
    """
    def _build_loss(self):
        assert not self.probabilistic_oversampling, \
            'The paired batch Dice pairs patches by their position in the batch, which probabilistic oversampling ' \
            'does not fix. Use the default oversampling.'
        p = self.oversample_foreground_percent  # this rank's share under DDP, the same value the dataloader gets
        if not 0 < p < 1:
            self.print_to_log_file(f'WARNING: oversample_foreground_percent is {p} on this rank, so its batches hold '
                                   f'no (random, foreground) pairs and the paired batch Dice becomes a per-sample '
                                   f'Dice here.')
        self.dice_class = partial(PairedBatchDiceLoss, oversample_foreground_percent=p)
        self.print_to_log_file(f'Dice: paired batch Dice (pairs of random and foreground patches, '
                               f'oversample_foreground_percent={p})')
        return super()._build_loss()


# the streaming-validation recipe only exists on branches with streaming inference; the mixin works without it
try:
    from nnunetv2.training.nnUNetTrainer.variants.validation.nnUNetTrainer_streamingValidation import \
        nnUNetTrainer_DASegOrd0_NoMirroring_SV
except ImportError:
    nnUNetTrainer_DASegOrd0_NoMirroring_SV = None

if nnUNetTrainer_DASegOrd0_NoMirroring_SV is not None:
    class nnUNetTrainer_DASegOrd0_NoMirroring_PairedBatchDice_SV(PairedBatchDiceMixin,
                                                                 nnUNetTrainer_DASegOrd0_NoMirroring_SV):
        """Many-class recipe with the paired batch Dice. With the default batch size of 2 this is the batch Dice of
        nnUNetTrainer_DASegOrd0_NoMirroring_BatchDice_SV (single GPU): the CPS baseline for the PGPS trainers below."""
