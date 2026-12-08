"""
Dice averaged over the classes present in the ground truth only (nnunetv2/training/loss/present_class_dice.py).
"""
from nnunetv2.training.loss.present_class_dice import PresentClassDiceLoss


class PresentClassDiceMixin:
    """
    Swaps the Dice that nnUNetTrainer._build_loss instantiates for PresentClassDiceLoss; batch_dice still comes from
    the plans and the cross entropy is unchanged. A class attribute like ChunkedLossMixin's, so it composes with any
    trainer. Mix in first (before ChunkedLossMixin too, so that its Dice wins):
    ``class MyTrainer_PresentClassDice(PresentClassDiceMixin, MyTrainer)``.
    """
    dice_class = PresentClassDiceLoss
