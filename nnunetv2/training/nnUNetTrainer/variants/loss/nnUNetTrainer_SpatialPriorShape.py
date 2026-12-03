import torch
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.cuda.amp import autocast
from scipy.ndimage import distance_transform_edt
import nibabel as nib
import os
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss, DC_and_BCE_loss
from nnunetv2.training.loss.dice import get_tp_fp_fn_tn, MemoryEfficientSoftDiceLoss



class EntropyLoss(nn.Module):
    def __init__(self):
        super(EntropyLoss, self).__init__()


    def forward(self, net_output: torch.Tensor, target: torch.Tensor, eps=1e-8):
        """
        Entropy minimization loss for unlabeled data.

        logits: Tensor (B, C, Z, Y, X)
        returns: scalar entropy loss
        """
        #net_output = net_output[1:]

        probs = F.softmax(net_output, dim=1)
        log_probs = torch.log(probs + eps)

        #print(probs.shape)

        entropy = -torch.sum(probs * log_probs, dim=1)  # (B, Z, Y, X)
        return entropy.mean()
    

class Shape_Loss(nn.Module):
    def __init__(self):
        super(Shape_Loss, self).__init__()

    def forward(self, pred_probs: torch.Tensor, t2_label_mask: torch.Tensor):
        """
        pred_probs: Softmax output from nnU-Net (B, C, H, W)
        t2_label_mask: The static T2 segmentation (B, 1, H, W)
        """
        # 2. Distance Transform Loss (Shape Prior)
        # Note: Pre-calculate DT outside the training loop for speed!
        #t2_label_mask = torch.where(t2_label_mask >= 1, 1, 0)
        pred_probs = F.softmax(pred_probs, dim=1)  # (B, C, H, W)
        
        shape_loss = []
        for label_class in range(pred_probs.shape[1]):
            t2_label_mask_class = torch.where(t2_label_mask == label_class, 1, 0)
            dt_map = distance_transform_edt(1 - t2_label_mask_class.cpu().numpy())  # (B, H, W)

            min_dt = np.min(dt_map)
            max_dt = np.max(dt_map)
            dt_map = dt_map / (max_dt + 1e-8)  # Normalize to [0, 1]
            dt_map = np.where(dt_map == 0, -1, dt_map)  
            #dt_map = dt_map / dt_map.max()  # Normalize to [0, 1]
            #dt_map = np.clip(dt_map, 0, 1)  # Clip to [0, 1]


        # save distance map for visualization as nii.gz
        #for i in range(pred_probs.shape[0]):
        #    dt_nii = nib.Nifti1Image(dt_map[i], affine=np.eye(4))
        #    nib.save(dt_nii, os.path.join("dt_maps", f"dt_map_{i}.nii.gz"))

            dt_map = torch.from_numpy(dt_map).float().to(pred_probs.device)  # (B, H, W)
            shape_loss.append((pred_probs[:, label_class] * dt_map))

        return torch.mean(torch.stack(shape_loss))
        
    
class combined_Loss(nn.Module):
    def __init__(self):
        super(combined_Loss, self).__init__()
        self.entropy_loss = EntropyLoss()
        self.shape_loss = Shape_Loss()
        self.vol_loss = VolumeConstraintLoss()

    def forward(self, net_output: torch.Tensor, t2_label_mask: torch.Tensor):
        #entropy = self.entropy_loss(net_output, t2_label_mask)
        #loc = self.loc_loss(net_output, t2_label_mask)
        shape = self.shape_loss(net_output, t2_label_mask)
        #vol = self.vol_loss(net_output, t2_label_mask)

        print("Shape_loss:", shape.item()) #, "Entropy_loss:", entropy.item(), "Loc_loss:", loc.item())
        return shape  

class VolumeConstraintLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, soft_preds, t2_prior_mask):
        """
        soft_preds: (B, C, D, H, W) - Softmax output
        t2_prior_mask: (B, 1, D, H, W) - Integer class labels (0, 1, 2...)
        """
        B, C, D, H, W = soft_preds.shape
        
        # 1. Vectorized Volume Calculation for Predictions
        # Sum across all spatial dimensions: Result shape (B, C)
        pred_vols = torch.softmax(soft_preds, dim=1)  # Ensure we have probabilities
        pred_vols = torch.sum(pred_vols, dim=(2, 3, 4))

        # 2. Vectorized Volume Calculation for Target
        # Convert integer mask to one-hot: (B, 1, D, H, W) -> (B, C, D, H, W)
        # Then sum spatial dims to get True Volumes: (B, C)
        with torch.no_grad():
            true_masks = F.one_hot(t2_prior_mask.squeeze(1).long(), num_classes=C)
            true_masks = true_masks.permute(0, 4, 1, 2, 3).float() # Move C to dim 1
            true_vols = torch.sum(true_masks, dim=(2, 3, 4))


        #print("Pred Volumes:", pred_vols)
        #print("True Volumes:", true_vols)
        #print()
        num_voxels = D * H * W * B * C
        true_vols = true_vols / num_voxels
        pred_vols = pred_vols / num_voxels

        # 3. Relative MSE Loss
        # (pred_vols - true_vols) / (true_vols + eps) is (B, C)
        # We square and mean across both Batch and Class 
        # mask out classes that are not present in the true mask to avoid division by zero issues
        mask = (true_vols > 0).float()
        rel_error = (pred_vols - true_vols) / (true_vols + self.eps)
        rel_error = rel_error * mask  # Mask out zero true volumes
        vol_loss = torch.mean(torch.abs(rel_error))

        return vol_loss


class nnUNetTrainer_SpatialPriorShape(nnUNetTrainer):
    def _build_loss(self):
        assert not self.label_manager.has_regions, "regions not supported by this trainer"
        #loss = combined_Loss() #+ RobustCrossEntropyLoss()

        if self.label_manager.has_regions:
            loss = DC_and_BCE_loss({},
                                   {'batch_dice': self.configuration_manager.batch_dice,
                                    'do_bg': True, 'smooth': 1e-5, 'ddp': self.is_ddp},
                                   use_ignore_label=self.label_manager.ignore_label is not None,
                                   dice_class=MemoryEfficientSoftDiceLoss)
        else:
            loss = DC_and_CE_loss({'batch_dice': self.configuration_manager.batch_dice,
                                   'smooth': 1e-5, 'do_bg': False, 'ddp': self.is_ddp}, {}, weight_ce=1, weight_dice=1,
                                  ignore_label=self.label_manager.ignore_label, dice_class=MemoryEfficientSoftDiceLoss)

        if self._do_i_compile():
            loss.dc = torch.compile(loss.dc)

        # we give each output a weight which decreases exponentially (division by 2) as the resolution decreases
        # this gives higher resolution outputs more weight in the loss
        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
            weights[-1] = 0

            # we don't use the lowest 2 outputs. Normalize weights so that they sum to 1
            weights = weights / weights.sum()
            # now wrap the loss
            loss = DeepSupervisionWrapper(loss, weights)
        return loss
    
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
        self.initial_lr = 1e-3 # had 1e-3 before
        self.oversample_foreground_percent = 0.33
        self.batch_size = 2
        self.enable_deep_supervision = False