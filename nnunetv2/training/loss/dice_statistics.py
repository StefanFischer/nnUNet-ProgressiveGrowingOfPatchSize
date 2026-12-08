"""
Base class for Dice losses that need nnU-Net's per-sample Dice statistics and reduce them differently.
"""
import torch

from nnunetv2.training.loss.chunked_losses import ChunkedMemoryEfficientSoftDiceLoss, _chunk_size


class PerSampleStatisticsDiceLoss(ChunkedMemoryEfficientSoftDiceLoss):
    """
    _per_sample_statistics returns the (b, c) intersect, sum_pred and sum_gt of MemoryEfficientSoftDiceLoss, computed in
    batch chunks only when one launch would exceed the int32 limit (ChunkedMemoryEfficientSoftDiceLoss), exact
    otherwise. Subclasses implement forward with their own reduction. Works with and without ChunkedLossMixin.
    """
    def _per_sample_statistics(self, x, y, loss_mask=None):
        axes = tuple(range(2, x.ndim))
        chunk = _chunk_size(x.shape[0], x[0].numel(), self.max_elements_per_chunk)
        intersect_parts, sum_pred_parts, sum_gt_parts = [], [], []
        for i in range(0, x.shape[0], chunk):
            xc = x[i:i + chunk]
            yc = y[i:i + chunk]
            mc = loss_mask[i:i + chunk] if loss_mask is not None else None

            if self.apply_nonlin is not None:
                xc = self.apply_nonlin(xc)

            with torch.no_grad():
                if xc.ndim != yc.ndim:
                    yc = yc.view((yc.shape[0], 1, *yc.shape[1:]))
                if xc.shape == yc.shape:
                    y_onehot = yc.to(torch.float32)
                else:
                    y_onehot = torch.zeros(xc.shape, device=xc.device, dtype=torch.float32)
                    y_onehot.scatter_(1, yc.long(), 1)
                if not self.do_bg:
                    y_onehot = y_onehot[:, 1:]
                sum_gt = y_onehot.sum(axes, dtype=torch.float32) if mc is None \
                    else (y_onehot * mc).sum(axes, dtype=torch.float32)

            # outside no_grad, otherwise no gradients
            xc_fg = xc[:, 1:] if not self.do_bg else xc
            if mc is None:
                intersect = (xc_fg * y_onehot).sum(axes, dtype=torch.float32)
                sum_pred = xc_fg.sum(axes, dtype=torch.float32)
            else:
                intersect = (xc_fg * y_onehot * mc).sum(axes, dtype=torch.float32)
                sum_pred = (xc_fg * mc).sum(axes, dtype=torch.float32)

            intersect_parts.append(intersect)
            sum_pred_parts.append(sum_pred)
            sum_gt_parts.append(sum_gt)
        return torch.cat(intersect_parts, 0), torch.cat(sum_pred_parts, 0), torch.cat(sum_gt_parts, 0)
