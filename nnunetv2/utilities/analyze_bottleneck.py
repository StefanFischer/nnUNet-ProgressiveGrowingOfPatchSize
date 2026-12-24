"""
Is the deepest stage of a trained U-Net dead? Reads the checkpoints of trained models (nnUNet_results) and reports, per
fold and per encoder / decoder stage:

  * max |w| of the conv weights, and whether it is below 2^-14 (the smallest normal fp16 number), the weight test of
    "the deepest stage is dead"
  * RMS of the conv weights relative to a fresh initialization, next to what weight decay alone would leave of it
    ("pure decay": the shrinkage of a weight that gets no gradient, from the training settings in debug.json and the
    poly LR schedule). A conv weight in front of an instance norm is scale invariant, so its size says nothing about
    what the stage computes, but staying above pure decay shows that a gradient reaches it
  * the "gates" of a plain U-Net, which are not scale invariant: mean |gamma| of the last norm of each stage (init 1)
    and the RMS of the decoder's transposed convs relative to a fresh initialization. When these shrink towards pure
    decay, the stage's output no longer reaches the decoder

With --ablate it also runs the functional test: Dice on the fold's validation cases (preprocessed space, no mirroring)
with the output of an encoder stage intact and set to zero. If zeroing the bottleneck changes nothing, the network does
not use it, whatever its weights look like. This needs nnUNet_preprocessed and is best run on a GPU.

usage:
    python -m nnunetv2.utilities.analyze_bottleneck MODEL_FOLDER [MODEL_FOLDER ...] [-f 0 1 2 3 4]
        [--checkpoint checkpoint_final] [--ablate] [--ablate_stages -1 -2] [--device cuda]

MODEL_FOLDER is a trained model folder (the one containing fold_X), absolute or relative to nnUNet_results, e.g.
    Dataset005_Prostate/nnUNetTrainer_ProgressiveGrowingOfPatchSize_Performance_SplitCrop__nnUNetPlans__3d_fullres
"""
import argparse
import math
import os
from typing import Dict, List, Optional

import numpy as np
import torch
from batchgenerators.utilities.file_and_folder_operations import load_json, join, isdir, isfile

from nnunetv2.utilities.checkpoints import load_checkpoint_file, load_network_weights

FP16_SMALLEST_NORMAL = 2.0 ** -14


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt())


def _clean(sd: dict) -> dict:
    return {k.replace('_orig_mod.', '').replace('module.', ''): v for k, v in sd.items()}


def _stages(sd: dict, part: str) -> List[int]:
    prefix = f'{part}.stages.'
    return sorted({int(k[len(prefix):].split('.')[0]) for k in sd if k.startswith(prefix)})


def _conv_weights(sd: dict, prefix: str) -> List[str]:
    return sorted(k for k in sd if k.startswith(prefix) and k.endswith('weight') and sd[k].ndim >= 3)


def _norm_weights(sd: dict, prefix: str) -> List[str]:
    return sorted(k for k in sd if k.startswith(prefix) and k.endswith('weight') and sd[k].ndim == 1 and 'norm' in k)


def pure_decay(debug: dict, epochs_done: int, momentum: float = 0.99, exponent: float = 0.9) -> Optional[float]:
    """Factor that SGD weight decay alone (coupled, with momentum) leaves of a weight after epochs_done epochs."""
    try:
        num_epochs = int(debug['num_epochs'])
        iters = int(debug['num_iterations_per_epoch'])
        lr0 = float(debug['initial_lr'])
        wd = float(debug['weight_decay'])
    except (KeyError, ValueError, TypeError):
        return None
    s = sum(iters * lr0 * (1 - e / num_epochs) ** exponent for e in range(min(epochs_done, num_epochs)))
    return math.exp(-s * wd / (1 - momentum))


def fresh_init(model_folder: str, sd: dict) -> Optional[dict]:
    """A freshly initialized network of the same plans (seeded), for the ratios to init. None if it cannot be built."""
    try:
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        plans = load_json(join(model_folder, 'plans.json'))
        configuration = os.path.basename(model_folder.rstrip('/')).split('__')[-1]
        cm = PlansManager(plans).get_configuration(configuration)
        first_conv = _conv_weights(sd, 'encoder.')[0]
        seg = sorted(k for k in sd if k.startswith('decoder.seg_layers') and k.endswith('weight'))
        torch.manual_seed(0)
        net = get_network_from_plans(cm.network_arch_class_name, cm.network_arch_init_kwargs,
                                     cm.network_arch_init_kwargs_req_import, sd[first_conv].shape[1],
                                     sd[seg[0]].shape[0] if seg else 2, allow_init=True, deep_supervision=True)
        return {k: v for k, v in net.state_dict().items()}
    except Exception as e:
        print(f'  (no fresh initialization for the ratios to init: {type(e).__name__}: {e})')
        return None


def weight_report(model_folder: str, fold: int, checkpoint: str) -> None:
    fold_dir = join(model_folder, f'fold_{fold}')
    ckpt = join(fold_dir, checkpoint + '.safetensors')
    sd = _clean(load_network_weights(ckpt, 'cpu'))
    meta = load_checkpoint_file(ckpt, 'cpu', keys=('current_epoch',))
    epoch = meta.get('current_epoch')
    debug = load_json(join(fold_dir, 'debug.json')) if isfile(join(fold_dir, 'debug.json')) else {}
    pd = pure_decay(debug, epoch) if epoch is not None else None
    init = fresh_init(model_folder, sd)

    print(f'  epoch {epoch}' + (f', pure decay (weight decay alone) leaves {pd:.4f} x init' if pd is not None else ''))
    print(f'  {"stage":<10} {"conv max|w|":>11} {"<2^-14":>6} {"conv RMS/init":>13} {"gamma":>6} {"transp.conv/init":>16}')
    enc, dec = _stages(sd, 'encoder'), _stages(sd, 'decoder')
    for part, stages in (('encoder', enc), ('decoder', dec)):
        for i in stages:
            prefix = f'{part}.stages.{i}.'
            convs = _conv_weights(sd, prefix)
            norms = _norm_weights(sd, prefix)
            if not convs:
                continue
            mx = max(float(sd[k].abs().max()) for k in convs)
            rms_ratio = ''
            if init is not None and all(k in init for k in convs):
                r = np.mean([_rms(sd[k]) / _rms(init[k]) for k in convs])
                rms_ratio = f'{r:.3f}'
            gamma = f'{float(sd[norms[-1]].float().abs().mean()):.3f}' if norms else ''
            tc = ''
            if part == 'decoder':
                k = f'decoder.transpconvs.{i}.weight'
                if k in sd:
                    tc = f'{_rms(sd[k]) / _rms(init[k]):.3f}' if init is not None and k in init else f'{_rms(sd[k]):.2e}'
            name = f'{part[:3]}.{i}' + (' (bn)' if part == 'encoder' and i == enc[-1] else '')
            print(f'  {name:<10} {mx:>11.2e} {"DEAD" if mx < FP16_SMALLEST_NORMAL else "":>6} {rms_ratio:>13} '
                  f'{gamma:>6} {tc:>16}')


def ablation_report(model_folder: str, fold: int, checkpoint: str, stages: List[int], device: str) -> None:
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

    pred = nnUNetPredictor(tile_step_size=0.5, use_mirroring=False, allow_tqdm=False, device=torch.device(device),
                           perform_everything_on_device=device.startswith('cuda'))
    pred.initialize_from_trained_model_folder(model_folder, use_folds=(fold,),
                                              checkpoint_name=checkpoint + '.safetensors')
    pred.network.load_state_dict(pred.list_of_parameters[0])
    pred.network.eval()
    pp = join(os.environ['nnUNet_preprocessed'], pred.plans_manager.dataset_name)
    val = load_json(join(pp, 'splits_final.json'))[fold]['val']
    data_folder = join(pp, pred.configuration_manager.data_identifier)
    ds = infer_dataset_class(data_folder)(data_folder, val)
    labels = list(pred.label_manager.foreground_labels)

    def dice(p, g, c):
        p, g = p == c, g == c
        return np.nan if not p.any() and not g.any() else 2 * (p & g).sum() / max(p.sum() + g.sum(), 1)

    def evaluate() -> np.ndarray:
        scores = []
        for k in val:
            data, seg = ds.load_case(k)[:2]
            with torch.no_grad():
                logits = pred.predict_sliding_window_return_logits(torch.from_numpy(np.asarray(data)).float())
            p = logits.argmax(0).cpu().numpy()
            scores.append([dice(p, np.asarray(seg)[0], c) for c in labels])
        return np.nanmean(np.array(scores, dtype=float), axis=0)

    intact = evaluate()
    # a class that is absent from every validation case and never predicted by the intact model has Dice nan; it is
    # left out of the means (of every row, so that the changes compare the same classes)
    valid = ~np.isnan(intact)

    def mean(x):
        return float(np.nanmean(x[valid])) if valid.any() else float('nan')

    skipped = f', {int((~valid).sum())} class(es) without reference left out of the means' if not valid.all() else ''
    print(f'  ablation ({len(val)} validation cases, Dice per class, no mirroring{skipped})')
    print(f'    intact            mean {mean(intact):.4f} | ' + ' '.join(f'{x:.3f}' for x in intact))
    for s in stages:
        h = pred.network.encoder.stages[s].register_forward_hook(lambda m, i, o: torch.zeros_like(o))
        try:
            zeroed = evaluate()
        finally:
            h.remove()
        n = len(pred.network.encoder.stages)
        print(f'    enc.{s % n} zeroed{" (bn)" if s % n == n - 1 else "     "}  mean {mean(zeroed):.4f} '
              f'(change {mean(zeroed) - mean(intact):+.4f}) | ' + ' '.join(f'{x:.3f}' for x in zeroed))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model_folders', nargs='+', help='trained model folders, absolute or relative to nnUNet_results')
    ap.add_argument('-f', '--folds', type=int, nargs='+', default=None, help='default: all fold_X that exist')
    ap.add_argument('--checkpoint', default='checkpoint_final', help='checkpoint name without extension')
    ap.add_argument('--ablate', action='store_true', help='also run the functional test (needs nnUNet_preprocessed)')
    ap.add_argument('--ablate_stages', type=int, nargs='+', default=[-1, -2],
                    help='encoder stages to zero, negative counts from the bottleneck (default: -1 -2)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    for folder in args.model_folders:
        folder = folder if os.path.isabs(folder) else join(os.environ['nnUNet_results'], folder)
        folds = args.folds if args.folds is not None else sorted(
            int(d[5:]) for d in os.listdir(folder) if d.startswith('fold_') and d[5:].isdigit() and isdir(join(folder, d)))
        for fold in folds:
            print(f'\n{folder}  fold {fold}')
            try:
                weight_report(folder, fold, args.checkpoint)
                if args.ablate:
                    ablation_report(folder, fold, args.checkpoint, args.ablate_stages, args.device)
            except FileNotFoundError as e:
                print(f'  skipped: {e}')


if __name__ == '__main__':
    main()
