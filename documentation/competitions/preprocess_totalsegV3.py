#!/usr/bin/env python3
"""
Convert the TotalSegmentator CT dataset (already at 1.5 mm isotropic) into an
nnU-Net v2 raw dataset, with ALL classes merged into one multi-label map.
Nothing is resampled: CTs are copied unchanged, masks are merged on the CT grid.

Expected input layout (official Zenodo release):
    <totalseg_root>/
        meta.csv                      # columns incl. image_id and split (train/val/test)
        s0000/
            ct.nii.gz
            segmentations/
                adrenal_gland_left.nii.gz
                aorta.nii.gz
                ...                   # one binary mask per class
        s0001/
        ...

Output:
    $nnUNet_raw/DatasetXXX_TotalSegmentatorAll/
        imagesTr/sXXXX_0000.nii.gz
        labelsTr/sXXXX.nii.gz
        imagesTs/sXXXX_0000.nii.gz    # official test split
        labelsTs/sXXXX.nii.gz
        dataset.json
        class_mapping.json            # label id -> class name
        splits_official.json          # official train/val as a single nnU-Net fold

Example:
    python totalseg_to_nnunet.py \
        --input /data/Totalsegmentator_dataset_v3 \
        --output_root $nnUNet_raw \
        --dataset_id 501 --num_workers 16 \
        --label_json dataset_totalsegmentatorV3.json
"""

import argparse
import csv
import json
import os
import shutil
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk


# ----------------------------------------------------------------------------
# Metadata / class discovery
# ----------------------------------------------------------------------------
def read_meta(meta_path: Path) -> dict:
    """Return {image_id: split}. Handles ';' or ',' separated meta.csv."""
    if not meta_path.is_file():
        return {}
    with open(meta_path, newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") > sample.count(",") else ","
        reader = csv.DictReader(f, delimiter=delim)
        out = {}
        for row in reader:
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            if "image_id" in row and "split" in row:
                out[row["image_id"]] = row["split"].lower()
    return out


def find_subjects(root: Path) -> list:
    return sorted(
        p.name for p in root.iterdir()
        if p.is_dir() and (p / "ct.nii.gz").is_file() and (p / "segmentations").is_dir()
    )


def mask_stem(p: Path) -> str:
    name = p.name
    for ext in (".nii.gz", ".nii"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return p.stem


def discover_classes(root: Path, subjects: list) -> list:
    """Union of mask names over all subjects, sorted alphabetically."""
    classes = set()
    for s in subjects:
        for p in (root / s / "segmentations").iterdir():
            if p.name.endswith((".nii.gz", ".nii")):
                classes.add(mask_stem(p))
    return sorted(classes)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def same_geometry(a: sitk.Image, b: sitk.Image, tol=1e-3) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), atol=tol)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=tol)
        and np.allclose(a.GetDirection(), b.GetDirection(), atol=tol)
    )


# ----------------------------------------------------------------------------
# Per-case conversion (no resampling: volumes are already at target spacing)
# ----------------------------------------------------------------------------
def convert_case(subject, root, class_map, out_img_dir, out_lbl_dir, expected_spacing,
                 skip_existing):
    seg_dir = root / subject / "segmentations"
    ct_path = root / subject / "ct.nii.gz"
    out_img = out_img_dir / f"{subject}_0000.nii.gz"
    out_lbl = out_lbl_dir / f"{subject}.nii.gz"
    if skip_existing and out_img.is_file() and out_lbl.is_file():
        return subject, "skipped", 0, [], []

    try:
        ct = sitk.ReadImage(str(ct_path))
        warnings = []
        if expected_spacing and not np.allclose(ct.GetSpacing(), expected_spacing, atol=1e-3):
            warnings.append(f"spacing {tuple(round(x, 4) for x in ct.GetSpacing())}")

        lbl_dtype = np.uint8 if max(l for l, _ in class_map) < 256 else np.uint16
        merged = np.zeros(sitk.GetArrayViewFromImage(ct).shape, dtype=lbl_dtype)
        missing, n_overlap = [], 0
        for lab, cname in class_map:
            p = seg_dir / f"{cname}.nii.gz"
            if not p.is_file():
                missing.append(cname)
                continue
            m_img = sitk.ReadImage(str(p))
            if not same_geometry(m_img, ct):
                raise ValueError(f"mask '{cname}' does not match CT geometry")
            m = sitk.GetArrayViewFromImage(m_img) > 0
            n_overlap += int(np.count_nonzero(m & (merged > 0)))
            merged[m] = lab

        lbl = sitk.GetImageFromArray(merged)
        lbl.CopyInformation(ct)
        sitk.WriteImage(lbl, str(out_lbl), useCompression=True)
        shutil.copyfile(ct_path, out_img)   # image is used unchanged
        return subject, "ok", n_overlap, missing, warnings
    except Exception as e:  # keep the pool alive, report at the end
        return subject, f"error: {e!r}", 0, [], []


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path, help="TotalSegmentator dataset root")
    ap.add_argument("--output_root", type=Path, default=os.environ.get("nnUNet_raw"),
                    help="nnU-Net raw folder (default: $nnUNet_raw)")
    ap.add_argument("--dataset_id", type=int, default=501)
    ap.add_argument("--dataset_name", default="TotalSegmentatorAll")
    ap.add_argument("--expected_spacing", type=float, default=1.5,
                    help="warn if a CT is not at this isotropic spacing (mm); 0 disables the check")
    ap.add_argument("--test_handling", choices=["imagesTs", "train", "drop"], default="imagesTs",
                    help="what to do with the official test split")
    ap.add_argument("--label_json", type=Path, default=None,
                    help="dataset.json-style file whose 'labels' dict fixes class name -> id "
                         "(other keys, e.g. overwrite_image_reader_writer, are carried over)")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    if args.output_root is None:
        sys.exit("Set --output_root or the nnUNet_raw environment variable.")

    root = args.input
    subjects = find_subjects(root)
    if not subjects:
        sys.exit(f"No subjects with ct.nii.gz + segmentations/ found in {root}")

    split = read_meta(root / "meta.csv")
    if not split:
        print("WARNING: no usable meta.csv found -> all subjects go to imagesTr")

    on_disk = set(discover_classes(root, subjects))
    template = {}
    if args.label_json:
        template = json.loads(args.label_json.read_text())
        labels = {k: int(v) for k, v in template["labels"].items()}
        if labels.get("background") != 0:
            sys.exit("label_json must map 'background' to 0")
        class_map = sorted((v, k) for k, v in labels.items() if k != "background")
        ids = [l for l, _ in class_map]
        if len(set(ids)) != len(ids):
            sys.exit("label_json contains duplicate label ids")
        if ids != list(range(1, len(ids) + 1)):
            print("WARNING: label ids are not consecutive 1..N (nnU-Net expects consecutive ids)")
        not_on_disk = sorted(k for _, k in class_map if k not in on_disk)
        not_in_json = sorted(on_disk - {k for _, k in class_map})
        if not_on_disk:
            print(f"WARNING: {len(not_on_disk)} classes in label_json have no mask file in any "
                  f"subject (will be empty): {', '.join(not_on_disk)}")
        if not_in_json:
            print(f"WARNING: {len(not_in_json)} mask names on disk are NOT in label_json "
                  f"(ignored): {', '.join(not_in_json)}")
    else:
        class_map = list(enumerate(sorted(on_disk), start=1))
    print(f"{len(subjects)} subjects, {len(class_map)} classes")

    ds_dir = args.output_root / f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    dirs = {k: ds_dir / k for k in ("imagesTr", "labelsTr", "imagesTs", "labelsTs")}
    for k in ("imagesTr", "labelsTr"):
        dirs[k].mkdir(parents=True, exist_ok=True)

    train_ids, val_ids, test_ids = [], [], []
    for s in subjects:
        sp = split.get(s, "train")
        (test_ids if sp == "test" else val_ids if sp == "val" else train_ids).append(s)

    jobs = [(s, "Tr") for s in train_ids + val_ids]
    if args.test_handling == "train":
        jobs += [(s, "Tr") for s in test_ids]
    elif args.test_handling == "imagesTs":
        dirs["imagesTs"].mkdir(parents=True, exist_ok=True)
        dirs["labelsTs"].mkdir(parents=True, exist_ok=True)
        jobs += [(s, "Ts") for s in test_ids]

    results = []
    for part in ("Tr", "Ts"):
        subj = [s for s, p in jobs if p == part]
        if not subj:
            continue
        fn = partial(convert_case, root=root, class_map=class_map,
                     out_img_dir=dirs[f"images{part}"], out_lbl_dir=dirs[f"labels{part}"],
                     expected_spacing=(args.expected_spacing,) * 3 if args.expected_spacing else None,
                     skip_existing=args.skip_existing)
        with Pool(args.num_workers) as pool:
            for i, res in enumerate(pool.imap_unordered(fn, subj), 1):
                results.append(res)
                s, status, ov, miss, warn = res
                msg = f"[{part} {i}/{len(subj)}] {s}: {status}"
                if ov:
                    msg += f" | {ov} overlapping voxels (later class wins)"
                if miss:
                    msg += f" | {len(miss)} masks missing"
                if warn:
                    msg += " | WARNING " + ", ".join(warn)
                print(msg, flush=True)

    errors = [r for r in results if r[1].startswith("error")]
    off_spacing = [r[0] for r in results if r[4]]
    n_train = len(list(dirs["labelsTr"].glob("*.nii.gz")))

    labels = {"background": 0}
    labels.update({c: i for i, c in class_map})
    dataset_json = {
        "channel_names": {"0": "CT"},           # 'CT' -> nnU-Net uses CT normalization
        "file_ending": ".nii.gz",
        "name": args.dataset_name,
        "description": f"TotalSegmentator, all {len(class_map)} classes, "
                       f"{args.expected_spacing} mm isotropic",
        "reference": "Wasserthal et al., TotalSegmentator, Radiol AI 2023",
        "licence": "CC BY 4.0",
    }
    dataset_json.update(template)               # keep keys from label_json (reader/writer etc.)
    dataset_json["labels"] = labels
    dataset_json["numTraining"] = n_train
    (ds_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2))
    (ds_dir / "class_mapping.json").write_text(
        json.dumps({i: c for c, i in labels.items()}, indent=2))

    # Official train/val as a single fold (copy to nnUNet_preprocessed/... as splits_final.json)
    ok = {r[0] for r in results if not r[1].startswith("error")}
    tr = sorted(s for s in train_ids if s in ok)
    va = sorted(s for s in val_ids if s in ok)
    if args.test_handling == "train":
        tr += sorted(s for s in test_ids if s in ok)
    if va:
        (ds_dir / "splits_official.json").write_text(json.dumps([{"train": tr, "val": va}], indent=2))

    print(f"\nDone: {ds_dir}")
    print(f"  training cases: {n_train} | test cases: "
          f"{len(list(dirs['labelsTs'].glob('*.nii.gz'))) if dirs['labelsTs'].exists() else 0}")
    if off_spacing:
        print(f"  WARNING: {len(off_spacing)} cases not at {args.expected_spacing} mm: "
              f"{', '.join(sorted(off_spacing)[:20])}{' ...' if len(off_spacing) > 20 else ''}")
    if errors:
        print(f"  {len(errors)} cases FAILED:")
        for s, st, *_ in errors:
            print(f"    {s}: {st}")


if __name__ == "__main__":
    main()