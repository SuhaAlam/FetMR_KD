"""
zs_voxtell.py — MEDICAL VLM 2026 #1 (3D): VoxTell (Rokuss et al., DKFZ; CVPR 2026).
Free-text promptable 3D segmentation, trained on 62K+ CT, MRI and PET volumes, 1K+ anatomical and
pathological classes (incl. brain). Native 3D: the whole volume is segmented, no slicing.

Setup (main environment works; avoid PyTorch 2.9.x):
  pip install voxtell            # downloads the model (mrokuss/VoxTell, voxtell_v1.1) on first use
Run: python zs_voxtell.py [--quick]
Evaluation uses all axial slices (3D); same CSVs / statistics / figures as the other models.
"""
import os, sys, time
import numpy as np, pandas as pd, torch
from voxtell.inference.predictor import VoxTellPredictor
from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
from zs_common import TARGETS, ZS_ROOT, read_split, load_case, target_mask, target_metrics, METRICS, finish_split

NAME, GROUP = "VoxTell", "medical"
PROMPTS = {"whole_brain": "brain", "ventricles": "lateral ventricles", "cerebellum": "cerebellum",
           "brainstem": "brainstem", "cortical_gm": "cerebral cortex", "white_matter": "cerebral white matter",
           "deep_gm": "deep gray matter nuclei (thalamus, caudate, putamen)", "csf": "cerebrospinal fluid"}


def main(max_scans=None, splits=("test", "val")):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    predictor = VoxTellPredictor(device=device)
    io = NibabelIOWithReorient()
    out = os.path.join(ZS_ROOT, NAME); os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    data = read_split(splits)
    for split in splits:
        files = data[split][:max_scans] if max_scans else data[split]
        trows, srows, figcases, t0 = [], [], [], time.time()
        for f in files:
            vimg, _ = io.read_images([f["image"]])                       # VoxTell's own reader (RAS)
            img, lab, spacing, _ = load_case(f)                          # same RAS image/GT as all other models
            ts = time.time()
            pred = np.asarray(predictor.predict_single_image(vimg, [PROMPTS[t["key"]] for t in TARGETS])) > 0.5
            sec = time.time() - ts
            if pred.shape[1:] != lab.shape and pred.shape[1:] == lab.shape[::-1]:
                pred = pred.transpose(0, 3, 2, 1)                        # nnU-Net readers store (z, y, x)
            assert pred.shape[1:] == lab.shape, f"shape mismatch {pred.shape} vs {lab.shape}"
            rows, fig_masks = [], {}
            mid = int(np.argmax((lab > 0).sum(axis=(0, 1))))
            for i, t in enumerate(TARGETS):
                g = target_mask(lab, t)
                m = target_metrics(pred[i], g, spacing)
                if m is None:
                    continue
                m.update(model=NAME, group=GROUP, mode="text", split=split, scan=f["scan"], subject=f["subject"],
                         ga=f["ga"], target=t["key"]); rows.append(m)
                fig_masks[t["key"]] = (np.rot90(g[:, :, mid]), np.rot90(pred[i][:, :, mid]))
            r = pd.DataFrame(rows); trows += rows
            s = dict(model=NAME, group=GROUP, mode="text", split=split, scan=f["scan"], subject=f["subject"],
                     ga=f["ga"], n_slices=lab.shape[2], seconds=sec)
            for mm in METRICS:
                s[mm + "_mean"] = r[mm].mean()
            s["n_missed"] = int(r.missed.sum()); srows.append(s)
            sl = np.rot90(img[:, :, mid]); lo, hi = np.percentile(sl[sl > 0], [0.5, 99.5]) if (sl > 0).any() else (0, 1)
            g8 = (np.clip((sl - lo) / (hi - lo + 1e-6), 0, 1) * 255).astype(np.uint8)
            figcases.append(dict(rgb=np.stack([g8] * 3, -1), scan=f["scan"], ga=f["ga"], masks=fig_masks))
            print(f"[{split}] {f['scan']:10s} GA {f['ga']:5.2f}  mean Dice {s['dice_mean']:.3f}  ({sec:.0f} s)", flush=True)
        finish_split(NAME, GROUP, "text", split, TARGETS, trows, srows, figcases, out, t0, slice_step=1)


if __name__ == "__main__":
    main(**(dict(max_scans=2, splits=("test",)) if "--quick" in sys.argv else {}))
