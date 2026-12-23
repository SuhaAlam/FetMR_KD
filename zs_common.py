"""
zs_common.py — shared engine for ZERO-SHOT evaluation of pretrained vision-language / foundation models
========================================================================================================
No training. Each model script only defines   predict(rgb, target, box) -> 2D bool mask
and calls run_zero_shot(). Everything else (data, slicing, metrics, statistics, figures, CSVs) is shared,
so all zero-shot models are evaluated identically.

Protocol
  * Data: CRL2025 test (36 scans) and val (18 scans) — the same split as the trained baselines.
  * 2D models see AXIAL slices (every SLICE_STEP-th slice that contains brain), converted to 8-bit RGB,
    rotated to radiological view (anterior up) and padded to a square.
  * 8 coarse TARGETS (pretrained VLMs cannot know the 32 CRL structures). CRL labels are merged:
        whole_brain, ventricles, cerebellum, brainstem, cortical_gm, white_matter, deep_gm, csf
  * mode "text": the model gets only the text prompt (true zero-shot). It runs on every evaluated slice,
    so false positives on slices without the structure count.
  * mode "oracle_box": the model gets the tight bounding box of the ground-truth structure on each slice
    where the structure exists (upper bound for box-prompted models such as SAM / MedSAM).
  * Metrics per scan x target on the stacked evaluated slices (3D): Dice (=F1), IoU, precision, recall,
    HD95, ASSD, NSD@1mm, volumetric similarity. Missed target -> Dice 0 and HD95/ASSD = image diagonal.

Outputs: ZS_ROOT/<model>/
  metrics_target_{split}.csv   one row per scan x target
  metrics_scan_{split}.csv     one row per scan (mean over targets)
  summary_{split}.csv          per target + overall: mean, SD, median, IQR, bootstrap 95% CI
  stats_{split}.csv            Spearman Dice vs GA, Kruskal-Wallis across GA groups
  figures/                     qualitative overlays (young / mid / old GA), per-target Dice box plot
  ZS_ROOT/zs_master.csv        one row per model x split (main zero-shot table)
"""
import os, re, time, json, glob, warnings
import numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage, stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

warnings.filterwarnings("ignore")

DATA_ROOT = os.environ.get("FETAL_DATA", os.path.join(os.environ.get("FETMR_ROOT", "workspace"), "Data/crl2025_split"))
MASTER_PATH = None          # few-shot package redirects the master table
ZS_ROOT   = os.environ.get("ZS_RESULTS", os.path.join(os.environ.get("FETMR_ROOT", "workspace"), "zero_shot_results"))
SLICE_STEP = int(os.environ.get("ZS_SLICE_STEP", "3"))     # every 3rd axial slice (speed); 1 = all slices

# ----------------------------------------------------------------------------- targets
# CRL-2025 tissue label IDs merged into 8 coarse targets (FeTA-style grouping).
TARGETS = [
    dict(key="whole_brain",  name="whole brain",          ids="ALL",
         prompt="fetal brain"),
    dict(key="ventricles",   name="lateral ventricles",   ids=[92, 93],
         prompt="lateral ventricles"),
    dict(key="cerebellum",   name="cerebellum",           ids=[100, 101, 131],
         prompt="cerebellum"),
    dict(key="brainstem",    name="brainstem",            ids=[94],
         prompt="brainstem"),
    dict(key="cortical_gm",  name="cortical grey matter", ids=[112, 113, 37, 38, 41, 42],
         prompt="cerebral cortex grey matter"),
    dict(key="white_matter", name="white matter",         ids=[120, 121, 118, 119, 122, 123, 91, 111, 126, 127],
         prompt="white matter"),
    dict(key="deep_gm",      name="deep grey matter",     ids=[71, 72, 73, 74, 77, 78],
         prompt="thalamus and basal ganglia"),
    dict(key="csf",          name="cerebrospinal fluid",  ids=[124, 125, 128, 129, 130],
         prompt="cerebrospinal fluid"),
]
TARGET_KEYS = [t["key"] for t in TARGETS]
TCOLORS = ["#ffffff", "#00bfff", "#a5b400", "#b76aff", "#ff5c5f", "#fae696", "#9400d3", "#88a1e6"]


def target_mask(lab, t):
    lab = np.rint(lab).astype(np.int32)
    return lab > 0 if t["ids"] == "ALL" else np.isin(lab, t["ids"])


# ----------------------------------------------------------------------------- data
def read_split(splits=("test", "val")):
    df = pd.read_csv(os.path.join(DATA_ROOT, "split.csv"))
    out = {}
    for sp in splits:
        d = df[df.split == sp].sort_values("ga_weeks")
        out[sp] = [dict(image=os.path.join(DATA_ROOT, sp, "images", os.path.basename(r.image)),
                        label=os.path.join(DATA_ROOT, sp, "labels", os.path.basename(r.label)),
                        scan=r.scan, subject=r.subject, ga=float(r.ga_weeks)) for r in d.itertuples()]
    return out


def load_case(f):
    """Image + label in RAS orientation (same as the trained baselines)."""
    im = nib.as_closest_canonical(nib.load(f["image"]))
    lb = nib.as_closest_canonical(nib.load(f["label"]))
    img = np.squeeze(np.asarray(im.dataobj, dtype=np.float32))
    lab = np.rint(np.squeeze(np.asarray(lb.dataobj))).astype(np.int32)
    spacing = tuple(float(s) for s in im.header.get_zooms()[:3])
    return img, lab, spacing, im.affine


def eval_slices(lab, step=SLICE_STEP):
    ks = [k for k in range(lab.shape[2]) if (lab[:, :, k] > 0).any()]
    return ks[::step]


class SliceView:
    """2D axial slice -> square 8-bit RGB (anterior up), and the inverse for masks."""
    def __init__(self, img_vol):
        nz = img_vol[img_vol > 0]
        self.lo, self.hi = (np.percentile(nz, 0.5), np.percentile(nz, 99.5)) if nz.size else (0, 1)
        X, Y = img_vol.shape[:2]
        self.shape2d = (X, Y)
        r = np.rot90(np.zeros((X, Y)))                       # shape after rotation
        self.S = max(r.shape)
        self.py, self.px = (self.S - r.shape[0]) // 2, (self.S - r.shape[1]) // 2
        self.rshape = r.shape

    def to_rgb(self, sl):
        a = np.clip((sl - self.lo) / (self.hi - self.lo + 1e-6), 0, 1)
        a = np.rot90(a)
        sq = np.zeros((self.S, self.S), np.float32)
        sq[self.py:self.py + a.shape[0], self.px:self.px + a.shape[1]] = a
        g = (sq * 255).astype(np.uint8)
        return np.stack([g, g, g], -1)

    def mask_to_square(self, m):
        r = np.rot90(m)
        sq = np.zeros((self.S, self.S), bool)
        sq[self.py:self.py + r.shape[0], self.px:self.px + r.shape[1]] = r
        return sq

    def mask_from_square(self, sq):
        r = sq[self.py:self.py + self.rshape[0], self.px:self.px + self.rshape[1]]
        return np.rot90(r, k=-1).astype(bool)


def bbox(mask, margin=2):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    H, W = mask.shape
    return [max(0, xs.min() - margin), max(0, ys.min() - margin), min(W - 1, xs.max() + margin), min(H - 1, ys.max() + margin)]


def largest_cc(mask):
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


# ----------------------------------------------------------------------------- metrics
def _surface(m):
    return m ^ ndimage.binary_erosion(m, structure=np.ones((3, 3, 3)), border_value=0)


def surface_metrics(p, g, spacing, tol=1.0):
    idx = np.argwhere(p | g)
    lo, hi = np.maximum(idx.min(0) - 3, 0), np.minimum(idx.max(0) + 4, p.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, g = p[sl], g[sl]
    sp, sg = _surface(p), _surface(g)
    dg = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dp = ndimage.distance_transform_edt(~sp, sampling=spacing)
    a, b = dg[sp], dp[sg]
    hd95 = max(np.percentile(a, 95), np.percentile(b, 95))
    assd = (a.sum() + b.sum()) / (len(a) + len(b))
    nsd = ((a <= tol).sum() + (b <= tol).sum()) / (len(a) + len(b))
    return float(hd95), float(assd), float(nsd)


def target_metrics(p, g, spacing):
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
    if tp + fp + fn == 0:
        return None
    diag = float(np.sqrt(sum((n * s) ** 2 for n, s in zip(p.shape, spacing))))
    if p.any() and g.any():
        hd95, assd, nsd = surface_metrics(p, g, spacing)
    else:
        hd95 = assd = diag; nsd = 0.0
    vp, vg = p.sum(), g.sum()
    return dict(dice=2 * tp / (2 * tp + fp + fn), iou=tp / (tp + fp + fn),
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn) if tp + fn else np.nan,
                hd95_mm=hd95, assd_mm=assd, nsd_1mm=nsd,
                vol_similarity=1 - abs(vp - vg) / (vp + vg) if vp + vg else np.nan,
                missed=int(g.any() and not p.any()))


METRICS = ["dice", "iou", "precision", "recall", "hd95_mm", "assd_mm", "nsd_1mm", "vol_similarity"]


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def describe(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if not len(x):
        return dict(n=0, mean=np.nan, sd=np.nan, median=np.nan, q1=np.nan, q3=np.nan, ci_low=np.nan, ci_high=np.nan)
    lo, hi = bootstrap_ci(x)
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else 0.0, median=np.median(x),
                q1=np.percentile(x, 25), q3=np.percentile(x, 75), ci_low=lo, ci_high=hi)


# ----------------------------------------------------------------------------- figures
def overlay_figure(cases, path, title):
    """cases: list of dict(rgb_slices=[(rgb, {key: (gt_sq, pred_sq)})], scan, ga). One row per case."""
    keys = ["whole_brain", "ventricles", "cerebellum", "white_matter", "cortical_gm", "csf"]
    fig, ax = plt.subplots(len(cases), len(keys) + 1, figsize=(2.6 * (len(keys) + 1), 2.8 * len(cases)), facecolor="white")
    ax = np.atleast_2d(ax)
    for r, c in enumerate(cases):
        rgb, masks = c["rgb"], c["masks"]
        ax[r, 0].imshow(rgb); ax[r, 0].set_title(f"{c['scan']} GA {c['ga']:.1f}", fontsize=8)
        for j, k in enumerate(keys, 1):
            a = ax[r, j]; a.imshow(rgb)
            if k in masks:
                g, p = masks[k]
                a.contour(g, [0.5], colors="lime", linewidths=0.8)
                a.imshow(np.ma.masked_equal(p.astype(int), 0), cmap=ListedColormap([(0, 0, 0, 0), (1, 0.2, 0.2, 1)]),
                         vmin=0, vmax=1, alpha=0.45, interpolation="nearest")
            a.set_title(k.replace("_", " "), fontsize=8)
        for a in ax[r]:
            a.axis("off")
    fig.suptitle(title + "   (green = ground truth outline, red = prediction)", fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------- main loop
def run_zero_shot(name, group, predict, mode="text", splits=("test", "val"), targets=None,
                  max_scans=None, on_slice_start=None):
    """
    name   : model name (folder in ZS_ROOT)
    group  : "general", "fetal_ultrasound" or "medical"
    predict: function(rgb_uint8[S,S,3], target_dict, box_xyxy_or_None) -> bool mask [S,S]
    mode   : "text" or "oracle_box"
    on_slice_start: optional function(rgb) called once per slice (e.g. to cache image embeddings)
    """
    targets = [t for t in TARGETS if (targets is None or t["key"] in targets)]
    out = os.path.join(ZS_ROOT, name); os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    json.dump(dict(name=name, group=group, mode=mode, slice_step=SLICE_STEP, targets=[t["key"] for t in targets],
                   prompts={t["key"]: t["prompt"] for t in targets}),
              open(os.path.join(out, "config.json"), "w"), indent=2)
    data = read_split(splits)
    for split in splits:
        files = data[split][:max_scans] if max_scans else data[split]
        trows, srows, figcases = [], [], []
        t_split = time.time()
        for fi, f in enumerate(files):
            img, lab, spacing, _ = load_case(f)
            view = SliceView(img)
            ks = eval_slices(lab)
            gts = {t["key"]: target_mask(lab, t)[:, :, ks] for t in targets}
            preds = {t["key"]: np.zeros_like(gts[t["key"]]) for t in targets}
            t0 = time.time()
            mid = len(ks) // 2
            for j, k in enumerate(ks):
                rgb = view.to_rgb(img[:, :, k])
                if on_slice_start:
                    on_slice_start(rgb)
                for t in targets:
                    g2 = view.mask_to_square(gts[t["key"]][:, :, j])
                    box = None
                    if mode == "oracle_box":
                        if not g2.any():
                            continue                       # no GT on this slice -> no prompt, no prediction
                        box = bbox(g2)
                    m = predict(rgb, t, box)
                    if m is None:
                        continue
                    preds[t["key"]][:, :, j] = view.mask_from_square(np.asarray(m, bool))
                if j == mid:
                    figcase = dict(rgb=rgb, scan=f["scan"], ga=f["ga"],
                                   masks={t["key"]: (view.mask_to_square(gts[t["key"]][:, :, j]),
                                                     view.mask_to_square(preds[t["key"]][:, :, j])) for t in targets})
            sec = time.time() - t0
            sp3 = (spacing[0], spacing[1], spacing[2] * SLICE_STEP)
            rows = []
            for t in targets:
                m = target_metrics(preds[t["key"]], gts[t["key"]], sp3)
                if m is None:
                    continue
                m.update(model=name, group=group, mode=mode, split=split, scan=f["scan"], subject=f["subject"],
                         ga=f["ga"], target=t["key"])
                rows.append(m)
            trows += rows
            r = pd.DataFrame(rows)
            s = dict(model=name, group=group, mode=mode, split=split, scan=f["scan"], subject=f["subject"], ga=f["ga"],
                     n_slices=len(ks), seconds=sec)
            for mm in METRICS:
                s[mm + "_mean"] = r[mm].mean()
            s["n_missed"] = int(r.missed.sum())
            srows.append(s)
            figcases.append(figcase)
            print(f"[{split} {fi + 1}/{len(files)}] {f['scan']:10s} GA {f['ga']:5.2f}  mean Dice {s['dice_mean']:.3f}  "
                  f"({len(ks)} slices, {sec:.0f} s)", flush=True)

        finish_split(name, group, mode, split, targets, trows, srows, figcases, out, t_split)
    print("results ->", out)


def finish_split(name, group, mode, split, targets, trows, srows, figcases, out, t_split, slice_step=None):
    """Write CSVs, statistics, figures and the master row for one split."""
    SLICE_STEP_ = SLICE_STEP if slice_step is None else slice_step
    tdf, sdf = pd.DataFrame(trows), pd.DataFrame(srows)
    tdf.to_csv(os.path.join(out, f"metrics_target_{split}.csv"), index=False)
    sdf.to_csv(os.path.join(out, f"metrics_scan_{split}.csv"), index=False)
    summ = []
    for t in targets:
        g = tdf[tdf.target == t["key"]]
        for mm in METRICS:
            summ.append(dict(target=t["key"], metric=mm, **describe(g[mm])))
    for mm in METRICS:
        summ.append(dict(target="ALL (mean of targets)", metric=mm + "_mean", **describe(sdf[mm + "_mean"])))
    pd.DataFrame(summ).to_csv(os.path.join(out, f"summary_{split}.csv"), index=False)

    st = []
    if len(sdf) >= 5:
        rho, p = stats.spearmanr(sdf.ga, sdf.dice_mean)
        st.append(dict(analysis="Spearman: mean Dice vs GA", statistic=rho, p=p, n=len(sdf)))
        grp = [g.dice_mean.values for _, g in sdf.groupby(pd.cut(sdf.ga, [0, 26, 30, 34, 99]), observed=True) if len(g) > 1]
        if len(grp) > 1:
            h, p = stats.kruskal(*grp)
            st.append(dict(analysis="Kruskal-Wallis: Dice across GA groups (<26,26-30,30-34,>=34)", statistic=h, p=p, n=len(sdf)))
    pd.DataFrame(st).to_csv(os.path.join(out, f"stats_{split}.csv"), index=False)

    # figures
    fc = sorted(figcases, key=lambda c: c["ga"])
    if fc:
        overlay_figure([fc[0], fc[len(fc) // 2], fc[-1]], os.path.join(out, "figures", f"qualitative_{split}.png"),
                       f"{name} ({mode}) — {split}")
        fig, a = plt.subplots(figsize=(8, 3.8), facecolor="white")
        a.boxplot([tdf[tdf.target == t["key"]].dice.values for t in targets])
        a.set_xticks(range(1, len(targets) + 1)); a.set_xticklabels([t["key"] for t in targets], rotation=30)
        a.set_ylim(0, 1); a.set_ylabel("Dice"); a.set_title(f"{name} ({mode}) — {split}")
        a.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig(os.path.join(out, "figures", f"dice_per_target_{split}.png"), dpi=300); plt.close(fig)

    # master row
    row = dict(model=name, group=group, mode=mode, split=split, n_scans=len(sdf), slice_step=SLICE_STEP_)
    de = describe(sdf.dice_mean)
    row.update(dice_mean=de["mean"], dice_sd=de["sd"], dice_ci_low=de["ci_low"], dice_ci_high=de["ci_high"])
    for mm in ["iou", "precision", "recall", "hd95_mm", "assd_mm", "nsd_1mm", "vol_similarity"]:
        row[mm + "_mean"] = sdf[mm + "_mean"].mean()
    for t in targets:
        row["dice_" + t["key"]] = tdf[tdf.target == t["key"]].dice.mean()
    row.update(targets_missed_total=int(sdf.n_missed.sum()), seconds_per_scan=sdf.seconds.mean(),
               date=time.strftime("%Y-%m-%d %H:%M"))
    mp = MASTER_PATH or os.path.join(ZS_ROOT, "zs_master.csv")
    pd.DataFrame([row]).to_csv(mp, mode="a", header=not os.path.exists(mp), index=False)
    print(f"== {name} {split}: mean Dice {de['mean']:.4f} (95% CI {de['ci_low']:.4f}-{de['ci_high']:.4f})  "
          f"[{(time.time() - t_split) / 60:.1f} min]")


def quick_args():
    """--quick : 2 scans of test only (pipeline check)."""
    import sys
    return dict(splits=("test",), max_scans=2) if "--quick" in sys.argv else {}
