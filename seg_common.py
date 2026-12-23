"""
seg_common.py — shared engine for all CNN baselines (fetal brain, CRL2025, 32 structures)
==========================================================================================
Every train_*.py file only defines its network and calls run_experiment(). Everything else
(data, training, evaluation, CSVs, figures, statistics) is identical for all models, so the
comparison in the paper is fair.

Outputs for a model called NAME (in RESULTS_ROOT/NAME/):
  best_model.pt                         best weights (highest validation mean Dice)
  train_log.csv                         epoch, train loss, val Dice, lr, time
  metrics_class_{split}.csv             one row per scan x structure: Dice (=F1), IoU, precision,
                                        recall, specificity, HD (max), HD95, ASSD, NSD@1mm,
                                        volumetric similarity, volume GT/pred (mL), volume error %
                                        (a structure missed entirely gets Dice 0 and HD95/ASSD =
                                        volume diagonal in mm, flagged in column "missed")
  metrics_scan_{split}.csv              one row per scan: mean over the 32 structures
  summary_{split}.csv                   per structure + overall: mean, SD, median, IQR, 95% CI
  stats_{split}.csv                     GA analysis (Spearman, Kruskal-Wallis by GA group)
  stats_vs_other_models_{split}.csv     paired Wilcoxon vs every model already finished (Holm)
  figures/*.png                         curves, box plots, Dice vs GA, qualitative overlays
  predictions/{split}/*.nii.gz          predicted label maps (CRL label IDs)
and one row per split is appended to RESULTS_ROOT/results_master.csv.

split = val, test, and test_corrected (only if DATA/test/labels_corrected/ exists).
"""
import os, re, json, time, glob, math, random, warnings
import numpy as np, pandas as pd, nibabel as nib
import torch, torch.nn as nn
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")   # avoids 'received 0 items of ancdata' with many 3D patches
from torch.utils.data import Dataset, DataLoader
from scipy import ndimage, stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import monai.transforms as mt
from monai.inferers import SlidingWindowInferer
from monai.losses import DiceCELoss
from monai.data import CacheDataset, list_data_collate, MetaTensor

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------------------------------------------------------- paths
DATA_ROOT    = os.environ.get("FETAL_DATA", os.path.join(os.environ.get("FETMR_ROOT", "workspace"), "Data/crl2025_split"))
RESULTS_ROOT = os.environ.get("FETAL_RESULTS", os.path.join(os.environ.get("FETMR_ROOT", "workspace"), "results"))

# ----------------------------------------------------------------------------- labels
# CRL-2025 tissue label IDs (32 structures). Index 0 = background, 1..32 = structures.
LABEL_IDS = [0, 37, 38, 41, 42, 71, 72, 73, 74, 77, 78, 91, 92, 93, 94, 100, 101, 111, 112, 113,
             118, 119, 120, 121, 122, 123, 124, 126, 127, 128, 129, 130, 131]
DEFAULT_NAMES = ["Background", "Hippocampus_L", "Hippocampus_R", "Amygdala_L", "Amygdala_R",
                 "Caudate_L", "Caudate_R", "Lentiform_L", "Lentiform_R", "Thalamus_L", "Thalamus_R",
                 "CorpusCallosum", "Lateral_Ventricle_L", "Lateral_Ventricle_R", "Brainstem",
                 "Cerebellum_L", "Cerebellum_R", "Fornix", "Cortical_Plate_L", "Cortical_Plate_R",
                 "Prolif_Zone_L", "Prolif_Zone_R", "White_Matter_L", "White_Matter_R",
                 "Internal_Capsule_L", "Internal_Capsule_R", "CSF", "Gang_Em_L", "Gang_Em_R",
                 "Cavum", "3rd_Ventricle", "4th_Ventricle", "Vermis"]
N_CLASSES = len(LABEL_IDS)                      # 33 incl. background
LUT = np.zeros(256, np.int64)                   # atlas id -> class index (unknown ids -> 0)
for i, v in enumerate(LABEL_IDS):
    LUT[v] = i
LUT[125] = LABEL_IDS.index(124)                 # a few stray voxels of id 125 -> CSF


def load_label_key():
    """Names + colours from the ITK-SNAP label key if present, else defaults."""
    names, cols = list(DEFAULT_NAMES), plt.cm.tab20(np.linspace(0, 1, N_CLASSES))
    for p in [os.path.join(DATA_ROOT, "T2WAtlas_labelkey-tissue.txt"),
              os.path.join(os.path.dirname(DATA_ROOT), "T2WAtlas_labelkey-tissue.txt")]:
        if os.path.exists(p):
            for l in open(p):
                m = re.match(r'\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+\s+\d\s+\d\s+"(.*)"', l)
                if m and int(m[1]) in LABEL_IDS:
                    k = LABEL_IDS.index(int(m[1]))
                    if k > 0:
                        names[k] = m[5]
                    cols[k] = [int(m[2]) / 255, int(m[3]) / 255, int(m[4]) / 255, 1]
            break
    cols[0] = [0, 0, 0, 0]
    return names, ListedColormap(cols)


CLASS_NAMES, LABEL_CMAP = load_label_key()


# ----------------------------------------------------------------------------- utils
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def read_split():
    df = pd.read_csv(os.path.join(DATA_ROOT, "split.csv"))
    rows = {}
    for sp in ("train", "val", "test"):
        d = df[df.split == sp]
        rows[sp] = [dict(image=os.path.join(DATA_ROOT, sp, "images", os.path.basename(r.image)),
                         label=os.path.join(DATA_ROOT, sp, "labels", os.path.basename(r.label)),
                         scan=r.scan, subject=r.subject, ga=float(r.ga_weeks)) for r in d.itertuples()]
    corr = os.path.join(DATA_ROOT, "test", "labels_corrected")
    if os.path.isdir(corr):
        rows["test_corrected"] = [dict(r, label=os.path.join(corr, os.path.basename(r["label"])))
                                  for r in rows["test"]
                                  if os.path.exists(os.path.join(corr, os.path.basename(r["label"])))]
    return rows


class MapLabelsd(mt.MapTransform):
    """CRL atlas label IDs -> class indices 0..32 (keeps image geometry)."""
    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            lab = d[k]
            out = torch.as_tensor(LUT)[torch.as_tensor(np.asarray(lab)).round().long().clamp(0, 255)]
            d[k] = MetaTensor(out.float(), meta=lab.meta) if isinstance(lab, MetaTensor) else out.float()
        return d


def base_transforms(crop_foreground):
    t = [mt.LoadImaged(keys=["image", "label"], image_only=False),
         mt.EnsureChannelFirstd(keys=["image", "label"]),
         mt.Orientationd(keys=["image", "label"], axcodes="RAS"),
         MapLabelsd(keys=["label"])]
    if crop_foreground:   # crop to the non-zero (brain) region of the IMAGE, never using the label
        t.append(mt.CropForegroundd(keys=["image", "label"], source_key="image", margin=8,
                                    select_fn=lambda x: x > 0, allow_smaller=True))
    t += [mt.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
          mt.EnsureTyped(keys=["image", "label"], track_meta=True)]
    return t


# ----------------------------------------------------------------------------- metrics
def _surface(mask):
    return mask ^ ndimage.binary_erosion(mask, structure=np.ones((3, 3, 3)), border_value=0)


def surface_distances(pred, gt, spacing, tol_mm=1.0):
    """Return (HD max, HD95, ASSD, NSD@tol) in mm between two non-empty binary masks."""
    union = pred | gt
    idx = np.argwhere(union)
    lo, hi = np.maximum(idx.min(0) - 3, 0), np.minimum(idx.max(0) + 4, union.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    p, g = pred[sl], gt[sl]
    sp, sg = _surface(p), _surface(g)
    dt_g = ndimage.distance_transform_edt(~sg, sampling=spacing)
    dt_p = ndimage.distance_transform_edt(~sp, sampling=spacing)
    d_pg, d_gp = dt_g[sp], dt_p[sg]
    hd = max(d_pg.max(), d_gp.max())
    hd95 = max(np.percentile(d_pg, 95), np.percentile(d_gp, 95))
    assd = (d_pg.sum() + d_gp.sum()) / (len(d_pg) + len(d_gp))
    nsd = ((d_pg <= tol_mm).sum() + (d_gp <= tol_mm).sum()) / (len(d_pg) + len(d_gp))
    return float(hd), float(hd95), float(assd), float(nsd)


def scan_metrics(pred, gt, spacing):
    """Per-structure metrics for one scan (class indices 1..32).
    Dice (= F1 score), IoU (Jaccard), precision, recall (sensitivity), specificity,
    Hausdorff distance (max) and 95th percentile (HD95), average symmetric surface distance (ASSD),
    normalised surface Dice at 1 mm (NSD), volumetric similarity, volume error."""
    vox_ml = float(np.prod(spacing)) / 1000.0
    n_vox = pred.size
    diag = float(np.sqrt(sum((n * s) ** 2 for n, s in zip(pred.shape, spacing))))
    rows = []
    for c in range(1, N_CLASSES):
        p, g = pred == c, gt == c
        tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())
        if tp + fp + fn == 0:
            continue                                    # structure absent in both -> skip
        tn = n_vox - tp - fp - fn
        dice = 2 * tp / (2 * tp + fp + fn)
        iou = tp / (tp + fp + fn)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else np.nan
        spec = tn / (tn + fp) if tn + fp else np.nan
        if p.any() and g.any():
            hd, hd95, assd, nsd = surface_distances(p, g, spacing)
        else:   # structure missed (or predicted where absent): maximum penalty = volume diagonal in mm
            hd = hd95 = assd = diag; nsd = 0.0
        vg, vp = g.sum() * vox_ml, p.sum() * vox_ml
        rows.append(dict(class_idx=c, class_id=LABEL_IDS[c], structure=CLASS_NAMES[c],
                         dice=dice, iou=iou, precision=prec, recall=rec, specificity=spec,
                         hd_mm=hd, hd95_mm=hd95, assd_mm=assd, nsd_1mm=nsd,
                         vol_similarity=1 - abs(vp - vg) / (vp + vg) if vp + vg > 0 else np.nan,
                         vol_gt_ml=vg, vol_pred_ml=vp,
                         vol_err_pct=100 * (vp - vg) / vg if vg > 0 else np.nan,
                         missed=int(g.any() and not p.any())))
    return rows


# metric lists used everywhere (per structure -> per scan mean)
CLASS_METRICS = ["dice", "iou", "precision", "recall", "specificity", "hd_mm", "hd95_mm", "assd_mm",
                 "nsd_1mm", "vol_similarity", "vol_err_pct"]
SCAN_METRICS = ["dice_mean", "iou_mean", "precision_mean", "recall_mean", "specificity_mean", "hd_mean",
                "hd95_mean", "assd_mean", "nsd_1mm_mean", "vol_similarity_mean", "abs_vol_err_pct_mean"]


def scan_summary(r, **info):
    """Mean of each metric over the structures of one scan (r = DataFrame from scan_metrics)."""
    d = dict(info)
    for cm, sm in zip(CLASS_METRICS, SCAN_METRICS):
        d[sm] = r[cm].abs().mean() if cm == "vol_err_pct" else r[cm].mean()
    d["n_missed"] = int(r.missed.sum())
    return d


def bootstrap_ci(x, n=2000, seed=0):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def describe(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, median=np.nan, q1=np.nan, q3=np.nan, ci_low=np.nan, ci_high=np.nan)
    lo, hi = bootstrap_ci(x)
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1) if len(x) > 1 else 0.0, median=np.median(x),
                q1=np.percentile(x, 25), q3=np.percentile(x, 75), ci_low=lo, ci_high=hi)


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj


def paired_test(a, b):
    """Wilcoxon signed-rank + rank-biserial effect size for paired samples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    d = a - b
    if len(d) < 5 or np.allclose(d, 0):
        return dict(n=len(d), median_diff=np.median(d) if len(d) else np.nan, p=np.nan, r_rb=np.nan)
    w = stats.wilcoxon(a, b, zero_method="wilcox")
    nz = d[d != 0]; ranks = stats.rankdata(np.abs(nz))
    r_rb = (ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum()
    return dict(n=len(d), median_diff=float(np.median(d)), p=float(w.pvalue), r_rb=float(r_rb))


# ----------------------------------------------------------------------------- 2D data
class SliceDataset(Dataset):
    """Axial 2D slices from cached volumes, padded to a fixed size."""
    def __init__(self, vols, size, augment):
        self.items, self.size, self.augment = [], size, augment
        for v in vols:
            img, lab = v["image"][0].numpy(), v["label"][0].numpy().astype(np.uint8)
            for k in range(img.shape[2]):
                if lab[:, :, k].any():
                    self.items.append((img[:, :, k].astype(np.float16), lab[:, :, k]))
        self.aug = mt.Compose([
            mt.RandAffined(keys=["image", "label"], prob=0.5, rotate_range=0.26, scale_range=0.1,
                           mode=("bilinear", "nearest"), padding_mode="zeros"),
            mt.RandGaussianNoised(keys="image", prob=0.2, std=0.05),
            mt.RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
            mt.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
            mt.RandAdjustContrastd(keys="image", prob=0.2, gamma=(0.8, 1.2)),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, lab = self.items[i]
        img, lab = pad2d(img.astype(np.float32), self.size), pad2d(lab, self.size)
        d = dict(image=img[None], label=lab[None].astype(np.float32))
        if self.augment:
            d = self.aug(d)
        return torch.as_tensor(np.asarray(d["image"]), dtype=torch.float32), \
               torch.as_tensor(np.asarray(d["label"])[0], dtype=torch.long)


def pad2d(a, size):
    H, W = size
    out = np.zeros((H, W), a.dtype)
    h, w = min(a.shape[0], H), min(a.shape[1], W)
    oy, ox = (H - h) // 2, (W - w) // 2
    iy, ix = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
    out[oy:oy + h, ox:ox + w] = a[iy:iy + h, ix:ix + w]
    return out


def unpad2d(a, shape):
    H, W = a.shape[-2:]
    h, w = min(shape[0], H), min(shape[1], W)
    oy, ox = (H - h) // 2, (W - w) // 2
    out = np.zeros(shape, a.dtype)
    iy, ix = (shape[0] - h) // 2, (shape[1] - w) // 2
    out[iy:iy + h, ix:ix + w] = a[oy:oy + h, ox:ox + w]
    return out


def first_output(y):
    return y[0] if isinstance(y, (list, tuple)) else y


@torch.no_grad()
def predict_volume(model, image, cfg, device):
    """image: tensor (1, X, Y, Z) -> predicted class map (X, Y, Z) as numpy int."""
    model.eval()
    if cfg["dim"] == 2:
        img = image[0].numpy(); X, Y, Z = img.shape
        out = np.zeros((X, Y, Z), np.int64)
        for z0 in range(0, Z, cfg["infer_batch"]):
            zs = range(z0, min(Z, z0 + cfg["infer_batch"]))
            batch = np.stack([pad2d(img[:, :, z], cfg["slice_size"]) for z in zs])[:, None]
            with torch.autocast(device_type=device.type, enabled=cfg["amp"] and device.type == "cuda"):
                logits = first_output(model(torch.as_tensor(batch, device=device)))
            p = logits.argmax(1).cpu().numpy()
            for j, z in enumerate(zs):
                out[:, :, z] = unpad2d(p[j], (X, Y))
        return out
    inferer = SlidingWindowInferer(roi_size=cfg["roi"], sw_batch_size=cfg["sw_batch"], overlap=0.5, mode="gaussian")
    with torch.autocast(device_type=device.type, enabled=cfg["amp"] and device.type == "cuda"):
        logits = inferer(image[None].to(device), lambda x: first_output(model(x)))
    return logits.argmax(1)[0].cpu().numpy()


# ----------------------------------------------------------------------------- figures
def _mid(lab, axis):
    s = (lab > 0).sum(axis=tuple(j for j in range(3) if j != axis))
    return int(np.argmax(s)) if s.max() > 0 else lab.shape[axis] // 2


def _sl(v, axis, k):
    return np.rot90(np.take(v, k, axis=axis))


def qualitative_figure(cases, path, title):
    """Rows = cases. Columns: axial MRI | axial GT | axial prediction | axial errors | sagittal GT | sagittal prediction."""
    n = len(cases)
    fig, ax = plt.subplots(n, 6, figsize=(18, 3.2 * n), facecolor="white")
    ax = np.atleast_2d(ax)
    red = ListedColormap([(0, 0, 0, 0), (0.85, 0.1, 0.1, 1)])
    gray = plt.get_cmap("gray").copy(); gray.set_bad("black")
    for r, c in enumerate(cases):
        ka, ks = _mid(c["gt"], 2), _mid(c["gt"], 0)
        Ia, Ga, Pa = _sl(c["image"], 2, ka), _sl(c["gt"], 2, ka), _sl(c["pred"], 2, ka)
        Is, Gs, Ps = _sl(c["image"], 0, ks), _sl(c["gt"], 0, ks), _sl(c["pred"], 0, ks)
        err = ((Ga != Pa) & ((Ga > 0) | (Pa > 0))).astype(int)
        panels = [(Ia, None, None, f"{c['scan']}  GA {c['ga']:.1f}"), (Ia, Ga, LABEL_CMAP, "ground truth"),
                  (Ia, Pa, LABEL_CMAP, f"prediction (Dice {c['dice']:.3f})"), (Ia, err, red, "errors"),
                  (Is, Gs, LABEL_CMAP, "ground truth (sagittal)"), (Is, Ps, LABEL_CMAP, "prediction (sagittal)")]
        for q, (bg, ov, cm, t) in enumerate(panels):
            a = ax[r, q]
            nz = bg[bg != 0]
            lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99.5)) if nz.size else (0, 1)
            a.imshow(np.ma.masked_equal(bg, 0), cmap=gray, vmin=lo, vmax=hi)
            if ov is not None:
                a.imshow(np.ma.masked_equal(ov, 0), cmap=cm, vmin=0, vmax=(N_CLASSES - 1 if cm is LABEL_CMAP else 1),
                         alpha=0.55 if cm is LABEL_CMAP else 0.9, interpolation="nearest")
            a.set_title(t, fontsize=9); a.axis("off")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.close(fig)


def summary_figures(name, out_dir, log, per_class, per_scan):
    fd = os.path.join(out_dir, "figures"); os.makedirs(fd, exist_ok=True)
    if len(log):
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), facecolor="white")
        ax[0].plot(log.epoch, log.train_loss); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss")
        v = log.dropna(subset=["val_dice"])
        ax[1].plot(v.epoch, v.val_dice, marker="o", ms=3); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("validation mean Dice")
        for a in ax: a.spines[["top", "right"]].set_visible(False)
        fig.suptitle(name); plt.tight_layout(); plt.savefig(os.path.join(fd, "training_curves.png"), dpi=300); plt.close(fig)
    for split, pc in per_class.items():
        order = [CLASS_NAMES[c] for c in range(1, N_CLASSES)]
        data = [pc[pc.structure == s].dice.dropna().values for s in order]
        fig, ax = plt.subplots(figsize=(14, 4.5), facecolor="white")
        ax.boxplot(data, showfliers=True, flierprops=dict(markersize=2))
        ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order, rotation=70, fontsize=8)
        ax.set_ylabel("Dice"); ax.set_ylim(0, 1); ax.set_title(f"{name} — per-structure Dice ({split})")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig(os.path.join(fd, f"dice_per_structure_{split}.png"), dpi=300); plt.close(fig)
    for split, ps in per_scan.items():
        fig, ax = plt.subplots(figsize=(5, 4), facecolor="white")
        ax.scatter(ps.ga, ps.dice_mean, s=18)
        ax.set_xlabel("gestational age (weeks)"); ax.set_ylabel("mean Dice (32 structures)")
        ax.set_title(f"{name} — Dice vs GA ({split})", fontsize=10); ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout(); plt.savefig(os.path.join(fd, f"dice_vs_ga_{split}.png"), dpi=300); plt.close(fig)


# ----------------------------------------------------------------------------- statistics
GA_BINS = [0, 26, 30, 34, 99]
GA_LABELS = ["<26", "26-30", "30-34", ">=34"]


def run_statistics(name, out_dir, split, per_scan, per_class):
    rows = []
    ps = per_scan.dropna(subset=["dice_mean"])
    if len(ps) >= 5:
        rho, p = stats.spearmanr(ps.ga, ps.dice_mean)
        rows.append(dict(analysis="Spearman: mean Dice vs GA", statistic=rho, p=p, n=len(ps)))
        groups = [g.dice_mean.values for _, g in ps.groupby(pd.cut(ps.ga, GA_BINS, labels=GA_LABELS), observed=True) if len(g) >= 2]
        if len(groups) >= 2:
            h, p = stats.kruskal(*groups)
            rows.append(dict(analysis="Kruskal-Wallis: mean Dice across GA groups " + "/".join(GA_LABELS),
                             statistic=h, p=p, n=len(ps)))
        for g, d in ps.groupby(pd.cut(ps.ga, GA_BINS, labels=GA_LABELS), observed=True):
            de = describe(d.dice_mean)
            rows.append(dict(analysis=f"mean Dice, GA group {g}", statistic=de["mean"], p=np.nan, n=de["n"],
                             sd=de["sd"], ci_low=de["ci_low"], ci_high=de["ci_high"]))
        rho, p = stats.spearmanr(ps.ga, ps.hd95_mean, nan_policy="omit")
        rows.append(dict(analysis="Spearman: mean HD95 vs GA", statistic=rho, p=p, n=len(ps)))
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"stats_{split}.csv"), index=False)

    # paired comparison with every other model that already has results for this split
    comp = []
    for f in glob.glob(os.path.join(RESULTS_ROOT, "*", f"metrics_scan_{split}.csv")):
        other = os.path.basename(os.path.dirname(f))
        if other == name:
            continue
        o = pd.read_csv(f)
        m = per_scan.merge(o, on="scan", suffixes=("", "_other"))
        if len(m) < 5:
            continue
        for metric in ("dice_mean", "iou_mean", "hd95_mean", "assd_mean", "nsd_1mm_mean", "abs_vol_err_pct_mean"):
            t = paired_test(m[metric], m[metric + "_other"])
            comp.append(dict(model=name, other_model=other, metric=metric, n=t["n"],
                             mean_this=m[metric].mean(), mean_other=m[metric + "_other"].mean(),
                             median_diff=t["median_diff"], wilcoxon_p=t["p"], rank_biserial_r=t["r_rb"]))
    if comp:
        c = pd.DataFrame(comp)
        c["p_holm"] = np.nan
        for metric, g in c.groupby("metric"):
            ok = g.wilcoxon_p.notna()
            c.loc[g.index[ok], "p_holm"] = holm(g.wilcoxon_p[ok].values)
        c["significant_0.05"] = c.p_holm < 0.05
        c.to_csv(os.path.join(out_dir, f"stats_vs_other_models_{split}.csv"), index=False)


def master_row(name, dim, split, ps, params_M, train_hours, inf_s, seed):
    """One row for results_master.csv: mean and SD of every metric, plus 95% CI for Dice and HD95."""
    row = dict(model=name, dim=dim, split=split, n_scans=len(ps))
    for m in SCAN_METRICS:
        de = describe(ps[m]); key = m.replace("_mean", "")
        row[f"{key}_mean"], row[f"{key}_sd"] = de["mean"], de["sd"]
        if m in ("dice_mean", "hd95_mean"):
            row[f"{key}_ci_low"], row[f"{key}_ci_high"], row[f"{key}_median"] = de["ci_low"], de["ci_high"], de["median"]
    row.update(structures_missed_total=int(ps.n_missed.sum()), params_M=params_M, train_hours=train_hours,
               inference_s_per_scan=inf_s, seed=seed, date=time.strftime("%Y-%m-%d %H:%M"))
    return row


# ----------------------------------------------------------------------------- evaluation
def evaluate(name, model, cfg, device, out_dir, split, files, params, train_time):
    print(f"\nEvaluating {name} on {split} ({len(files)} scans)")
    tf = mt.Compose(base_transforms(cfg["dim"] == 3))
    pred_dir = os.path.join(out_dir, "predictions", split); os.makedirs(pred_dir, exist_ok=True)
    cls_rows, scan_rows, keep = [], [], []
    t0 = time.time()
    for f in files:
        d = tf(f)
        img, lab = d["image"], d["label"][0].numpy().astype(np.int64)
        spacing = tuple(float(s) for s in d["image"].pixdim[:3]) if hasattr(d["image"], "pixdim") else (0.8, 0.8, 0.8)
        ts = time.time()
        pred = predict_volume(model, img, cfg, device)
        inf_s = time.time() - ts
        rows = scan_metrics(pred, lab, spacing)
        for r in rows:
            r.update(model=name, split=split, scan=f["scan"], subject=f["subject"], ga=f["ga"])
        cls_rows += rows
        r = pd.DataFrame(rows)
        scan_rows.append(scan_summary(r, model=name, split=split, scan=f["scan"], subject=f["subject"], ga=f["ga"], inference_s=inf_s))
        if cfg["save_predictions"]:
            affine = d["image"].affine.numpy() if hasattr(d["image"], "affine") else np.eye(4)
            nib.save(nib.Nifti1Image(np.array(LABEL_IDS, np.int16)[pred], affine),
                     os.path.join(pred_dir, f"sub-{f['scan']}_pred.nii.gz"))
        keep.append(dict(image=img[0].numpy(), gt=lab, pred=pred, scan=f["scan"], ga=f["ga"],
                         dice=scan_rows[-1]["dice_mean"]))
        print(f"  {f['scan']:10s} GA {f['ga']:5.2f}  Dice {scan_rows[-1]['dice_mean']:.3f}  "
              f"HD95 {scan_rows[-1]['hd95_mean']:.2f} mm")
    pc, ps = pd.DataFrame(cls_rows), pd.DataFrame(scan_rows)
    pc.to_csv(os.path.join(out_dir, f"metrics_class_{split}.csv"), index=False)
    ps.to_csv(os.path.join(out_dir, f"metrics_scan_{split}.csv"), index=False)

    # summary per structure and overall
    summ = []
    for c in range(1, N_CLASSES):
        g = pc[pc.class_idx == c]
        for metric in CLASS_METRICS:
            summ.append(dict(structure=CLASS_NAMES[c], class_id=LABEL_IDS[c], metric=metric, **describe(g[metric])))
    for metric in SCAN_METRICS:
        summ.append(dict(structure="ALL (mean of 32)", class_id=-1, metric=metric, **describe(ps[metric])))
    pd.DataFrame(summ).to_csv(os.path.join(out_dir, f"summary_{split}.csv"), index=False)

    run_statistics(name, out_dir, split, ps, pc)

    # qualitative: youngest / median-GA / oldest + worst / best
    fd = os.path.join(out_dir, "figures"); os.makedirs(fd, exist_ok=True)
    by_ga = sorted(keep, key=lambda k: k["ga"])
    qualitative_figure([by_ga[0], by_ga[len(by_ga) // 2], by_ga[-1]],
                       os.path.join(fd, f"qualitative_by_GA_{split}.png"), f"{name} — {split}: young / mid / old GA")
    by_d = sorted(keep, key=lambda k: k["dice"])
    qualitative_figure([by_d[0], by_d[-1]], os.path.join(fd, f"qualitative_worst_best_{split}.png"),
                       f"{name} — {split}: worst / best case")

    # master table
    dm, hd = describe(ps.dice_mean), describe(ps.hd95_mean)
    master = master_row(name, f"{cfg['dim']}D", split, ps, params / 1e6, train_time / 3600,
                        ps.inference_s.mean(), cfg["seed"])
    mp = os.path.join(RESULTS_ROOT, "results_master.csv")
    pd.DataFrame([master]).to_csv(mp, mode="a", header=not os.path.exists(mp), index=False)
    print(f"{name} {split}: Dice {dm['mean']:.4f} ± {dm['sd']:.4f} (95% CI {dm['ci_low']:.4f}-{dm['ci_high']:.4f}), "
          f"HD95 {hd['mean']:.2f} mm   [{time.time() - t0:.0f} s]")
    return pc, ps


# ----------------------------------------------------------------------------- training
DEFAULTS = dict(dim=2, epochs=50, batch_size=16, lr=1e-3, weight_decay=1e-4, val_every=2, patience=15,
                slice_size=(160, 192), infer_batch=32, roi=(128, 128, 128), samples_per_volume=2,
                sw_batch=2, amp=True, seed=42, num_workers=4, cache_rate=1.0, save_predictions=True,
                max_train=None, max_val=None, max_test=None)


def run_experiment(name, build_model, **cfg_over):
    """Train + evaluate one model. build_model() must return an nn.Module (1 input ch, 33 outputs)."""
    cfg = dict(DEFAULTS); cfg.update(cfg_over)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(RESULTS_ROOT, name); os.makedirs(out_dir, exist_ok=True)
    json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)
    rows = read_split()
    for sp, key in (("train", "max_train"), ("val", "max_val"), ("test", "max_test")):
        if cfg[key]:
            rows[sp] = rows[sp][:cfg[key]]
    print(f"== {name} ({cfg['dim']}D) on {device} | train {len(rows['train'])}  val {len(rows['val'])}  "
          f"test {len(rows['test'])} scans")

    model = build_model().to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {params / 1e6:.2f} M")
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, lambda_ce=1.0, lambda_dice=1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")

    # ---- data
    crop = cfg["dim"] == 3
    if cfg["dim"] == 2:
        train_vols = CacheDataset(rows["train"], mt.Compose(base_transforms(False)), cache_rate=cfg["cache_rate"],
                                  num_workers=cfg["num_workers"])
        ds = SliceDataset([train_vols[i] for i in range(len(train_vols))], cfg["slice_size"], augment=True)
        loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
                            drop_last=True, pin_memory=True)
        print(f"training slices: {len(ds)}")
    else:
        aug = mt.Compose([
            mt.SpatialPadd(keys=["image", "label"], spatial_size=cfg["roi"]),
            mt.RandCropByPosNegLabeld(keys=["image", "label"], label_key="label", spatial_size=cfg["roi"],
                                      pos=2, neg=1, num_samples=cfg["samples_per_volume"], image_key="image"),
            mt.RandAffined(keys=["image", "label"], prob=0.3, rotate_range=(0.26, 0.26, 0.26), scale_range=0.1,
                           mode=("bilinear", "nearest"), padding_mode="zeros"),
            mt.RandGaussianNoised(keys="image", prob=0.2, std=0.05),
            mt.RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
            mt.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
            mt.RandAdjustContrastd(keys="image", prob=0.2, gamma=(0.8, 1.2)),
        ])
        train_vols = CacheDataset(rows["train"], mt.Compose(base_transforms(True) + list(aug.transforms)),
                                  cache_rate=cfg["cache_rate"], num_workers=cfg["num_workers"])
        loader = DataLoader(train_vols, batch_size=cfg["batch_size"], shuffle=True,
                            num_workers=cfg["num_workers"], collate_fn=list_data_collate, pin_memory=True)
    val_tf = mt.Compose(base_transforms(crop))
    val_cache = [val_tf(f) for f in rows["val"]]

    # ---- train
    best, bad, log, t_start = -1.0, 0, [], time.time()
    ckpt = os.path.join(out_dir, "best_model.pt")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); tl, nb, te = 0.0, 0, time.time()
        for batch in loader:
            x, y = (batch if cfg["dim"] == 2 else (batch["image"], batch["label"]))
            x = x.to(device, non_blocking=True)
            y = (y[:, None] if cfg["dim"] == 2 else y).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg["amp"] and device.type == "cuda"):
                loss = loss_fn(first_output(model(x)), y)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(opt); scaler.update()
            tl += loss.item(); nb += 1
        sched.step()
        row = dict(epoch=epoch, train_loss=tl / max(nb, 1), val_dice=np.nan, lr=opt.param_groups[0]["lr"],
                   epoch_s=time.time() - te)
        if epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]:
            dices = []
            for d in val_cache:
                pred = predict_volume(model, d["image"], cfg, device)
                r = scan_metrics_dice_only(pred, d["label"][0].numpy().astype(np.int64))
                dices.append(r)
            row["val_dice"] = float(np.nanmean(dices))
            improved = row["val_dice"] > best
            if improved:
                best, bad = row["val_dice"], 0
                torch.save(model.state_dict(), ckpt)
            else:
                bad += cfg["val_every"]
            print(f"epoch {epoch:4d}  loss {row['train_loss']:.4f}  val Dice {row['val_dice']:.4f}"
                  f"{'  *best*' if improved else ''}  ({row['epoch_s']:.0f} s)", flush=True)
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
        if bad >= cfg["patience"]:
            print(f"early stopping at epoch {epoch} (no improvement for {cfg['patience']} epochs)")
            break
    train_time = time.time() - t_start

    # ---- evaluate best model
    model.load_state_dict(torch.load(ckpt, map_location=device))
    per_class, per_scan = {}, {}
    for split in [s for s in ("val", "test", "test_corrected") if s in rows]:
        files = rows[split]
        if split == "test_corrected" and cfg["max_test"]:
            files = files[:cfg["max_test"]]
        if not files:
            continue
        pc, ps = evaluate(name, model, cfg, device, out_dir, split, files, params, train_time)
        per_class[split], per_scan[split] = pc, ps
    summary_figures(name, out_dir, pd.DataFrame(log), per_class, per_scan)
    print(f"\nAll results in {out_dir}")


def scan_metrics_dice_only(pred, gt):
    d = []
    for c in range(1, N_CLASSES):
        p, g = pred == c, gt == c
        s = p.sum() + g.sum()
        if s:
            d.append(2 * (p & g).sum() / s)
    return float(np.mean(d)) if d else np.nan


# ----------------------------------------------------------------------------- external predictions (nnU-Net)
def evaluate_prediction_folder(name, pred_folder, split, label_values="crl"):
    """Evaluate NIfTI predictions made by another tool (e.g. nnU-Net) with the same metrics/CSVs.
    Files must be named sub-<scan>.nii.gz (or sub-<scan>_pred.nii.gz). label_values: 'crl' (atlas IDs)
    or 'index' (0..32)."""
    out_dir = os.path.join(RESULTS_ROOT, name); os.makedirs(out_dir, exist_ok=True)
    rows = read_split()[split]
    tf = mt.Compose([mt.LoadImaged(keys=["label"], image_only=False), mt.EnsureChannelFirstd(keys=["label"]),
                     mt.Orientationd(keys=["label"], axcodes="RAS"), MapLabelsd(keys=["label"])])
    img_tf = mt.Compose([mt.LoadImaged(keys=["image"], image_only=False), mt.EnsureChannelFirstd(keys=["image"]),
                         mt.Orientationd(keys=["image"], axcodes="RAS"),
                         mt.NormalizeIntensityd(keys="image", nonzero=True)])
    cls_rows, scan_rows, keep = [], [], []
    for f in rows:
        cand = [os.path.join(pred_folder, f"sub-{f['scan']}.nii.gz"), os.path.join(pred_folder, f"sub-{f['scan']}_pred.nii.gz")]
        pf = next((c for c in cand if os.path.exists(c)), None)
        if pf is None:
            print("  no prediction for", f["scan"]); continue
        g = tf(dict(label=f["label"]))["label"]
        p = mt.Compose([mt.LoadImage(image_only=True), mt.EnsureChannelFirst(), mt.Orientation(axcodes="RAS")])(pf)
        p = np.asarray(p[0]).astype(np.int64)
        if label_values == "crl":
            p = LUT[np.clip(p, 0, 255)]
        gt = g[0].numpy().astype(np.int64)
        spacing = tuple(float(s) for s in g.pixdim[:3])
        rr = scan_metrics(p, gt, spacing)
        for r in rr:
            r.update(model=name, split=split, scan=f["scan"], subject=f["subject"], ga=f["ga"])
        cls_rows += rr; r = pd.DataFrame(rr)
        scan_rows.append(scan_summary(r, model=name, split=split, scan=f["scan"], subject=f["subject"], ga=f["ga"], inference_s=np.nan))
        keep.append(dict(image=img_tf(dict(image=f["image"]))["image"][0].numpy(), gt=gt, pred=p,
                         scan=f["scan"], ga=f["ga"], dice=scan_rows[-1]["dice_mean"]))
        print(f"  {f['scan']:10s} Dice {scan_rows[-1]['dice_mean']:.3f}")
    pc, ps = pd.DataFrame(cls_rows), pd.DataFrame(scan_rows)
    pc.to_csv(os.path.join(out_dir, f"metrics_class_{split}.csv"), index=False)
    ps.to_csv(os.path.join(out_dir, f"metrics_scan_{split}.csv"), index=False)
    summ = []
    for c in range(1, N_CLASSES):
        g = pc[pc.class_idx == c]
        for metric in CLASS_METRICS:
            summ.append(dict(structure=CLASS_NAMES[c], class_id=LABEL_IDS[c], metric=metric, **describe(g[metric])))
    for metric in SCAN_METRICS:
        summ.append(dict(structure="ALL (mean of 32)", class_id=-1, metric=metric, **describe(ps[metric])))
    pd.DataFrame(summ).to_csv(os.path.join(out_dir, f"summary_{split}.csv"), index=False)
    run_statistics(name, out_dir, split, ps, pc)
    fd = os.path.join(out_dir, "figures"); os.makedirs(fd, exist_ok=True)
    by_ga = sorted(keep, key=lambda k: k["ga"])
    qualitative_figure([by_ga[0], by_ga[len(by_ga) // 2], by_ga[-1]], os.path.join(fd, f"qualitative_by_GA_{split}.png"),
                       f"{name} — {split}: young / mid / old GA")
    summary_figures(name, out_dir, pd.DataFrame(), {split: pc}, {split: ps})
    dm, hd = describe(ps.dice_mean), describe(ps.hd95_mean)
    master = master_row(name, "3D", split, ps, np.nan, np.nan, np.nan, np.nan)
    mp = os.path.join(RESULTS_ROOT, "results_master.csv")
    pd.DataFrame([master]).to_csv(mp, mode="a", header=not os.path.exists(mp), index=False)
    print(f"{name} {split}: Dice {dm['mean']:.4f} ± {dm['sd']:.4f}, HD95 {hd['mean']:.2f} mm")
