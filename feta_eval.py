"""
feta_eval.py — external validation on FeTA 2.4 (80 subjects, MANUAL labels; neurotypical + pathological)
=========================================================================================================
Frozen models only (nothing trained on FeTA except the clearly-marked secondary calibration in 4). Four tasks:
 1. SEGMENTATION, VLM models vs students, all mapped to FeTA's 7 tissues and scored in native FeTA space against the
    manual labels (Dice, IoU, HD95, ASSD, NSD@1mm, volume similarity):
      S1 VoxTell zero-shot (3D language VLM, text prompts)          S2 MedSAM few-shot head (K=10, visual foundation model)
      S3 VLM teacher fusion (MedSAM + VoxTell, adaptive reliability x confidence = the C4 teacher signal)
      S4 C0 student (supervised, no VLM)                             S5 C4 student (VLM-distilled, PROPOSED)
      S6 C4 + test-time VLM guidance: (1-a) C4 + a S3, a chosen on CRL validation (pre-specified, not on FeTA)
    All six use the same 8-region -> 7-tissue mapping (fair comparison). Students are also scored with the finer
    32 -> 7 mapping (table seg_metrics_subject_fine.csv). Sensitivity analysis (post hoc, labelled as such): Dice vs a.
    Stats: Friedman over methods; Wilcoxon C4 vs each method and S6 vs C4 (Holm); per group.
 2. GA ESTIMATION: 7 GA heads trained on CRL (ga_regression.py), incl. H7 language-guided VLM head (BiomedCLIP age
    prompts, with uncertainty) -> MAE etc. per group; Wilcoxon H7 vs other heads; brain-age gap by group;
    uncertainty-vs-error correlation.
 3. REPORTS: one physician-style PDF per subject (report_common.py: impression, abnormality index, confidence, GA,
    biometry + volumes vs CRL normal ranges, images with measurement lines, growth charts, explainability) + an extra
    page "validation against manual labels" (evaluation only).
 4. NORMAL vs ABNORMAL (FeTA pathology labels used only for evaluation):
      A1 volumetric normative max|z|      A2 clinical deviation score (volumes + biometry, report_common)
      A3 |brain-age gap| (H7 VLM)          A4 VoxTell finding prompts (zero-shot language evidence, fraction of brain)
      A5 VLM framework score = max(A2 / its threshold, A3 / its threshold)  (thresholds from CRL validation)
      A6 secondary, supervised: logistic regression on [A2, A3, ventricle z, A4], 5-fold CV on FeTA (out-of-fold)
    ROC AUC (95% CI), sensitivity / specificity at the pre-specified thresholds, paired bootstrap AUC difference vs A1.
Run:
  conda activate base    && python feta_eval.py --prepare      # registration to the GA-matched CRL atlas (ANTs)
  conda activate voxtell && python feta_voxtell.py             # VoxTell maps + finding prompts
  conda activate base    && python feta_eval.py                # everything else (finished steps cached)
Outputs (results_feta/): subjects/<sub>/ (segmentations of all methods, page PNGs, report.txt/json, overlay.png),
  pdf/, reports/, tables/, article_figures/, summary.csv
"""
import os, sys, json, glob, time, pickle, shutil
import numpy as np, pandas as pd, nibabel as nib, torch
from scipy import stats, ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import kd_common as kc
import seg_common as sc
from seg_common import N_CLASSES, LABEL_IDS, describe, holm, paired_test
from zs_common import TARGETS, target_metrics, read_split, load_case
import ga_regression as gr

SEG = kc.SEG
FETA_DIR = os.environ.get("FETA_DIR", os.path.join(SEG, "Data", "feta_2.4"))
ATLAS_DIR = os.environ.get("FETAL_ATLAS", os.path.join(SEG, "Data", "T2W Atlas"))
OUT = "/tmp/feta_quick" if "--quick" in sys.argv else os.environ.get("FETA_RESULTS", os.path.join(SEG, "results_feta"))
QUICK = "--quick" in sys.argv
WORK, TAB, FIG = (os.path.join(OUT, d) for d in ("work", "tables", "article_figures"))
for d in (WORK, TAB, FIG, os.path.join(OUT, "subjects"), os.path.join(OUT, "reports"), os.path.join(OUT, "pdf")):
    os.makedirs(d, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STUDENT = gr.STUDENT
MODELS = {"C4": os.environ.get("GA_MAIN_RUN", os.path.join(kc.KD_ROOT, f"{STUDENT}_C4_seed42")), "C0": kc.baseline_dir(STUDENT)}
MASK_WITH_ATLAS = os.environ.get("FETA_ATLAS_MASK", "0") == "1"
TEACH = os.path.join(WORK, "teachers")
ALPHAS = np.round(np.arange(0, 1.01, 0.1), 2)

FETA_LABELS = {1: "external CSF", 2: "cortical grey matter", 3: "white matter", 4: "ventricles",
               5: "cerebellum", 6: "deep grey matter", 7: "brainstem"}
CRL_TO_FETA = {124: 1, 125: 1, 128: 1, 112: 2, 113: 2, 37: 2, 38: 2, 41: 2, 42: 2,
               120: 3, 121: 3, 118: 3, 119: 3, 122: 3, 123: 3, 91: 3, 111: 3, 126: 3, 127: 3,
               92: 4, 93: 4, 129: 4, 130: 4, 100: 5, 101: 5, 131: 5, 71: 6, 72: 6, 73: 6, 74: 6, 77: 6, 78: 6, 94: 7}
REG = [t["key"] for t in TARGETS]
T2F = np.array([0] + [{"ventricles": 4, "cerebellum": 5, "brainstem": 7, "cortical_gm": 2, "white_matter": 3,
                       "deep_gm": 6, "csf": 1}[k] for k in REG[1:]], np.int16)          # target index (1..7) -> FeTA tissue
F2REG = {int(T2F[j]): REG[j] for j in range(1, 8)}
G = kc.G
CLS2T = np.zeros(N_CLASSES, np.int16)
for j in range(1, 8):
    CLS2T[(G[j] > 0) & (CLS2T == 0)] = j
METHODS = {"S1": "S1 VoxTell zero-shot (VLM)", "S2": "S2 MedSAM few-shot (VLM)", "S3": "S3 VLM teacher fusion",
           "S4": "S4 C0 student (no VLM)", "S5": "S5 C4 student (VLM-distilled, proposed)", "S6": "S6 C4 + test-time VLM guidance"}
SHORT = {"S1": "S1 VoxTell", "S2": "S2 MedSAM", "S3": "S3 VLM fusion", "S4": "S4 C0", "S5": "S5 C4", "S6": "S6 C4+VLM"}
MCOL = {"S1": "#8172B2", "S2": "#4C72B0", "S3": "#64B5CD", "S4": "#8c8c8c", "S5": "#DD8452", "S6": "#C44E52"}
GROUPS = REG + ["total_brain"]
GROUP_NAME = {**{t["key"]: t["name"] for t in TARGETS}, "total_brain": "total brain"}


# ============================================================================= data
def participants():
    df = pd.read_csv(os.path.join(FETA_DIR, "participants.tsv"), sep="\t")
    cid = [c for c in df.columns if "participant" in c.lower() or c.lower() == "id"][0]
    cpa = [c for c in df.columns if "path" in c.lower()][0]
    cga = [c for c in df.columns if "age" in c.lower()][0]
    out = {}
    for _, r in df.iterrows():
        sid = str(r[cid]); sid = sid if sid.startswith("sub-") else f"sub-{sid}"; v = str(r[cpa]).lower()
        out[sid] = dict(group="neurotypical" if ("neuro" in v or "normal" in v or v in ("0", "no", "none")) else "pathological",
                        pathology=str(r[cpa]), ga=float(r[cga]))
    return out


def _nifti(path):
    """A downloaded/unzipped '.nii' can be a FOLDER holding the real file -> return the real NIfTI file."""
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        inner = sorted(f for f in glob.glob(os.path.join(path, "**", "*"), recursive=True)
                       if os.path.isfile(f) and (f.endswith(".nii") or f.endswith(".nii.gz")))
        return inner[0] if inner else None
    return None


def subjects():
    meta = participants(); subs = []; seen = set()
    cands = glob.glob(os.path.join(FETA_DIR, "sub-*", "anat", "*_T2w.nii*"))
    for cand in sorted(cands, key=lambda c: (os.path.basename(c).split("_")[0], os.path.isdir(c), c)):   # real files first
        sid = os.path.basename(cand).split("_")[0]
        img = _nifti(cand)
        segs = [_nifti(x) for x in sorted(glob.glob(os.path.join(os.path.dirname(cand), f"{sid}_*dseg.nii*")))]
        segs = [x for x in segs if x]
        if sid in seen or sid not in meta or img is None or not segs:
            if sid not in seen and sid in meta:
                print(f"  skip {sid}: image or label file not found ({cand})")
            continue
        seen.add(sid); subs.append(dict(sid=sid, image=img, dseg=segs[0], **meta[sid]))
    subs = subs[:4] if QUICK else subs
    print(f"FeTA subjects: {len(subs)} ({sum(s['group'] == 'neurotypical' for s in subs)} neurotypical, "
          f"{sum(s['group'] == 'pathological' for s in subs)} pathological)")
    return subs


def atlas_file(ga, kind="atlas"):
    wk = int(np.clip(round(ga), 21, 37))
    return os.path.join(ATLAS_DIR, f"GA{wk}", f"t2w_GA{wk}_{kind}.nii.gz")


def prepare(s):
    img_out = os.path.join(WORK, "atlas_space", f"{s['sid']}_T2w.nii.gz"); xf_out = os.path.join(WORK, "transforms", f"{s['sid']}_rigid.mat")
    if os.path.exists(img_out) and os.path.exists(xf_out):
        return img_out, xf_out
    import ants
    os.makedirs(os.path.dirname(img_out), exist_ok=True); os.makedirs(os.path.dirname(xf_out), exist_ok=True)
    mov = ants.image_read(s["image"], pixeltype="float"); x = np.nan_to_num(mov.numpy().astype(np.float32))
    if (x > 0).mean() < 0.01:                       # image stored with negative / shifted intensities
        x = x - x.min(); vals, cnt = np.unique(np.round(x, 3), return_counts=True); x[np.isclose(x, vals[np.argmax(cnt)], atol=1e-3)] = 0
    x = np.clip(x, 0, None)
    if x.sum() == 0:
        raise ValueError(f"image is empty (all zero): {s['image']}")
    mov = mov.new_image_like(x)
    fix = ants.image_read(atlas_file(s["ga"]), pixeltype="float")
    if fix.dimension == 4:
        fix = ants.slice_image(fix, axis=3, idx=0)
    if fix.numpy().sum() == 0:
        raise ValueError(f"atlas image is empty: {atlas_file(s['ga'])}")
    try:
        reg = ants.registration(fixed=fix, moving=mov, type_of_transform="Rigid")
    except RuntimeError:                            # centre-of-mass start failed -> start from aligned image centres
        def centre(im):
            return np.array(im.origin) + np.array(im.direction).reshape(3, 3) @ (np.array(im.spacing) * (np.array(im.shape[:3]) - 1) / 2)
        tx = ants.create_ants_transform(transform_type="Euler3DTransform", dimension=3, translation=tuple(centre(mov) - centre(fix)))
        init = os.path.join(WORK, "transforms", f"{s['sid']}_init.mat"); ants.write_transform(tx, init)
        reg = ants.registration(fixed=fix, moving=mov, type_of_transform="Rigid", initial_transform=[init])
    shutil.copy(reg["fwdtransforms"][0], xf_out); w = reg["warpedmovout"]
    if MASK_WITH_ATLAS and os.path.exists(atlas_file(s["ga"], "tissue")):
        m = ndimage.binary_dilation(ants.image_read(atlas_file(s["ga"], "tissue")).numpy() > 0, iterations=6); w = w.new_image_like(w.numpy() * m)
    ants.image_write(w, img_out)
    a, b = fix.numpy(), w.numpy(); z = a.shape[2] // 2
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    ax[0].imshow(np.rot90(a[:, :, z]), cmap="gray"); ax[1].imshow(np.rot90(b[:, :, z]), cmap="gray")
    ax[2].imshow(np.rot90(a[:, :, z]), cmap="gray"); ax[2].imshow(np.rot90(b[:, :, z]), cmap="hot", alpha=0.4)
    for q, t in zip(ax, ("CRL atlas", f"{s['sid']} registered", "overlay")):
        q.set_title(t); q.axis("off")
    os.makedirs(os.path.join(WORK, "qc"), exist_ok=True)
    plt.tight_layout(); plt.savefig(os.path.join(WORK, "qc", f"{s['sid']}_registration.png"), dpi=120); plt.close(fig)
    return img_out, xf_out


def load_ras(path):
    im = nib.as_closest_canonical(nib.load(path))
    return np.squeeze(np.asarray(im.dataobj, np.float32)), im.affine, tuple(float(z) for z in im.header.get_zooms()[:3])


def to_native(lab_atlas, aff, s, name):
    """Atlas-space label map -> native FeTA space (inverse rigid, nearest label). Saved in the subject folder."""
    import ants
    sd = os.path.join(OUT, "subjects", s["sid"]); os.makedirs(sd, exist_ok=True)
    tmp = os.path.join(WORK, "tmp", f"{s['sid']}_{name}.nii.gz"); os.makedirs(os.path.dirname(tmp), exist_ok=True)
    nib.save(nib.Nifti1Image(lab_atlas.astype(np.int16), aff), tmp)
    back = ants.apply_transforms(fixed=ants.image_read(s["image"]), moving=ants.image_read(tmp), transformlist=[s["xf"]],
                                 whichtoinvert=[True], interpolator="genericLabel")
    p = os.path.join(sd, f"segmentation_{name}.nii.gz"); ants.image_write(back, p); os.remove(tmp)
    return np.rint(load_ras(p)[0]).astype(np.int16)


def gt_atlas(s, aff, shape):
    """Manual FeTA labels -> atlas space (for the post-hoc a-sweep only)."""
    p = os.path.join(WORK, "gt_atlas", f"{s['sid']}.nii.gz")
    if not os.path.exists(p):
        import ants
        os.makedirs(os.path.dirname(p), exist_ok=True)
        w = ants.apply_transforms(fixed=ants.image_read(s["img_atlas"]), moving=ants.image_read(s["dseg"]), transformlist=[s["xf"]],
                                  interpolator="genericLabel"); ants.image_write(w, p)
    return np.rint(load_ras(p)[0]).astype(np.int16)


# ============================================================================= probabilities -> labels
def student8(P):
    s = np.concatenate([P[:1], np.tensordot(G[1:], P, axes=(1, 0))]).clip(0, None)
    return s / (s.sum(0, keepdims=True) + 1e-6)


def teacher8(maps, rel, which):
    """maps: {"medsam","voxtell"} uint8 [8, ...]; which: medsam | voxtell | fusion -> 8-way distribution (bg + 7)."""
    if which == "fusion":
        ps = [maps[t].astype(np.float32) / 255 for t in ("medsam", "voxtell")]
        w = [rel[i][:, None, None, None] * np.abs(2 * ps[i] - 1) for i in range(2)]
        f = (w[0] * ps[0] + w[1] * ps[1]) / (w[0] + w[1] + 1e-6)
    else:
        f = maps[which].astype(np.float32) / 255
    wb = f[0]; fj = f[1:]
    return np.concatenate([(1 - wb)[None], wb[None] * fj / (fj.sum(0, keepdims=True) + 1e-6)])


def dice7(t7, g7):
    return np.nanmean([2 * ((t7 == j) & (g7 == j)).sum() / max(1, (t7 == j).sum() + (g7 == j).sum()) if (g7 == j).any() else np.nan for j in range(1, 8)])


def teacher_maps(sid, sl=None):
    out = {}
    for t, d in (("medsam", os.path.join(TEACH, "MedSAM")), ("voxtell", os.path.join(TEACH, "VoxTell"))):
        p = os.path.join(d, f"{sid}.npy")
        if os.path.exists(p):
            a = np.load(p); out[t] = a[(slice(None),) + sl] if sl is not None else a
    return out


def tune_alpha(model, cfg, rel):
    """a for S6 chosen on CRL VALIDATION (in-domain, silver labels), never on FeTA."""
    p = os.path.join(WORK, "alpha_crl.json")
    if os.path.exists(p):
        return json.load(open(p))
    import report_common as rc
    fs = read_split(("val",))["val"]; fs = fs[:3] if QUICK else fs
    if not all(os.path.exists(kc.teacher_path(t, f["scan"])) for f in fs for t in ("medsam", "voxtell")):
        res = dict(alpha=0.3, source="pre-specified (CRL validation teacher maps not found)", curve={})
    else:
        acc = {a: [] for a in ALPHAS}
        for f in fs:
            img, lab, sp, _ = load_case(f); sl = rc.crop_box(img); _, P = rc.segment(model, img[sl], cfg)
            g7 = CLS2T[sc.LUT[np.clip(lab[sl], 0, 255)]]; s8 = student8(P)
            t8 = teacher8({t: np.load(kc.teacher_path(t, f["scan"]))[(slice(None),) + sl] for t in ("medsam", "voxtell")}, rel, "fusion")
            for a in ALPHAS:
                acc[a].append(dice7(((1 - a) * s8 + a * t8).argmax(0), g7))
        curve = {float(a): float(np.mean(v)) for a, v in acc.items()}
        res = dict(alpha=max(curve, key=curve.get), source=f"CRL validation ({len(fs)} scans), best mean Dice", curve=curve)
    json.dump(res, open(p, "w"), indent=2); print("S6 a:", res["alpha"], "-", res["source"])
    return res


# ============================================================================= normative (A1)
def coarse_volumes(vml):
    v = np.concatenate([[0], vml]); return np.concatenate([G @ v, [vml.sum()]])


class Normative:
    def __init__(self, crl):
        tr = [v for v in crl.values() if v["split"] == "train"]
        ga = np.array([v["ga"] for v in tr]); V = np.log(np.stack([coarse_volumes(np.exp(v["vols"][:-1]) - 1e-3) for v in tr]) + 1e-3)
        self.coef = [np.polyfit(ga, V[:, j], 2) for j in range(V.shape[1])]
        self.sd = np.array([np.std(V[:, j] - np.polyval(c, ga), ddof=3) for j, c in enumerate(self.coef)])
        va = [v for v in crl.values() if v["split"] == "val"]
        zv = np.stack([self.z(coarse_volumes(np.exp(v["vols"][:-1]) - 1e-3), v["ga"]) for v in va])
        self.threshold = float(np.percentile(np.abs(zv).max(1), 95))

    def z(self, vol, ga):
        return (np.log(vol + 1e-3) - np.array([np.polyval(c, ga) for c in self.coef])) / self.sd


def auc_ci(y, s, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float); ok = ~np.isnan(s); y, s = y[ok], s[ok]
    if len(set(y)) < 2:
        return np.nan, np.nan, np.nan
    a = roc_auc_score(y, s); rng = np.random.default_rng(seed); b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            b.append(roc_auc_score(y[i], s[i]))
    return a, np.percentile(b, 2.5), np.percentile(b, 97.5)


def auc_diff(y, s1, s2, n=2000, seed=0):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); s1, s2 = np.asarray(s1, float), np.asarray(s2, float); ok = ~(np.isnan(s1) | np.isnan(s2)); y, s1, s2 = y[ok], s1[ok], s2[ok]
    if len(set(y)) < 2:
        return np.nan, np.nan
    d0 = roc_auc_score(y, s1) - roc_auc_score(y, s2); rng = np.random.default_rng(seed); b = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            b.append(roc_auc_score(y[i], s1[i]) - roc_auc_score(y[i], s2[i]))
    b = np.array(b); return d0, float(min(1, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight"); fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight"); plt.close(fig)


# ============================================================================= 1. segmentation
def run_segmentation(subs, cfg, rel):
    import report_common as rc
    cache = os.path.join(WORK, "seg_cache.pkl")
    C = pickle.load(open(cache, "rb")) if os.path.exists(cache) else dict(rows=[], fine=[], sweep=[], feta={}, done=set())
    alpha = None
    for tag in ("C4", "C0"):
        run = MODELS[tag]
        if not run or not os.path.exists(os.path.join(run, "best_model.pt")):
            print(f"skip {tag}: no model at {run}"); continue
        todo = [s for s in subs if (tag, s["sid"]) not in C["done"]]
        if not todo:
            continue
        model = rc.load_model(run, STUDENT)
        if tag == "C4":
            alpha = tune_alpha(model, cfg, rel)
        for s in todo:
            t0 = time.time()
            a, aff, zooms = load_ras(s["img_atlas"]); sl = rc.crop_box(a); crop = a[sl]
            pred, P = rc.segment(model, crop, cfg)
            gt = np.rint(load_ras(s["dseg"])[0]).astype(int); sp_n = load_ras(s["dseg"])[2]
            full = np.zeros(a.shape, np.int16); full[sl] = pred
            lab = to_native(np.array(LABEL_IDS, np.int16)[full], aff, s, f"crl32_{tag}")      # fine 32 -> 7 mapping
            f7 = np.zeros(lab.shape, np.int16)
            for cid, fl in CRL_TO_FETA.items():
                f7[lab == cid] = fl
            for k, name in FETA_LABELS.items():
                m = target_metrics(f7 == k, gt == k, sp_n)
                if m:
                    C["fine"].append(dict(model=tag, subject=s["sid"], group=s["group"], ga=s["ga"], tissue=name, **m))
            meth = {"C4": "S5", "C0": "S4"}[tag]; preds = {meth: student8(P).argmax(0)}
            if tag == "C4":
                maps = teacher_maps(s["sid"], sl)
                if {"medsam", "voxtell"} <= set(maps):
                    t8 = teacher8(maps, rel, "fusion"); s8 = student8(P)
                    preds.update(S1=teacher8(maps, rel, "voxtell").argmax(0), S2=teacher8(maps, rel, "medsam").argmax(0), S3=t8.argmax(0),
                                 S6=((1 - alpha["alpha"]) * s8 + alpha["alpha"] * t8).argmax(0))
                    g_at = gt_atlas(s, aff, a.shape)[sl]; g7a = np.zeros(g_at.shape, np.int16); g7a[:] = g_at
                    for al in ALPHAS:                                                     # post-hoc sensitivity, atlas space
                        C["sweep"].append(dict(subject=s["sid"], group=s["group"], alpha=al, dice=dice7(T2F[((1 - al) * s8 + al * t8).argmax(0)], g7a)))
                else:
                    print(f"  {s['sid']}: teacher maps missing (run feta_voxtell.py and MedSAM step) -> S1/S2/S3/S6 skipped")
                vml = np.array([(pred == c).sum() for c in range(1, N_CLASSES)], float) * float(np.prod(zooms)) / 1000
                xin = crop.copy(); mm = xin > 0; xin[mm] = (xin[mm] - xin[mm].mean()) / (xin[mm].std() + 1e-8)
                pooled, toks, pos = gr.encoder_features(model, torch.from_numpy(xin)[None])
                C["feta"][s["sid"]] = dict(split="feta", ga=s["ga"], subject=s["sid"], pooled=pooled, tokens=toks, pos=pos / np.array(crop.shape, np.float32),
                                           shape=crop.shape, vols=np.log(np.concatenate([vml, [vml.sum()]]) + 1e-3), vml=vml)
            for mth, t7 in preds.items():
                fa = np.zeros(a.shape, np.int16); fa[sl] = T2F[t7]
                f7c = to_native(fa, aff, s, f"feta7_{mth}")
                for k, name in FETA_LABELS.items():
                    m = target_metrics(f7c == k, gt == k, sp_n)
                    if m:
                        C["rows"].append(dict(method=mth, subject=s["sid"], group=s["group"], ga=s["ga"], tissue=name, tissue_id=k, **m))
            d = {mth: np.mean([x["dice"] for x in C["rows"] if x["subject"] == s["sid"] and x["method"] == mth]) for mth in preds}
            C["done"].add((tag, s["sid"])); pickle.dump(C, open(cache, "wb"))
            print(f"  [{tag}] {s['sid']} {s['group']:12s} GA {s['ga']:5.1f}  " + "  ".join(f"{k} {v:.3f}" for k, v in sorted(d.items())) + f"  ({time.time() - t0:.0f} s)", flush=True)
        del model; torch.cuda.empty_cache()
    return C


def seg_tables(C):
    S = pd.DataFrame(C["rows"]); S["method_name"] = S.method.map(METHODS); S.to_csv(os.path.join(TAB, "seg_metrics_subject.csv"), index=False)
    pd.DataFrame(C["fine"]).to_csv(os.path.join(TAB, "seg_metrics_subject_fine.csv"), index=False)
    summ, st = [], []
    for (mth, grp), d in pd.concat([S, S.assign(group="all")]).groupby(["method", "group"]):
        for t, dd in d.groupby("tissue"):
            for met in ("dice", "iou", "hd95_mm", "assd_mm", "nsd_1mm", "vol_similarity"):
                summ.append(dict(method=METHODS[mth], group=grp, tissue=t, metric=met, **describe(dd[met])))
        for met in ("dice", "hd95_mm", "nsd_1mm"):
            summ.append(dict(method=METHODS[mth], group=grp, tissue="MEAN (7 tissues)", metric=met, **describe(d.groupby("subject")[met].mean())))
    pd.DataFrame(summ).to_csv(os.path.join(TAB, "seg_summary.csv"), index=False)
    for grp in ("all", "neurotypical", "pathological"):
        d = S if grp == "all" else S[S.group == grp]
        W = d.pivot_table(index="subject", columns="method", values="dice", aggfunc="mean").dropna()
        if W.shape[1] >= 3 and len(W) >= 3:
            chi, p = stats.friedmanchisquare(*[W[c] for c in W]); st.append(dict(test="Friedman (mean Dice, all methods)", group=grp, a="", b="", p=p, statistic=chi, n=len(W)))
        rows = []
        pairs = [("S5", m) for m in W.columns if m != "S5"] + ([("S6", "S5")] if {"S5", "S6"} <= set(W) else []) + ([("S3", "S4")] if {"S3", "S4"} <= set(W) else [])
        for a_, b_ in pairs:
            if {a_, b_} <= set(W):
                rows.append(dict(test="Wilcoxon (mean Dice)", group=grp, a=METHODS[a_], b=METHODS[b_], mean_a=W[a_].mean(), mean_b=W[b_].mean(),
                                 delta=(W[a_] - W[b_]).mean(), **paired_test(W[a_], W[b_])))
        for t in FETA_LABELS.values():
            T = d[d.tissue == t].pivot_table(index="subject", columns="method", values="dice")
            if {"S5", "S4"} <= set(T):
                rows.append(dict(test=f"Wilcoxon Dice {t}", group=grp, a=METHODS["S5"], b=METHODS["S4"], mean_a=T.S5.mean(), mean_b=T.S4.mean(),
                                 delta=(T.S5 - T.S4).mean(), **paired_test(T.S5, T.S4)))
        ok = [r for r in rows if not np.isnan(r["p"])]
        for r, q in zip(ok, holm([r["p"] for r in ok])):
            r["p_holm"] = q
        st += rows
    pd.DataFrame(st).to_csv(os.path.join(TAB, "seg_stats.csv"), index=False)
    if C["sweep"]:
        SW = pd.DataFrame(C["sweep"]); SW.to_csv(os.path.join(TAB, "seg_alpha_sweep_posthoc.csv"), index=False)
    print("\nFeTA segmentation, mean Dice over 7 tissues (same 8->7 mapping for all methods):")
    print(S.groupby(["method", "group"]).dice.mean().unstack().rename(index=METHODS).round(4).to_string())
    return S


# ============================================================================= 2. GA
def run_ga(subs, feta):
    crl = pickle.load(open(os.path.join(gr.GA_ROOT, "features_C4.pkl"), "rb"))
    data = dict(crl); data.update({k: {kk: vv for kk, vv in v.items() if kk != "vml"} for k, v in feta.items()})
    cache = os.path.join(WORK, "ga_heads.pkl")
    if os.path.exists(cache):
        R = pickle.load(open(cache, "rb"))
    else:
        if QUICK:
            gr.SEEDS[:] = [0]
        R = gr.run_heads(data, gr.age_anchors(), gr.HEADS, "C4_feta"); pickle.dump(R, open(cache, "wb"))
    best = "LangGuided" if "LangGuided" in R else min(R, key=lambda h: np.abs(R[h]["val"][2] - R[h]["val"][1]).mean())
    grp = {s["sid"]: s["group"] for s in subs}; rows, st = [], []
    for h, r in R.items():
        k, y, p = r["feta"]
        for g in ("all", "neurotypical", "pathological"):
            i = np.array([g == "all" or grp.get(x) == g for x in k])
            if i.sum() >= 3:
                rows.append(dict(head=gr.HEAD_DESC[h], group=g, **gr.metrics(y[i], p[i])))
    k, y, pb = R[best]["feta"]; ab = np.abs(pb - y)
    for h in R:
        if h != best:
            st.append(dict(test="Wilcoxon |error| on FeTA", a=gr.HEAD_DESC[best], b=gr.HEAD_DESC[h], mean_a=ab.mean(),
                           mean_b=np.abs(R[h]["feta"][2] - y).mean(), **paired_test(ab, np.abs(R[h]["feta"][2] - y))))
    ok = [r for r in st if not np.isnan(r["p"])]
    for r, q in zip(ok, holm([r["p"] for r in ok])):
        r["p_holm"] = q
    gap = pb - y; gn = gap[[grp.get(x) == "neurotypical" for x in k]]; gp = gap[[grp.get(x) == "pathological" for x in k]]
    if len(gn) >= 3 and len(gp) >= 3:
        st.append(dict(test="Mann-Whitney brain-age gap neurotypical vs pathological", mean_a=gn.mean(), mean_b=gp.mean(), p=stats.mannwhitneyu(gn, gp).pvalue))
        st.append(dict(test="Mann-Whitney |gap|", mean_a=np.abs(gn).mean(), mean_b=np.abs(gp).mean(), p=stats.mannwhitneyu(np.abs(gn), np.abs(gp)).pvalue))
    if "feta_sd" in R[best] and len(ab) >= 5:
        rho, p = stats.spearmanr(R[best]["feta_sd"], ab); st.append(dict(test="Spearman H7 uncertainty vs |error| (FeTA)", statistic=rho, p=p, n=len(ab)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "ga_feta.csv"), index=False); pd.DataFrame(st).to_csv(os.path.join(TAB, "ga_feta_stats.csv"), index=False)
    GR = pd.DataFrame(rows); print(f"\nFeTA GA (all heads):"); print(GR[GR.group == "all"][["head", "MAE_weeks", "Pearson_r", "CCC", "bias"]].round(3).to_string(index=False))
    gap_thr = float(np.percentile(np.abs(R[best]["val"][2] - R[best]["val"][1]), 95))
    return R, best, gap_thr, crl


# ============================================================================= main
def validation_page(s, sid_rows, f7_native, gt, pdf_path_png):
    def page(pdf):
        img = load_ras(s["image"])[0]; cm = ListedColormap([(0, 0, 0, 0)] + [plt.cm.tab10(i) for i in range(7)])
        fig = plt.figure(figsize=(8.27, 11.0), facecolor="white"); gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.9])
        for j, axis in enumerate((2, 1, 0)):
            k = sc._mid(gt, axis)
            for r_, (lab, t) in enumerate(((gt, "manual (FeTA)"), (f7_native, "proposed C4"))):
                a = fig.add_subplot(gs[r_, j]); a.imshow(np.rot90(np.take(img, k, axis=axis)), cmap="gray")
                a.imshow(np.ma.masked_equal(np.rot90(np.take(lab, k, axis=axis)), 0), cmap=cm, vmin=0, vmax=7, alpha=0.5, interpolation="nearest")
                a.set_title(f"{['axial', 'coronal', 'sagittal'][j]} — {t}", fontsize=8); a.axis("off")
        a = fig.add_subplot(gs[2, :]); a.axis("off")
        T = sid_rows.pivot_table(index="tissue", columns="method", values="dice")
        cols = [m for m in METHODS if m in T]
        cell = [[f"{T.loc[t, m]:.2f}" if t in T.index else "" for m in cols] for t in FETA_LABELS.values()]
        cell.append([f"{T[m].mean():.2f}" for m in cols])
        tb = a.table(cellText=cell, rowLabels=list(FETA_LABELS.values()) + ["MEAN"], colLabels=[SHORT[m] for m in cols], loc="center", cellLoc="center")
        tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 1.3)
        a.set_title(f"Dice vs manual labels for this subject (FeTA label: {s['pathology']}) — evaluation only, not part of the clinical output", fontsize=8)
        h = [plt.Rectangle((0, 0), 1, 1, color=plt.cm.tab10(i)) for i in range(7)]
        fig.legend(h, list(FETA_LABELS.values()), loc="upper center", ncol=7, fontsize=7, frameon=False, bbox_to_anchor=(0.5, 0.995))
        fig.suptitle(f"{s['sid']} — validation against manual segmentation", fontsize=11, y=0.965)
        plt.tight_layout(rect=(0, 0, 1, 0.95)); pdf.savefig(fig); fig.savefig(pdf_path_png, dpi=110); plt.close(fig)
    return page


def main():
    subs = subjects()
    ok = []
    for i, s in enumerate(subs):
        t0 = time.time()
        try:
            s["img_atlas"], s["xf"] = prepare(s); ok.append(s)
            print(f"  prepared {i + 1}/{len(subs)} {s['sid']} ({time.time() - t0:.0f} s)", flush=True)
        except Exception as e:
            print(f"  SKIPPED {s['sid']} (GA {s['ga']}): registration failed - {str(e)[:200]}", flush=True)
    if len(ok) < len(subs):
        print(f"WARNING: {len(subs) - len(ok)} subject(s) skipped (see SKIPPED lines); continuing with {len(ok)}")
    subs = ok
    if "--prepare" in sys.argv:
        print("registration done; QC images in", os.path.join(WORK, "qc"), "\nnext: conda activate voxtell && python feta_voxtell.py"); return
    import make_teachers as mk
    import report_common as rc
    mk.TEACHER_ROOT = TEACH; os.makedirs(TEACH, exist_ok=True)
    try:
        mk.medsam_maps([dict(scan=s["sid"], image=s["img_atlas"], label=s["img_atlas"]) for s in subs])
    except FileNotFoundError as e:
        print(f"WARNING: MedSAM head not found ({e.filename}) -> reports continue without the MedSAM teacher. "
              "Set MEDSAM_HEAD=/path/to/head.pt to include it.")
    cfg = kc.baseline_cfg(STUDENT); rel = kc.teacher_reliability().numpy()

    # ---- 1. segmentation
    C = run_segmentation(subs, cfg, rel); S = seg_tables(C); feta = C["feta"]
    # ---- 2. GA
    R, best, gap_thr, crl = run_ga(subs, feta)
    keys = list(R[best]["feta"][0]); H = {}
    for i, k in enumerate(keys):
        H[k] = dict(ga_pred=float(R[best]["feta"][2][i]), ga_sd=float(R[best]["feta_sd"][i]) if "feta_sd" in R[best] else np.nan,
                    dist=R[best]["feta_dist"][i] if "feta_dist" in R[best] else None, att=R[best]["feta_att"][i] if "feta_att" in R[best] else None,
                    pos=feta[k]["pos"])
    # ---- 3 + 4. analysis per subject (pass 1: scores), calibration, reports (pass 2)
    norm = Normative(crl); model = rc.load_model(MODELS["C4"], STUDENT); ref = rc.Reference(model, cfg)
    rows, keep = [], {}
    for s in subs:
        sid = s["sid"]
        if sid not in feta:
            continue
        a, aff, zooms = load_ras(s["img_atlas"]); r = rc.measure_array(model, cfg, a, zooms)
        maps = teacher_maps(sid, r["sl"])
        vt = json.load(open(os.path.join(WORK, "voxtell", f"{sid}.json"))) if os.path.exists(os.path.join(WORK, "voxtell", f"{sid}.json")) else None
        vt_find = {p: v / max(vt.get("brain_ml", 0) or r["m"]["vol_whole_brain"], 1e-3) for p, v in vt["volumes_ml"].items() if p in vt.get("finding_prompts", [])} if vt else {}
        info = rc.analyse(r, ref, s["ga"], maps, H.get(sid), rel, gap_limit=max(2.0, gap_thr))
        z1 = norm.z(coarse_volumes(feta[sid]["vml"]), s["ga"])
        row = dict(subject=sid, group=s["group"], pathology=s["pathology"], ga=s["ga"], ga_pred=info["ga_pred"], ga_sd=info["ga_sd"],
                   brain_age_gap=info["ga_pred"] - s["ga"], A1_volumetric_maxz=float(np.abs(z1).max()), A2_deviation_score=info["score"],
                   A3_abs_gap=abs(info["ga_pred"] - s["ga"]), A4_voxtell_findings=float(sum(vt_find.values())) if vt_find else np.nan,
                   z_ventricles=info["z"].get("vol_ventricles", np.nan), **{f"vt_{p}": v for p, v in vt_find.items()})
        row["A5_vlm_framework"] = max(row["A2_deviation_score"] / ref.threshold, row["A3_abs_gap"] / max(2.0, gap_thr))
        rows.append(row); keep[sid] = (s, info)
        del r
    SM = pd.DataFrame(rows)
    # secondary: calibrated probability (5-fold CV on FeTA, out-of-fold)
    SM["A6_calibrated_prob"] = np.nan
    y = (SM.group == "pathological").astype(int).values
    if len(set(y)) == 2 and min(y.sum(), (1 - y).sum()) >= 2:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        X = SM[["A2_deviation_score", "A3_abs_gap", "z_ventricles", "A4_voxtell_findings"]].copy()
        X = X.loc[:, X.notna().any()].fillna(X.median()).values
        cv = StratifiedKFold(n_splits=int(min(5, y.sum(), (1 - y).sum())), shuffle=True, random_state=0)
        SM["A6_calibrated_prob"] = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)), X, y, cv=cv, method="predict_proba")[:, 1]
    # reports
    srows = []
    for i, row in SM.iterrows():
        s, info = keep[row.subject]; sid = s["sid"]
        a, aff, zooms = load_ras(s["img_atlas"]); r = rc.measure_array(model, cfg, a, zooms)
        info = rc.analyse(r, ref, s["ga"], teacher_maps(sid, r["sl"]), H.get(sid), rel, gap_limit=max(2.0, gap_thr))
        if not np.isnan(row.A6_calibrated_prob):
            info["prob_abnormal"] = float(row.A6_calibrated_prob); info["prob_source"] = "FeTA (5-fold)"
        vtf = {c[3:]: row[c] for c in SM.columns if c.startswith("vt_") and not pd.isna(row[c])}
        extra_txt = (["", "Language-model evidence (VoxTell free-text prompts, % of brain):"] + [f"  - '{p}': {100 * v:.2f} %" for p, v in vtf.items()]) if vtf else []
        sd = os.path.join(OUT, "subjects", sid); os.makedirs(sd, exist_ok=True)
        gt = np.rint(load_ras(s["dseg"])[0]).astype(int); p5 = os.path.join(sd, "segmentation_feta7_S5.nii.gz")
        f7 = np.rint(load_ras(p5)[0]).astype(int) if os.path.exists(p5) else np.zeros_like(gt)
        page = validation_page(s, S[S.subject == sid], f7, gt, os.path.join(sd, "page5_validation.png"))
        rc.write_outputs(dict(id=sid, ga=s["ga"], dataset="FeTA 2.4 (external)", out=OUT, sequence="T2-weighted, super-resolution 3D reconstruction"),
                         r, info, ref, extra_pages=[page], extra_txt=extra_txt + ["", f"Evaluation only: FeTA label = {s['pathology']}"],
                         extra_json=dict(voxtell_finding_fraction=vtf, feta_label=s["pathology"],
                                         dice_vs_manual={t: float(v) for t, v in S[(S.subject == sid) & (S.method == "S5")].set_index("tissue").dice.items()}))
        dm = S[(S.subject == sid) & (S.method == "S5")].set_index("tissue").dice
        srows.append(dict(**rc.summary_row(dict(id=sid, ga=s["ga"]), info), group=s["group"],
                          **{f"dice_{F2REG[k]}": dm.get(n, np.nan) for k, n in FETA_LABELS.items()}))
        SM.loc[i, "impression"] = info["impression"]; SM.loc[i, "confidence"] = info["confidence"]; SM.loc[i, "abnormality_index"] = info["percentile"]
        print(f"  report {sid} ({s['group']}): {info['impression']} ({info['confidence']})", flush=True)
        del r
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False); SM.to_csv(os.path.join(TAB, "summary.csv"), index=False)
    RS = pd.DataFrame(srows); RS.to_csv(os.path.join(TAB, "report_measurements.csv"), index=False)
    V = rc.cohort_figures(RS, ref, FIG, "FeTA 2.4 (external)"); V.to_csv(os.path.join(TAB, "explanation_validity.csv"), index=False)

    # ---- 4. abnormality detection table
    ab = []
    if SM.group.nunique() == 2:
        thr = {"A1_volumetric_maxz": (norm.threshold, "CRL validation 95th pct"), "A2_deviation_score": (ref.threshold, "CRL validation 95th pct"),
               "A3_abs_gap": (max(2.0, gap_thr), "CRL validation 95th pct of |GA error| (min 2 weeks)"), "A4_voxtell_findings": (np.nan, "none (threshold-free AUC)"),
               "A5_vlm_framework": (1.0, "either A2 or A3 above its threshold"), "A6_calibrated_prob": (0.5, "0.5 (5-fold CV on FeTA, secondary)")}
        names = {"A1_volumetric_maxz": "A1 volumetric normative max|z|", "A2_deviation_score": "A2 clinical deviation score (volumes + biometry)",
                 "A3_abs_gap": "A3 |brain-age gap| (H7 VLM)", "A4_voxtell_findings": "A4 VoxTell finding prompts (zero-shot)",
                 "A5_vlm_framework": "A5 VLM framework (A2 or A3)", "A6_calibrated_prob": "A6 calibrated (supervised, 5-fold CV)"}
        for c, (t, src) in thr.items():
            if SM[c].notna().sum() < 4:
                continue
            a_, lo, hi = auc_ci(y, SM[c]); d, pd_ = auc_diff(y, SM[c], SM.A1_volumetric_maxz) if c != "A1_volumetric_maxz" else (np.nan, np.nan)
            pr = SM[c].values > t if not np.isnan(t) else None
            ab.append(dict(score=names[c], AUC=a_, AUC_ci_low=lo, AUC_ci_high=hi, delta_AUC_vs_A1=d, p_vs_A1=pd_, threshold=t, threshold_source=src,
                           sensitivity=(pr & (y == 1)).sum() / max(1, y.sum()) if pr is not None else np.nan,
                           specificity=(~pr & (y == 0)).sum() / max(1, (1 - y).sum()) if pr is not None else np.nan,
                           n_pathological=int(y.sum()), n_neurotypical=int((1 - y).sum())))
        for c in [c for c in SM.columns if c.startswith("vt_")]:
            a_, lo, hi = auc_ci(y, SM[c]); ab.append(dict(score=f"   VoxTell prompt '{c[3:]}'", AUC=a_, AUC_ci_low=lo, AUC_ci_high=hi))
        if SM.pathology.nunique() > 2:
            for pth, d in SM[SM.group == "pathological"].groupby("pathology"):
                ab.append(dict(score=f"detection rate (A5) — {pth}", sensitivity=(d.A5_vlm_framework > 1).mean(), n_pathological=len(d)))
    AB = pd.DataFrame(ab); AB.to_csv(os.path.join(TAB, "abnormality.csv"), index=False)
    if len(AB):
        print("\nNormal vs abnormal on FeTA:"); print(AB[["score", "AUC", "AUC_ci_low", "AUC_ci_high", "sensitivity", "specificity"]].round(3).to_string(index=False))
    figures(S, C, R, best, subs, SM, AB)
    print("\nresults ->", OUT)


def figures(S, C, R, best, subs, SM, AB):
    grp = {s["sid"]: s["group"] for s in subs}; ms = [m for m in METHODS if m in set(S.method)]
    groups = [g for g in ("neurotypical", "pathological") if g in set(S.group)]
    fig, ax = plt.subplots(len(groups) + 1, 1, figsize=(13, 4 * (len(groups) + 1)), facecolor="white")
    ts = list(FETA_LABELS.values()) + ["MEAN"]
    for a, g in zip(ax, ["all"] + groups):
        d = S if g == "all" else S[S.group == g]; w = 0.8 / len(ms)
        for i, m in enumerate(ms):
            dm = d[d.method == m]
            vals = [dm[dm.tissue == t].dice for t in ts[:-1]] + [dm.groupby("subject").dice.mean()]
            bp = a.boxplot(vals, positions=np.arange(len(ts)) + (i - (len(ms) - 1) / 2) * w, widths=w * 0.9, patch_artist=True, showfliers=False)
            for b in bp["boxes"]:
                b.set_facecolor(MCOL[m]); b.set_alpha(0.85)
            a.plot([], [], color=MCOL[m], lw=6, label=METHODS[m])
        a.set_xticks(range(len(ts))); a.set_xticklabels(ts, fontsize=8); a.set_ylim(0, 1); a.set_ylabel("Dice vs manual")
        a.set_title(f"FeTA — {g}", fontsize=10); a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=7, ncol=3); save(fig, "fig_feta1_dice_methods")
    if C["sweep"]:
        SW = pd.DataFrame(C["sweep"]); fig, a = plt.subplots(figsize=(5.5, 4), facecolor="white")
        for g, cc in (("all", "k"), ("neurotypical", "#4C72B0"), ("pathological", "#C44E52")):
            d = SW if g == "all" else SW[SW.group == g]
            if len(d):
                m = d.groupby("alpha").dice.mean(); a.plot(m.index, m.values, "o-", color=cc, label=g)
        a.set_xlabel("a (weight of VLM teachers at test time)"); a.set_ylabel("mean Dice (atlas space)"); a.legend(frameon=False, fontsize=8)
        a.set_title("Post-hoc sensitivity: C4 + VLM guidance", fontsize=9); a.spines[["top", "right"]].set_visible(False); save(fig, "fig_feta6_alpha_sweep")
    k, y, p = R[best]["feta"]; c = ["#4C72B0" if grp.get(x) == "neurotypical" else "#C44E52" for x in k]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), facecolor="white")
    ax[0].scatter(y, p, c=c, s=18); ax[0].plot([19, 38], [19, 38], "k--", lw=0.8)
    if "feta_sd" in R[best]:
        ax[0].errorbar(y, p, yerr=R[best]["feta_sd"], fmt="none", ecolor="gray", alpha=0.4, lw=0.8)
    ax[0].set_xlabel("clinical GA (weeks)"); ax[0].set_ylabel("estimated GA"); ax[0].set_title(f"FeTA GA — {gr.HEAD_DESC[best]}", fontsize=10)
    hs = list(R); mae = [np.abs(R[h]["feta"][2] - R[h]["feta"][1]).mean() for h in hs]
    ax[1].bar(range(len(hs)), mae, color=["#C44E52" if h == best else "#8c8c8c" for h in hs]); ax[1].set_xticks(range(len(hs)))
    ax[1].set_xticklabels([gr.HEAD_DESC[h] for h in hs], rotation=35, ha="right", fontsize=7); ax[1].set_ylabel("MAE (weeks)"); ax[1].set_title("GA heads on FeTA", fontsize=10)
    gaps = [[pp - yy for kk, yy, pp in zip(k, y, p) if grp.get(kk) == g] for g in groups]
    ax[2].boxplot(gaps, widths=0.5); ax[2].set_xticks(range(1, len(groups) + 1)); ax[2].set_xticklabels(groups); ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_ylabel("brain-age gap (weeks)"); ax[2].set_title("Brain-age gap by group", fontsize=10)
    for q in ax:
        q.spines[["top", "right"]].set_visible(False)
    save(fig, "fig_feta2_ga")
    if len(AB) and SM.group.nunique() == 2:
        from sklearn.metrics import roc_curve
        yb = (SM.group == "pathological").astype(int).values
        fig, a = plt.subplots(figsize=(5.5, 5), facecolor="white")
        for col, cc in (("A1_volumetric_maxz", "#8c8c8c"), ("A2_deviation_score", "#4C72B0"), ("A3_abs_gap", "#55A868"), ("A4_voxtell_findings", "#8172B2"),
                        ("A5_vlm_framework", "#C44E52"), ("A6_calibrated_prob", "#DD8452")):
            v = SM[col].values.astype(float); ok = ~np.isnan(v)
            if ok.sum() >= 4 and len(set(yb[ok])) == 2:
                fpr, tpr, _ = roc_curve(yb[ok], v[ok]); au = auc_ci(yb, v)[0]
                a.plot(fpr, tpr, color=cc, label=f"{col.split('_')[0]} {col.split('_', 1)[1].replace('_', ' ')} (AUC {au:.2f})")
        a.plot([0, 1], [0, 1], "k--", lw=0.8); a.set_xlabel("1 − specificity"); a.set_ylabel("sensitivity"); a.legend(frameon=False, fontsize=7)
        a.set_title("Normal vs abnormal on FeTA", fontsize=10); a.spines[["top", "right"]].set_visible(False); save(fig, "fig_feta3_roc")
        vcols = [c for c in SM.columns if c.startswith("vt_")]
        if vcols:
            fig, axs = plt.subplots(1, len(vcols), figsize=(3 * len(vcols), 3.5), facecolor="white"); axs = np.atleast_1d(axs)
            for a, c in zip(axs, vcols):
                a.boxplot([100 * SM[SM.group == g][c].dropna() for g in groups], widths=0.5); a.set_xticks(range(1, len(groups) + 1)); a.set_xticklabels(groups, fontsize=7)
                a.set_title(f"'{c[3:]}'", fontsize=8); a.set_ylabel("% of brain", fontsize=8); a.spines[["top", "right"]].set_visible(False)
            fig.suptitle("VoxTell free-text finding prompts (zero-shot)", fontsize=10); plt.tight_layout(); save(fig, "fig_feta7_voxtell_findings")
    pick = [s for s in subs if s["group"] == "neurotypical"][:2] + [s for s in subs if s["group"] == "pathological"][:2]
    show = [m for m in ("S1", "S2", "S3", "S4", "S5", "S6") if m in ms]
    if pick and show:
        cm = ListedColormap([(0, 0, 0, 0)] + [plt.cm.tab10(i) for i in range(7)])
        fig, ax = plt.subplots(len(pick), len(show) + 1, figsize=(2.3 * (len(show) + 1), 2.4 * len(pick)), facecolor="white", squeeze=False)
        for r_, s in enumerate(pick):
            img = load_ras(s["image"])[0]; gt = np.rint(load_ras(s["dseg"])[0]).astype(int); k = sc._mid(gt, 2)
            for c_, (lab, t) in enumerate([(gt, "manual")] + [(None, m) for m in show]):
                if lab is None:
                    p_ = os.path.join(OUT, "subjects", s["sid"], f"segmentation_feta7_{t}.nii.gz")
                    lab = np.rint(load_ras(p_)[0]).astype(int) if os.path.exists(p_) else np.zeros_like(gt)
                a = ax[r_, c_]; a.imshow(np.rot90(img[:, :, k]), cmap="gray"); a.imshow(np.ma.masked_equal(np.rot90(lab[:, :, k]), 0), cmap=cm, vmin=0, vmax=7, alpha=0.5, interpolation="nearest")
                a.axis("off"); a.set_title((METHODS[t].split(" (")[0] if t in METHODS else t) + (f"\n{s['sid']} {s['group'][:5]}" if c_ == 0 else ""), fontsize=7)
        plt.tight_layout(); save(fig, "fig_feta5_qualitative_methods")


if __name__ == "__main__":
    main()

