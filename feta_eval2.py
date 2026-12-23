"""
feta_eval2.py — FeTA 2.4 external validation, version 2 (domain-shift corrections). Results in results_feta2/;
version 1 (feta_eval.py, results_feta/) is NOT modified, so both can be compared and reported.
=====================================================================================================================
What v1 showed (results_feta/): the CRL-trained students degrade on FeTA (mean Dice 0.50, HD95 ~17 mm) while the
zero-shot VLM VoxTell holds up (0.65, HD95 4.5 mm); CRL-referenced normal ranges flag every FeTA fetus (AUC < 0.5);
GA is biased (+2.2 weeks in neurotypical fetuses). v2 adds corrections that use NO FeTA manual labels, or use FeTA
neurotypical controls only through leave-one-out (LOO) — every change is reported next to its v1 value.

 1. Input harmonisation for the students (label-free): brain mask from the VoxTell "brain" map (largest component,
    filled, dilated 2 voxels) + histogram matching of the brain to the GA-matched CRL atlas.
      S4h C0 + harmonisation, S5h C4 + harmonisation (v2 proposed), S5m C4 + brain mask only (ablation)
 2. Test-time VLM guidance with a site-calibrated weight: S6h = (1-a) C4h + a (MedSAM+VoxTell fusion), a chosen for
    each subject by leave-one-subject-out on the OTHER FeTA subjects (nested, no subject's own labels).
 2b. Reliability-aware VLM fusion (RAF), the v2 proposed segmentation: for every brain structure separately, the
    framework decides how much to trust the C4 student vs the VLM evidence (VoxTell alone or MedSAM+VoxTell fusion):
    p_j = (1-a_j) C4h_j + a_j VLM_j, (source, a_j) per structure chosen on labelled FeTA cases that are NOT the
    evaluated subject. S7 = leave-one-subject-out; S7k5 = only 5 labelled FeTA cases (3 random draws, the 5 cases
    themselves are never scored); S7c0 = the same procedure with the no-KD student C0h (does distillation help?).
    Note: S7/S7k5 use a few labelled target-site cases (site calibration) — reported as such.
 3. GA calibration: linear recalibration of each head fitted on FeTA neurotypical fetuses (LOO for neurotypicals).
    Reported for v1 inputs and v2 (harmonised) inputs, raw and calibrated.
 4. Site-calibrated normal reference: GA-dependent normal ranges of every measurement re-estimated from the FeTA
    neurotypical fetuses (LOO), thresholds = 95th percentile of the LOO neurotypical scores.
      B1 deviation score (volumes + biometry)   B2 ventricle volume z   B3 |calibrated brain-age gap| (H7)
      B4 VoxTell "enlarged lateral ventricles" z vs neurotypicals (zero-shot language evidence)
      B5 VLM framework v2 = max(B1, B3, B4 each / its threshold)   B6 supervised logistic (B1-B4), 5-fold CV
 5. Reports regenerated with the site-calibrated reference, VoxTell language findings and the calibrated GA.
 6. Diagnostics (evaluation only): fraction of non-zero input voxels outside the (dilated) manual brain labels.
Run (base env; needs results_feta/ from feta_eval.py: registrations, teacher maps, VoxTell prompts):
  python feta_eval2.py          (same FETA_DIR / MEDSAM_HEAD exports as feta_eval.py)
Output: results_feta2/ {pdf, subjects, reports, tables (incl. compare_v1_v2.csv), article_figures, summary.csv}
"""
import os, sys, json, time, pickle
import numpy as np, pandas as pd, nibabel as nib, torch
from scipy import stats, ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import feta_eval as fe
import kd_common as kc
import seg_common as sc
import report_common as rc
import ga_regression as gr
from zs_common import target_metrics

QUICK = fe.QUICK
V1 = fe.OUT                                                     # results_feta (read only)
OUT = "/tmp/feta2_quick" if QUICK else os.environ.get("FETA2_RESULTS", os.path.join(kc.SEG, "results_feta2"))
WORK2, TAB, FIG = (os.path.join(OUT, d) for d in ("work", "tables", "article_figures"))
for d in (WORK2, TAB, FIG, os.path.join(WORK2, "fused"), os.path.join(OUT, "subjects"), os.path.join(OUT, "reports"), os.path.join(OUT, "pdf")):
    os.makedirs(d, exist_ok=True)
fe.OUT = OUT                                                    # fe.to_native now writes segmentations into results_feta2
VARIANTS = [("C4", "MH", "S5h"), ("C0", "MH", "S4h"), ("C4", "M", "S5m")]
METHODS = {**fe.METHODS, "S4h": "S4h C0 + input harmonisation", "S5h": "S5h C4 + input harmonisation (v2)",
           "S5m": "S5m C4 + brain mask only", "S6h": "S6h C4h + VLM guidance (a leave-one-out)",
           "S7": "S7 C4h + reliability-aware VLM fusion (per-structure, leave-one-out) — proposed",
           "S7c0": "S7c0 C0h + reliability-aware VLM fusion (same procedure, no-KD student)",
           "S7k5": "S7k5 C4h + reliability-aware VLM fusion (5 labelled FeTA cases, 3 draws)"}
SHORT = {**fe.SHORT, "S4h": "S4h C0h", "S5h": "S5h C4h", "S5m": "S5m C4m", "S6h": "S6h C4h+VLM", "S7": "S7 C4h+RAF", "S7c0": "S7c0 C0h+RAF", "S7k5": "S7k5 C4h+RAF(5)"}
MCOL = {**fe.MCOL, "S4h": "#5a5a5a", "S5h": "#E9A23B", "S5m": "#F2C57C", "S6h": "#8B1E3F", "S7": "#B2182B", "S7c0": "#9E9E9E", "S7k5": "#D6604D"}
ORDER = ["S1", "S2", "S3", "S4", "S5", "S6", "S4h", "S5m", "S5h", "S6h", "S7c0", "S7k5", "S7"]
F2T = np.zeros(8, np.int16)
for _j in range(1, 8):
    F2T[fe.T2F[_j]] = _j                                        # FeTA tissue label -> target index
SOURCES = ("voxtell", "fusion")                                 # VLM evidence the fusion can draw on, per structure
K_SHOT, K_DRAWS = (2, 2) if QUICK else (5, 3)
ALPHAS = fe.ALPHAS
MINFIT = 1 if QUICK else 8


# ============================================================================= harmonisation
def brain_mask(sid, shape):
    p = os.path.join(fe.TEACH, "VoxTell", f"{sid}.npy")
    if not os.path.exists(p):
        return None
    b = np.load(p, mmap_mode="r")[0] > 127
    if b.shape != tuple(shape) or not b.any():
        return None
    lab, n = ndimage.label(b); b = lab == (1 + int(np.argmax(ndimage.sum(b, lab, range(1, n + 1)))))
    return ndimage.binary_dilation(ndimage.binary_fill_holes(b), iterations=2)


def harmonise(a, s, mode):
    x = np.clip(np.nan_to_num(a), 0, None).astype(np.float32); m = brain_mask(s["sid"], a.shape) if "M" in mode else None
    if m is not None:
        x = x * m
    if "H" in mode:
        ref = fe.load_ras(fe.atlas_file(s["ga"]))[0]
        if ref.shape == x.shape:
            import ants
            h = ants.histogram_match_image(ants.from_numpy(x), ants.from_numpy(ref.astype(np.float32)), use_threshold_at_mean_intensity=True).numpy()
            x = np.where(x > 0, np.clip(h, 1e-3, None), 0).astype(np.float32)
    return x


def input_diag(s):
    img, _, zo = fe.load_ras(s["image"]); gt = np.rint(fe.load_ras(s["dseg"])[0]) > 0
    nz = img > 0; gd = ndimage.binary_dilation(gt, iterations=3); v = float(np.prod(zo)) / 1000
    return dict(subject=s["sid"], group=s["group"], ga=s["ga"], nonzero_ml=nz.sum() * v, labelled_brain_ml=gt.sum() * v,
                frac_nonzero_outside_brain=float((nz & ~gd).sum() / max(1, nz.sum())), voxtell_mask=brain_mask(s["sid"], fe.load_ras(s["img_atlas"])[0].shape) is not None)


# ============================================================================= 1-2 segmentation
def metrics_rows(name, s, f7, gt, sp):
    out = []
    for k, t in fe.FETA_LABELS.items():
        m = target_metrics(f7 == k, gt == k, sp)
        if m:
            out.append(dict(method=name, subject=s["sid"], group=s["group"], ga=s["ga"], tissue=t, tissue_id=k, **m))
    return out


def run_seg(subs, cfg, rel):
    cache = os.path.join(WORK2, "seg2_cache.pkl")
    C = pickle.load(open(cache, "rb")) if os.path.exists(cache) else dict(rows=[], diag=[], feta={}, done=set(), sweep={}, alpha={})
    S = {s["sid"]: s for s in subs}
    if not C["diag"]:
        C["diag"] = [input_diag(s) for s in subs]; pickle.dump(C, open(cache, "wb"))
    for tag, mode, name in VARIANTS:
        todo = [s for s in subs if (name, s["sid"]) not in C["done"]]
        if not todo or not os.path.exists(os.path.join(fe.MODELS[tag], "best_model.pt")):
            continue
        model = rc.load_model(fe.MODELS[tag], fe.STUDENT)
        for s in todo:
            t0 = time.time(); a, aff, zooms = fe.load_ras(s["img_atlas"]); x = harmonise(a, s, mode)
            sl = rc.crop_box(x); pred, P = rc.segment(model, x[sl], cfg)
            gt = np.rint(fe.load_ras(s["dseg"])[0]).astype(int); sp_n = fe.load_ras(s["dseg"])[2]
            s8 = fe.student8(P); preds = {name: s8.argmax(0)}
            if name in ("S5h", "S4h"):
                maps = fe.teacher_maps(s["sid"], sl)
                if {"medsam", "voxtell"} <= set(maps):
                    g7t = F2T[np.clip(fe.gt_atlas(s, aff, a.shape)[sl], 0, 7)]; q = lambda v: (np.clip(v, 0, 1) * 255).round().astype(np.uint8)
                    tp = os.path.join(WORK2, "probs", f"{s['sid']}_teach.npz"); os.makedirs(os.path.dirname(tp), exist_ok=True)
                    T8 = {src: fe.teacher8(maps, rel, src) for src in SOURCES}
                    if not os.path.exists(tp):
                        np.savez_compressed(tp, sl=np.array([[u.start, u.stop] for u in sl]), **{src: q(v) for src, v in T8.items()})
                    np.savez_compressed(os.path.join(WORK2, "probs", f"{s['sid']}_{name}.npz"), s8=q(s8))
                    sw = {}
                    for src, t8 in T8.items():
                        for al in ALPHAS:
                            lab = ((1 - al) * s8 + al * t8).argmax(0)
                            sw[(src, float(al))] = np.array([2 * ((lab == j) & (g7t == j)).sum() / max(1, (lab == j).sum() + (g7t == j).sum()) if (g7t == j).any() else np.nan
                                                             for j in range(1, 8)])
                    C.setdefault("sweep7", {}).setdefault(name, {})[s["sid"]] = sw
            if name == "S5h":
                maps = fe.teacher_maps(s["sid"], sl)
                if {"medsam", "voxtell"} <= set(maps):
                    t8 = fe.teacher8(maps, rel, "fusion"); g7a = fe.gt_atlas(s, aff, a.shape)[sl]; fused = {}
                    for al in ALPHAS:
                        lab = ((1 - al) * s8 + al * t8).argmax(0).astype(np.uint8); fused[f"a{int(round(al * 10))}"] = lab
                        C["sweep"].setdefault(s["sid"], {})[float(al)] = fe.dice7(fe.T2F[lab], g7a)
                    np.savez_compressed(os.path.join(WORK2, "fused", f"{s['sid']}.npz"), sl=np.array([[q.start, q.stop] for q in sl]), **fused)
                vml = np.array([(pred == c).sum() for c in range(1, sc.N_CLASSES)], float) * float(np.prod(zooms)) / 1000
                xin = x[sl].copy(); mm = xin > 0; xin[mm] = (xin[mm] - xin[mm].mean()) / (xin[mm].std() + 1e-8)
                pooled, toks, pos = gr.encoder_features(model, torch.from_numpy(xin)[None])
                C["feta"][s["sid"]] = dict(split="feta", ga=s["ga"], subject=s["sid"], pooled=pooled, tokens=toks, pos=pos / np.array(xin.shape, np.float32),
                                           shape=xin.shape, vols=np.log(np.concatenate([vml, [vml.sum()]]) + 1e-3))
            for mth, t7 in preds.items():
                fa = np.zeros(a.shape, np.int16); fa[sl] = fe.T2F[t7]
                C["rows"] += metrics_rows(mth, s, fe.to_native(fa, aff, s, f"feta7_{mth}"), gt, sp_n)
            d = np.mean([r["dice"] for r in C["rows"] if r["subject"] == s["sid"] and r["method"] == name])
            C["done"].add((name, s["sid"])); pickle.dump(C, open(cache, "wb"))
            print(f"  [{name}] {s['sid']} {s['group']:12s} mean Dice {d:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        del model; torch.cuda.empty_cache()
    # S6h: a for each subject chosen on the OTHER subjects (leave-one-subject-out)
    sids = sorted(C["sweep"])
    for sid in sids:
        if ("S6h", sid) in C["done"]:
            continue
        others = [o for o in sids if o != sid] or [sid]
        al = max(ALPHAS, key=lambda q: np.mean([C["sweep"][o][float(q)] for o in others])); C["alpha"][sid] = float(al)
        s = S[sid]; f = np.load(os.path.join(WORK2, "fused", f"{sid}.npz")); sl = tuple(slice(int(u), int(v)) for u, v in f["sl"])
        a, aff, _ = fe.load_ras(s["img_atlas"]); fa = np.zeros(a.shape, np.int16); fa[sl] = fe.T2F[f[f"a{int(round(al * 10))}"]]
        gt = np.rint(fe.load_ras(s["dseg"])[0]).astype(int)
        C["rows"] += metrics_rows("S6h", s, fe.to_native(fa, aff, s, "feta7_S6h"), gt, fe.load_ras(s["dseg"])[2])
        C["done"].add(("S6h", sid)); pickle.dump(C, open(cache, "wb"))
    run_raf(C, S, cache)
    return C


def raf_choose(sw, calib):
    """Per structure j: (source, a) with the best mean Dice of structure j over the calibration subjects."""
    ch = {}
    for j in range(7):
        best, bv = (SOURCES[0], 0.0), -1
        for key in sw[calib[0]]:
            v = np.nanmean([sw[c][key][j] for c in calib])
            if np.isfinite(v) and v > bv + 1e-9:
                best, bv = key, v
        ch[j + 1] = best
    return ch


def raf_label(sid, name, ch):
    t = np.load(os.path.join(WORK2, "probs", f"{sid}_teach.npz")); s8 = np.load(os.path.join(WORK2, "probs", f"{sid}_{name}.npz"))["s8"].astype(np.float32) / 255
    T = {src: t[src].astype(np.float32) / 255 for src in SOURCES}; out = np.empty_like(s8)
    a0 = float(np.median([ch[j][1] for j in range(1, 8)])); src0 = pd.Series([ch[j][0] for j in range(1, 8)]).mode()[0]
    out[0] = (1 - a0) * s8[0] + a0 * T[src0][0]
    for j in range(1, 8):
        src, al = ch[j]; out[j] = (1 - al) * s8[j] + al * T[src][j]
    return out.argmax(0), tuple(slice(int(u), int(v)) for u, v in t["sl"])


def raf_eval(C, S, sid, name, method, ch, cache, extra=None):
    s = S[sid]; lab, sl = raf_label(sid, name, ch); a, aff, _ = fe.load_ras(s["img_atlas"]); fa = np.zeros(a.shape, np.int16); fa[sl] = fe.T2F[lab]
    gt = np.rint(fe.load_ras(s["dseg"])[0]).astype(int)
    rows = metrics_rows(method, s, fe.to_native(fa, aff, s, f"feta7_{method}"), gt, fe.load_ras(s["dseg"])[2])
    for r in rows:
        r.update(extra or {})
    C["rows"] += rows
    C.setdefault("raf_choices", []).append(dict(method=method, subject=sid, **(extra or {}),
                                                **{f"{fe.FETA_LABELS[fe.T2F[j]]}": f"{ch[j][0]}:{ch[j][1]:.1f}" for j in range(1, 8)}))
    C["done"].add((method, sid) if not extra else (method, sid, extra.get("draw"))); pickle.dump(C, open(cache, "wb"))


def run_raf(C, S, cache):
    SW = C.get("sweep7", {})
    for name, method in (("S5h", "S7"), ("S4h", "S7c0")):                      # leave-one-subject-out
        sw = SW.get(name, {}); sids = sorted(sw)
        for sid in sids:
            if (method, sid) not in C["done"] and os.path.exists(os.path.join(WORK2, "probs", f"{sid}_{name}.npz")):
                raf_eval(C, S, sid, name, method, raf_choose(sw, [o for o in sids if o != sid] or [sid]), cache)
        if sids:
            print(f"  {method}: done for {len(sids)} subjects", flush=True)
    sw = SW.get("S5h", {}); sids = sorted(sw)
    if len(sids) > K_SHOT:                                                     # only 5 labelled target cases
        for d in range(K_DRAWS):
            rng = np.random.default_rng(100 + d); nt = [x for x in sids if S[x]["group"] == "neurotypical"]; pa = [x for x in sids if x not in nt]
            k_nt = min(len(nt), max(1, round(K_SHOT * len(nt) / len(sids)))); calib = list(rng.choice(nt, k_nt, replace=False)) + list(rng.choice(pa, min(len(pa), K_SHOT - k_nt), replace=False))
            ch = raf_choose(sw, calib)
            for sid in sids:
                if sid not in calib and ("S7k5", sid, d) not in C["done"]:
                    raf_eval(C, S, sid, "S5h", "S7k5", ch, cache, extra=dict(draw=d))
        print(f"  S7k5: {K_DRAWS} draws of {K_SHOT} labelled cases done", flush=True)


def seg_tables(C):
    S2 = pd.DataFrame(C["rows"])
    if "draw" in S2:
        K = S2[S2.method == "S7k5"]
        if len(K):
            num = [c for c in K.columns if c not in ("method", "subject", "group", "tissue", "draw") and pd.api.types.is_numeric_dtype(K[c])]
            K = K.groupby(["method", "subject", "group", "tissue"], as_index=False)[num].mean()
        S2 = pd.concat([S2[S2.method != "S7k5"].drop(columns="draw"), K], ignore_index=True)
    if C.get("raf_choices"):
        pd.DataFrame(C["raf_choices"]).to_csv(os.path.join(TAB, "s7_raf_choices.csv"), index=False)
    p1 = os.path.join(V1, "tables", "seg_metrics_subject.csv")
    S1 = pd.read_csv(p1) if os.path.exists(p1) else pd.DataFrame(columns=S2.columns)
    S = pd.concat([S1[S1.method.isin(["S1", "S2", "S3", "S4", "S5", "S6"])].assign(version="v1"), S2.assign(version="v2")], ignore_index=True)
    S["method_name"] = S.method.map(METHODS); S.to_csv(os.path.join(TAB, "seg_metrics_subject_v1v2.csv"), index=False)
    pd.DataFrame(C["diag"]).to_csv(os.path.join(TAB, "input_diagnostics.csv"), index=False)
    pd.DataFrame(dict(subject=list(C["alpha"]), alpha_loo=list(C["alpha"].values()))).to_csv(os.path.join(TAB, "s6h_alpha_leave_one_out.csv"), index=False)
    summ, st = [], []
    for (m, g), d in pd.concat([S, S.assign(group="all")]).groupby(["method", "group"]):
        sm = d.groupby("subject")[["dice", "hd95_mm", "nsd_1mm"]].mean()
        summ.append(dict(method=METHODS[m], group=g, n=len(sm), **{f"{k}_{q}": v for k in ("dice", "hd95_mm", "nsd_1mm") for q, v in sc.describe(sm[k]).items() if q in ("mean", "sd", "ci_low", "ci_high", "median")}))
        for t, dd in d.groupby("tissue"):
            summ.append(dict(method=METHODS[m], group=g, tissue=t, n=len(dd), dice_mean=dd.dice.mean(), dice_sd=dd.dice.std(), hd95_mm_mean=dd.hd95_mm.mean()))
    pd.DataFrame(summ).to_csv(os.path.join(TAB, "seg_summary_v1v2.csv"), index=False)
    pairs = [("S5h", "S5", "harmonisation effect (C4)"), ("S4h", "S4", "harmonisation effect (C0)"), ("S5m", "S5", "brain mask only (C4)"),
             ("S5h", "S5m", "histogram matching on top of mask"), ("S5h", "S4h", "VLM distillation after harmonisation (C4h vs C0h)"),
             ("S6h", "S5h", "test-time VLM guidance (LOO a)"), ("S6h", "S1", "C4h+VLM vs VoxTell zero-shot"), ("S5h", "S1", "C4h vs VoxTell zero-shot"),
             ("S6h", "S6", "v2 vs v1 guided model"),
             ("S7", "S1", "proposed RAF (C4h+VLM) vs VoxTell zero-shot"), ("S7", "S3", "proposed RAF vs VLM teacher fusion"),
             ("S7", "S2", "proposed RAF vs MedSAM"), ("S7", "S5", "proposed RAF vs C4 v1"), ("S7", "S5h", "proposed RAF vs C4h alone"),
             ("S7", "S6h", "per-structure vs single-weight guidance"), ("S7", "S7c0", "VLM distillation inside the fusion (C4h vs C0h)"),
             ("S7", "S4", "proposed RAF vs C0 v1"), ("S7k5", "S1", "RAF with 5 labelled cases vs VoxTell zero-shot")]
    for g in ("all", "neurotypical", "pathological"):
        d = S if g == "all" else S[S.group == g]
        W = d.pivot_table(index="subject", columns="method", values="dice", aggfunc="mean")
        Wc = W.dropna()
        if Wc.shape[1] >= 3 and len(Wc) >= 3:
            chi, p = stats.friedmanchisquare(*[Wc[c] for c in Wc]); st.append(dict(test="Friedman (mean Dice, all methods)", group=g, p=p, statistic=chi, n=len(Wc)))
        rows = []
        for a_, b_, why in pairs:
            if {a_, b_} <= set(W):
                m = W[[a_, b_]].dropna()
                rows.append(dict(test=f"Wilcoxon mean Dice: {why}", group=g, a=METHODS[a_], b=METHODS[b_], mean_a=m[a_].mean(), mean_b=m[b_].mean(),
                                 delta=(m[a_] - m[b_]).mean(), **sc.paired_test(m[a_], m[b_])))
        ok = [r for r in rows if not np.isnan(r["p"])]
        for r, q in zip(ok, sc.holm([r["p"] for r in ok])):
            r["p_holm"] = q
        st += rows
    pd.DataFrame(st).to_csv(os.path.join(TAB, "seg_stats_v2.csv"), index=False)
    print("\nFeTA mean Dice (7 tissues), v1 + v2 methods:")
    print(S.groupby(["method", "group"]).dice.mean().unstack().reindex([m for m in ORDER if m in set(S.method)]).rename(index=METHODS).round(4).to_string())
    return S


# ============================================================================= 3 GA
def loo_calibrate(keys, y, p, grp):
    nt = np.array([grp.get(k) == "neurotypical" for k in keys]); pc = np.array(p, float).copy()
    for i in range(len(keys)):
        tr = nt.copy(); tr[i] = False
        if tr.sum() >= 2:
            c = np.polyfit(p[tr], y[tr], 1); pc[i] = np.polyval(c, p[i])
    return pc


def run_ga(subs, feta2):
    crl = pickle.load(open(os.path.join(gr.GA_ROOT, "features_C4.pkl"), "rb"))
    data = dict(crl); data.update(feta2); cache = os.path.join(WORK2, "ga_heads2.pkl")
    if os.path.exists(cache):
        R2 = pickle.load(open(cache, "rb"))
    else:
        if QUICK:
            gr.SEEDS[:] = [0]
        R2 = gr.run_heads(data, gr.age_anchors(), gr.HEADS, "C4_feta2"); pickle.dump(R2, open(cache, "wb"))
    p1 = os.path.join(V1, "work", "ga_heads.pkl"); R1 = pickle.load(open(p1, "rb")) if os.path.exists(p1) else {}
    grp = {s["sid"]: s["group"] for s in subs}; rows, st, CAL = [], [], {}
    for ver, R in (("v1 original input", R1), ("v2 harmonised input", R2)):
        for h, r in R.items():
            k, y, p = r["feta"]; pc = loo_calibrate(k, y, p, grp); CAL[(ver, h)] = (k, y, p, pc)
            for kind, pp in (("raw", p), ("calibrated (LOO on FeTA neurotypical)", pc)):
                for g in ("all", "neurotypical", "pathological"):
                    i = np.array([g == "all" or grp.get(x) == g for x in k])
                    if i.sum() >= 3:
                        rows.append(dict(input=ver, prediction=kind, head=gr.HEAD_DESC[h], group=g, **gr.metrics(y[i], pp[i])))
    for ver in ("v1 original input", "v2 harmonised input"):
        if (ver, "LangGuided") in CAL:
            k, y, p, pc = CAL[(ver, "LangGuided")]
            st.append(dict(test=f"Wilcoxon |error| raw vs calibrated, H7, {ver}", mean_a=np.abs(p - y).mean(), mean_b=np.abs(pc - y).mean(), **sc.paired_test(np.abs(p - y), np.abs(pc - y))))
            for h in R2:
                if h != "LangGuided" and (ver, h) in CAL:
                    _, _, _, qc = CAL[(ver, h)]
                    st.append(dict(test=f"Wilcoxon |error| calibrated H7 vs {gr.HEAD_DESC[h]}, {ver}", mean_a=np.abs(pc - y).mean(), mean_b=np.abs(qc - y).mean(),
                                   **sc.paired_test(np.abs(pc - y), np.abs(qc - y))))
    if ("v1 original input", "LangGuided") in CAL and ("v2 harmonised input", "LangGuided") in CAL:
        k1, y1, _, c1 = CAL[("v1 original input", "LangGuided")]; k2, y2, _, c2 = CAL[("v2 harmonised input", "LangGuided")]
        e1 = dict(zip(k1, np.abs(c1 - y1))); e2 = dict(zip(k2, np.abs(c2 - y2))); kk = [x for x in k2 if x in e1]
        st.append(dict(test="Wilcoxon |error| calibrated H7: v2 vs v1 input", mean_a=np.mean([e2[x] for x in kk]), mean_b=np.mean([e1[x] for x in kk]),
                       **sc.paired_test([e2[x] for x in kk], [e1[x] for x in kk])))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "ga_feta2.csv"), index=False); pd.DataFrame(st).to_csv(os.path.join(TAB, "ga_feta2_stats.csv"), index=False)
    G = pd.DataFrame(rows); print("\nFeTA GA, H7 language-guided head:")
    print(G[(G["head"] == gr.HEAD_DESC["LangGuided"])][["input", "prediction", "group", "MAE_weeks", "Pearson_r", "bias"]].round(3).to_string(index=False))
    return R2, CAL, grp


# ============================================================================= 4 site-calibrated normal reference
class SiteRef:
    """Same interface as report_common.Reference, fitted on FeTA neurotypical fetuses (optionally excluding one)."""
    def __init__(self, T, exclude=None):
        tr = T[T.subject != exclude]; self.fit = {}; self.ref_scores = np.array([0.0]); self.threshold = 3.0
        for k in rc.MEASURES:
            if k not in tr:
                continue
            y = tr[k].values.astype(float); y = np.log(y + 1e-3) if k in rc.LOG_MEASURES else y; ok = ~np.isnan(y)
            if ok.sum() < MINFIT:
                continue
            deg = 1 if ok.sum() >= 5 else 0
            c = np.polyfit(tr.ga.values[ok], y[ok], deg); s = np.std(y[ok] - np.polyval(c, tr.ga.values[ok]), ddof=min(deg + 1, max(ok.sum() - 1, 0)))
            self.fit[k] = (c, max(s, 1e-6))

    def z(self, k, v, ga):
        c, s = self.fit[k]; v = np.log(v + 1e-3) if k in rc.LOG_MEASURES else v
        return (v - np.polyval(c, ga)) / s

    def expected(self, k, ga):
        c, s = self.fit[k]; mu = np.polyval(c, ga)
        return (np.exp(mu), np.exp(mu - 2 * s), np.exp(mu + 2 * s)) if k in rc.LOG_MEASURES else (mu, mu - 2 * s, mu + 2 * s)

    def score(self, m, ga):
        zs = {k: float(self.z(k, m[k], ga)) for k in self.fit if m.get(k) is not None and not np.isnan(m[k])}
        return (max(abs(v) for v in zs.values()) if zs else np.nan), zs

    def index(self, score):
        return float(100 * (self.ref_scores < score).mean())


def loo_z(values, nt_mask, i):
    tr = nt_mask.copy(); tr[i] = False; v = np.log(np.asarray(values, float) + 1e-4)
    if tr.sum() < 2:
        return np.nan
    return float((v[i] - v[tr].mean()) / (v[tr].std(ddof=1) + 1e-6))


def auc_row(name, y, s, thr, src, base=None):
    a, lo, hi = fe.auc_ci(y, s); d, pd_ = fe.auc_diff(y, s, base) if base is not None else (np.nan, np.nan)
    s = np.asarray(s, float); pr = s > thr if not np.isnan(thr) else None
    return dict(score=name, AUC=a, AUC_ci_low=lo, AUC_ci_high=hi, delta_AUC_vs_v1_A1=d, p_vs_v1_A1=pd_, threshold=thr, threshold_source=src,
                sensitivity=(pr & (y == 1)).sum() / max(1, y.sum()) if pr is not None else np.nan,
                specificity=(~pr & (y == 0)).sum() / max(1, (1 - y).sum()) if pr is not None else np.nan, n_pathological=int(y.sum()), n_neurotypical=int((1 - y).sum()))


# ============================================================================= 5 reports
def validation_page(s, rows, f7, gt, png, methods):
    def page(pdf):
        img = fe.load_ras(s["image"])[0]; cm = ListedColormap([(0, 0, 0, 0)] + [plt.cm.tab10(i) for i in range(7)])
        fig = plt.figure(figsize=(8.27, 11.0), facecolor="white"); gsp = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.9])
        for j, axis in enumerate((2, 1, 0)):
            k = sc._mid(gt, axis)
            for r_, (lab, t) in enumerate(((gt, "manual (FeTA)"), (f7, "proposed v2 (C4h)"))):
                a = fig.add_subplot(gsp[r_, j]); a.imshow(np.rot90(np.take(img, k, axis=axis)), cmap="gray")
                a.imshow(np.ma.masked_equal(np.rot90(np.take(lab, k, axis=axis)), 0), cmap=cm, vmin=0, vmax=7, alpha=0.5, interpolation="nearest")
                a.set_title(f"{['axial', 'coronal', 'sagittal'][j]} — {t}", fontsize=8); a.axis("off")
        a = fig.add_subplot(gsp[2, :]); a.axis("off"); T = rows.pivot_table(index="tissue", columns="method", values="dice"); cols = [m for m in methods if m in T]
        cell = [[f"{T.loc[t, m]:.2f}" if t in T.index and not np.isnan(T.loc[t, m]) else "" for m in cols] for t in fe.FETA_LABELS.values()] + [[f"{T[m].mean():.2f}" for m in cols]]
        tb = a.table(cellText=cell, rowLabels=list(fe.FETA_LABELS.values()) + ["MEAN"], colLabels=[SHORT[m] for m in cols], loc="center", cellLoc="center")
        tb.auto_set_font_size(False); tb.set_fontsize(7); tb.scale(1, 1.3)
        a.set_title(f"Dice vs manual labels (FeTA label: {s['pathology']}) — evaluation only", fontsize=8)
        fig.legend([plt.Rectangle((0, 0), 1, 1, color=plt.cm.tab10(i)) for i in range(7)], list(fe.FETA_LABELS.values()), loc="upper center", ncol=7, fontsize=7,
                   frameon=False, bbox_to_anchor=(0.5, 0.995))
        fig.suptitle(f"{s['sid']} — validation against manual segmentation", fontsize=11, y=0.965)
        plt.tight_layout(rect=(0, 0, 1, 0.95)); pdf.savefig(fig); fig.savefig(png, dpi=110); plt.close(fig)
    return page


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight"); fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight"); plt.close(fig)


# ============================================================================= main
def main():
    subs = fe.subjects(); ok = []
    for s in subs:
        img = os.path.join(fe.WORK, "atlas_space", f"{s['sid']}_T2w.nii.gz"); xf = os.path.join(fe.WORK, "transforms", f"{s['sid']}_rigid.mat")
        if os.path.exists(img) and os.path.exists(xf):
            s["img_atlas"], s["xf"] = img, xf; ok.append(s)
    subs = ok; print(f"subjects with v1 registration: {len(subs)}")
    cfg = kc.baseline_cfg(fe.STUDENT); rel = kc.teacher_reliability().numpy()
    C = run_seg(subs, cfg, rel); S = seg_tables(C)
    R2, CAL, grp = run_ga(subs, C["feta"])
    k, y, p, pc = CAL[("v2 harmonised input", "LangGuided")]; GA = dict(zip(k, pc)); RAW = dict(zip(k, p)); ki = {x: i for i, x in enumerate(k)}
    model = rc.load_model(fe.MODELS["C4"], fe.STUDENT)
    # pass 1: measurements on the harmonised input
    mp = os.path.join(WORK2, "measures.pkl")
    M = pickle.load(open(mp, "rb")) if os.path.exists(mp) else {}
    for s in subs:
        if s["sid"] in M or s["sid"] not in GA:
            continue
        a, aff, z = fe.load_ras(s["img_atlas"]); r = rc.measure_array(model, cfg, harmonise(a, s, "MH"), z); M[s["sid"]] = r["m"]; del r
        pickle.dump(M, open(mp, "wb"))
    SL = [s for s in subs if s["sid"] in M and s["sid"] in GA]
    T = pd.DataFrame([dict(subject=s["sid"], ga=s["ga"], group=s["group"], **M[s["sid"]]) for s in SL]); NT = T[T.group == "neurotypical"]
    null = np.array([SiteRef(NT, exclude=r["subject"]).score({q: r[q] for q in rc.MEASURES if q in NT.columns}, r["ga"])[0] for _, r in NT.iterrows()]) if len(NT) else np.array([3.0])
    null = null[~np.isnan(null)] if len(null) else np.array([3.0]); thr1 = float(np.percentile(null, 95)) if len(null) else 3.0
    vt = {}
    for s in SL:
        jp = os.path.join(fe.WORK, "voxtell", f"{s['sid']}.json")
        if os.path.exists(jp):
            j = json.load(open(jp)); vt[s["sid"]] = {q: v / max(j.get("brain_ml", 0) or 1e-3, 1e-3) for q, v in j["volumes_ml"].items() if q in j.get("finding_prompts", [])}
    nt = np.array([s["group"] == "neurotypical" for s in SL]); y = np.array([0 if s["group"] == "neurotypical" else 1 for s in SL])
    key = "enlarged lateral ventricles"; vv = np.array([vt.get(s["sid"], {}).get(key, np.nan) for s in SL])
    B4 = np.array([loo_z(vv, nt & ~np.isnan(vv), i) if not np.isnan(vv[i]) else np.nan for i in range(len(SL))])
    gap = np.array([GA[s["sid"]] - s["ga"] for s in SL]); B3 = np.abs(gap)
    thr3 = max(1.0, float(np.percentile(B3[nt], 95))) if nt.sum() else 2.0
    thr4 = float(np.nanpercentile(B4[nt], 95)) if nt.sum() and np.isfinite(B4[nt]).any() else 2.0
    rows = []
    for i, s in enumerate(SL):
        R = SiteRef(NT, exclude=s["sid"]); sc1, zs = R.score(M[s["sid"]], s["ga"])
        rows.append(dict(subject=s["sid"], group=s["group"], pathology=s["pathology"], ga=s["ga"], ga_pred_raw=RAW[s["sid"]], ga_pred_calibrated=GA[s["sid"]],
                         ga_sd=float(R2["LangGuided"]["feta_sd"][ki[s["sid"]]]) if "feta_sd" in R2["LangGuided"] else np.nan, brain_age_gap_calibrated=gap[i],
                         B1_site_deviation=sc1, B2_ventricle_z=zs.get("vol_ventricles", np.nan), B3_abs_gap=B3[i], B4_voxtell_ventricles_z=B4[i],
                         **{f"vt_{q}": v for q, v in vt.get(s["sid"], {}).items()}))
    SM = pd.DataFrame(rows)
    SM["B5_vlm_framework_v2"] = np.nanmax(np.stack([SM.B1_site_deviation / thr1, SM.B3_abs_gap / thr3, SM.B4_voxtell_ventricles_z.fillna(-9) / thr4]), 0)
    SM["B6_calibrated_prob"] = np.nan
    if len(set(y)) == 2 and min(y.sum(), (1 - y).sum()) >= 2:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import make_pipeline
        from sklearn.model_selection import StratifiedKFold, cross_val_predict
        X = SM[["B1_site_deviation", "B2_ventricle_z", "B3_abs_gap", "B4_voxtell_ventricles_z"]].copy(); X = X.loc[:, X.notna().any()].fillna(X.median()).values
        cv = StratifiedKFold(n_splits=int(min(5, y.sum(), (1 - y).sum())), shuffle=True, random_state=0)
        SM["B6_calibrated_prob"] = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), X, y, cv=cv, method="predict_proba")[:, 1]
    # abnormality table (with v1 A1 as common baseline)
    v1s = os.path.join(V1, "summary.csv"); base = None
    if os.path.exists(v1s):
        V = pd.read_csv(v1s).set_index("subject"); base = np.array([V.A1_volumetric_maxz.get(s, np.nan) for s in SM.subject])
    ab = []
    if len(set(y)) == 2:
        for c, thr, src in (("B1_site_deviation", thr1, "95th pct of LOO neurotypical scores"), ("B2_ventricle_z", 2.0, "z > 2"),
                            ("B3_abs_gap", thr3, "95th pct of LOO neurotypical |gap|"), ("B4_voxtell_ventricles_z", thr4, "95th pct of LOO neurotypical z"),
                            ("B5_vlm_framework_v2", 1.0, "any of B1/B3/B4 above its threshold"), ("B6_calibrated_prob", 0.5, "0.5 (5-fold CV, supervised)")):
            if SM[c].notna().sum() >= 4:
                ab.append(auc_row(c, y, SM[c].values, thr, src, base))
        if base is not None:
            ab.append(auc_row("v1 A1 volumetric max|z| (CRL reference)", y, base, np.nan, "v1"))
        for c in [c for c in SM.columns if c.startswith("vt_")]:
            ab.append(auc_row(f"VoxTell prompt '{c[3:]}' (raw)", y, SM[c].values, np.nan, "threshold-free"))
    AB = pd.DataFrame(ab); AB.to_csv(os.path.join(TAB, "abnormality_v2.csv"), index=False)
    if len(AB):
        print("\nNormal vs abnormal on FeTA (v2, site-calibrated):"); print(AB[["score", "AUC", "AUC_ci_low", "AUC_ci_high", "sensitivity", "specificity"]].round(3).to_string(index=False))
    # pass 2: reports
    srows = []
    for i, s in enumerate(SL):
        sid = s["sid"]; R = SiteRef(NT, exclude=sid); R.ref_scores = null; R.threshold = thr1
        a, aff, z = fe.load_ras(s["img_atlas"]); r = rc.measure_array(model, cfg, harmonise(a, s, "MH"), z)
        j = ki[sid]; h7 = R2["LangGuided"]
        h = dict(ga_pred=GA[sid], ga_sd=float(h7["feta_sd"][j]) if "feta_sd" in h7 else np.nan, dist=h7["feta_dist"][j] if "feta_dist" in h7 else None,
                 att=h7["feta_att"][j] if "feta_att" in h7 else None, pos=C["feta"][sid]["pos"])
        info = rc.analyse(r, R, s["ga"], fe.teacher_maps(sid, r["sl"]), h, rel, gap_limit=thr3)
        row = SM.iloc[i]
        if not np.isnan(row.B4_voxtell_ventricles_z) and row.B4_voxtell_ventricles_z > thr4:
            info["findings"].append(f"Language model (VoxTell, prompt 'enlarged lateral ventricles') finds {100 * row['vt_' + key]:.1f}% of brain "
                                    f"(z = {row.B4_voxtell_ventricles_z:+.1f} vs FeTA normal fetuses)")
            if info["impression"] == "Normal-appearing":
                info["impression"] = "Atypical findings suggested"; info["confidence"] = "moderate" if info["quality"] == "adequate" else "low"
                info["comment"] = ("Language-model evidence of enlarged lateral ventricles (see findings). Suggest targeted review by a fetal neuroradiologist.")
            info["key_findings"] = info["findings"][:3]
        if not np.isnan(row.B6_calibrated_prob):
            info["prob_abnormal"] = float(row.B6_calibrated_prob); info["prob_source"] = "FeTA (5-fold)"
        gt = np.rint(fe.load_ras(s["dseg"])[0]).astype(int); p5 = os.path.join(OUT, "subjects", sid, "segmentation_feta7_S7.nii.gz")
        p5 = p5 if os.path.exists(p5) else os.path.join(OUT, "subjects", sid, "segmentation_feta7_S5h.nii.gz")
        f7 = np.rint(fe.load_ras(p5)[0]).astype(int) if os.path.exists(p5) else np.zeros_like(gt)
        page = validation_page(s, S[S.subject == sid], f7, gt, os.path.join(OUT, "subjects", sid, "page5_validation.png"), ["S1", "S3", "S5", "S5h", "S7"])
        vtf = {q[3:]: row[q] for q in SM.columns if q.startswith("vt_") and not pd.isna(row[q])}
        rc.write_outputs(dict(id=sid, ga=s["ga"], dataset="FeTA 2.4 (external, site-calibrated v2)", out=OUT, sequence="T2-weighted SR 3D",
                              ref_name="FeTA neurotypical reference (site-calibrated, leave-one-out)"), r, info, R, extra_pages=[page],
                         extra_txt=["", "Language-model evidence (VoxTell free-text prompts, % of brain):"] + [f"  - '{q}': {100 * v:.2f} %" for q, v in vtf.items()]
                         + ["", f"Evaluation only: FeTA label = {s['pathology']}"],
                         extra_json=dict(version="v2", ga_raw=RAW[sid], ga_calibrated=GA[sid], voxtell_finding_fraction=vtf, B_scores={c: row[c] for c in SM.columns if c.startswith("B")},
                                         feta_label=s["pathology"]))
        dm = S[(S.subject == sid) & (S.method == "S5h")].set_index("tissue").dice          # C4h's own segmentation drives the measurements
        srows.append(dict(**rc.summary_row(dict(id=sid, ga=s["ga"]), info), group=s["group"], **{f"dice_{fe.F2REG[q]}": dm.get(n, np.nan) for q, n in fe.FETA_LABELS.items()}))
        SM.loc[i, "impression"] = info["impression"]; SM.loc[i, "confidence"] = info["confidence"]; SM.loc[i, "quality"] = info["quality"]
        print(f"  report {sid} ({s['group']}): {info['impression']} ({info['confidence']})", flush=True); del r
    SM.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    RS = pd.DataFrame(srows); RS.to_csv(os.path.join(TAB, "report_measurements_v2.csv"), index=False)
    Vv = rc.cohort_figures(RS, SiteRef(NT), FIG, "FeTA 2.4 v2 (site-calibrated)"); Vv.to_csv(os.path.join(TAB, "explanation_validity_v2.csv"), index=False)
    spec = pd.DataFrame([dict(group=g, n=len(d), atypical_pct=100 * (d.impression == "Atypical findings suggested").mean()) for g, d in SM.groupby("group")])
    spec.to_csv(os.path.join(TAB, "report_impressions_v2.csv"), index=False); print("\nreport impressions v2:\n" + spec.round(1).to_string(index=False))
    compare(S, CAL, AB, SM, C)
    print("\nresults ->", OUT)


def compare(S, CAL, AB, SM, C):
    rows = []
    for g in ("all", "neurotypical", "pathological"):
        d = S if g == "all" else S[S.group == g]; m = d.groupby(["method", "subject"]).dice.mean().groupby("method").mean()
        for meth in ORDER:
            if meth in m:
                rows.append(dict(task="segmentation mean Dice", group=g, item=METHODS[meth], version="v1" if meth in ("S1", "S2", "S3", "S4", "S5", "S6") else "v2", value=m[meth]))
    grp = {r.subject: r.group for r in SM.itertuples()}
    for (ver, h), (k, y, p, pc) in CAL.items():
        if h in ("LangGuided", "GradBoost"):
            for kind, pp in (("raw", p), ("calibrated", pc)):
                for g in ("all", "neurotypical", "pathological"):
                    i = np.array([g == "all" or grp.get(x) == g for x in k])
                    if i.sum():
                        rows.append(dict(task="GA MAE (weeks)", group=g, item=f"{gr.HEAD_DESC[h]} {kind}", version=ver, value=float(np.abs(pp[i] - y[i]).mean())))
    p1 = os.path.join(V1, "tables", "abnormality.csv")
    if os.path.exists(p1):
        for r in pd.read_csv(p1).itertuples():
            rows.append(dict(task="normal vs abnormal AUC", group="all", item=r.score.strip(), version="v1", value=r.AUC))
    for r in AB.itertuples():
        rows.append(dict(task="normal vs abnormal AUC", group="all", item=r.score, version="v2", value=r.AUC))
    v1s = os.path.join(V1, "summary.csv")
    if os.path.exists(v1s):
        V = pd.read_csv(v1s)
        for g, d in V.groupby("group"):
            rows.append(dict(task="reports flagged atypical (%)", group=g, item="reports", version="v1", value=100 * (d.impression == "Atypical findings suggested").mean()))
    for g, d in SM.groupby("group"):
        rows.append(dict(task="reports flagged atypical (%)", group=g, item="reports", version="v2", value=100 * (d.impression == "Atypical findings suggested").mean()))
    CMP = pd.DataFrame(rows); CMP.to_csv(os.path.join(TAB, "compare_v1_v2.csv"), index=False)
    # figures
    ms = [m for m in ORDER if m in set(S.method)]; groups = ["all", "neurotypical", "pathological"]
    fig, ax = plt.subplots(figsize=(13, 4.5), facecolor="white"); w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        vals, err = [], []
        for g in groups:
            d = (S if g == "all" else S[S.group == g]); v = d[d.method == m].groupby("subject").dice.mean()
            vals.append(v.mean()); err.append(1.96 * v.std() / np.sqrt(max(1, len(v))))
        ax.bar(np.arange(3) + (i - (len(ms) - 1) / 2) * w, vals, w * 0.9, yerr=err, capsize=2, color=MCOL[m], label=METHODS[m], hatch="//" if m not in ("S1", "S2", "S3", "S4", "S5", "S6") else None)
    ax.set_xticks(range(3)); ax.set_xticklabels(groups); ax.set_ylabel("mean Dice vs manual (7 tissues)"); ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("FeTA segmentation: v1 methods (solid) vs v2 domain-shift corrections (hatched)", fontsize=10); save(fig, "fig_feta2_1_dice_v1_vs_v2")
    if C["sweep"]:
        SW = pd.DataFrame([dict(subject=s, alpha=a, dice=d) for s, dd in C["sweep"].items() for a, d in dd.items()])
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="white")
        for g, cc in (("all", "k"), ("neurotypical", "#4C72B0"), ("pathological", "#C44E52")):
            sids = [s for s in SW.subject.unique() if g == "all" or grp.get(s) == g]
            mm = SW[SW.subject.isin(sids)].groupby("alpha").dice.mean(); ax[0].plot(mm.index, mm.values, "o-", color=cc, label=g)
        ax[0].set_xlabel("a (weight of VLM teachers)"); ax[0].set_ylabel("mean Dice (atlas space)"); ax[0].legend(frameon=False, fontsize=8)
        ax[0].set_title("C4h + VLM guidance vs a", fontsize=9)
        ax[1].hist(list(C["alpha"].values()), bins=np.arange(-0.05, 1.1, 0.1), color="#8B1E3F"); ax[1].set_xlabel("a chosen by leave-one-subject-out"); ax[1].set_ylabel("subjects")
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False)
        save(fig, "fig_feta2_2_alpha_loo")
    if ("v2 harmonised input", "LangGuided") in CAL:
        k, y, p, pc = CAL[("v2 harmonised input", "LangGuided")]; c = ["#4C72B0" if grp.get(x) == "neurotypical" else "#C44E52" for x in k]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), facecolor="white")
        for a_, pp, t in ((ax[0], p, "raw"), (ax[1], pc, "calibrated (LOO, FeTA neurotypical)")):
            a_.scatter(y, pp, c=c, s=16); a_.plot([19, 38], [19, 38], "k--", lw=0.8)
            a_.set_title(f"H7 GA on FeTA, {t}: MAE {np.abs(pp - y).mean():.2f} w", fontsize=9); a_.set_xlabel("clinical GA (weeks)"); a_.set_ylabel("estimated GA")
            a_.spines[["top", "right"]].set_visible(False)
        save(fig, "fig_feta2_3_ga_calibration")
    if len(AB) and SM.group.nunique() == 2:
        from sklearn.metrics import roc_curve
        yb = (SM.group == "pathological").astype(int).values; fig, a_ = plt.subplots(figsize=(5.5, 5), facecolor="white")
        for col, cc in (("B1_site_deviation", "#4C72B0"), ("B3_abs_gap", "#55A868"), ("B4_voxtell_ventricles_z", "#8172B2"), ("B5_vlm_framework_v2", "#C44E52"), ("B6_calibrated_prob", "#DD8452")):
            v = SM[col].values.astype(float); ok = ~np.isnan(v)
            if ok.sum() >= 4 and len(set(yb[ok])) == 2:
                fpr, tpr, _ = roc_curve(yb[ok], v[ok]); a_.plot(fpr, tpr, color=cc, label=f"{col} (AUC {fe.auc_ci(yb, v)[0]:.2f})")
        a_.plot([0, 1], [0, 1], "k--", lw=0.8); a_.legend(frameon=False, fontsize=7); a_.set_xlabel("1 − specificity"); a_.set_ylabel("sensitivity")
        a_.set_title("Normal vs abnormal on FeTA, v2 (site-calibrated)", fontsize=9); a_.spines[["top", "right"]].set_visible(False); save(fig, "fig_feta2_4_roc_v2")
    D = pd.DataFrame(C["diag"])
    if len(D):
        d5 = S[S.method == "S5"].groupby("subject").dice.mean(); D["dice_S5_v1"] = D.subject.map(d5)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), facecolor="white")
        ax[0].boxplot([100 * D[D.group == g].frac_nonzero_outside_brain for g in ("neurotypical", "pathological")], widths=0.5)
        ax[0].set_xticks([1, 2]); ax[0].set_xticklabels(["neurotypical", "pathological"]); ax[0].set_ylabel("% of non-zero input voxels outside the brain")
        ax[1].scatter(100 * D.frac_nonzero_outside_brain, D.dice_S5_v1, s=14, color="#DD8452"); ax[1].set_xlabel("% non-brain input voxels"); ax[1].set_ylabel("C4 Dice (v1)")
        ax[0].set_title("FeTA input: non-brain tissue in the image", fontsize=9); ax[1].set_title("Does non-brain tissue explain the v1 drop?", fontsize=9)
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False)
        save(fig, "fig_feta2_5_input_diagnostic")
    print("\nv1 vs v2 comparison -> tables/compare_v1_v2.csv")


if __name__ == "__main__":
    main()
