"""
feta_finetune.py — few-shot fine-tuning of the proposed C4 model on FeTA (5 labelled cases), separate results folder.
=====================================================================================================================
Compares, with 5 labelled FeTA cases, fine-tuning C4 against the reliability-aware VLM fusion (RAF, S7k5 in
feta_eval2.py) and the combination of both. Only the C4 model is fine-tuned.
 * SAME 5-case calibration sets as S7k5 (same 3 random draws, seeds 100-102, stratified neurotypical / pathological),
   so FT5 and S7k5 are compared on exactly the same cases; the 5 training cases of a draw are never scored.
 * Input = VoxTell brain-masked image (FT_HARMONISATION=M, default). Chosen after the harmonisation ablation in
   feta_eval2.py (post hoc); FT_HARMONISATION=MH reproduces the S5h input. The crop is identical
   for both (same non-zero support), so the stored VLM probability maps line up.
 * Training: C4 (SwinUNETR3D, all 32-class weights) fine-tuned on 96^3 patches of the 5 FeTA volumes (atlas space).
   The 33 CRL class probabilities are summed into the 7 FeTA tissues (+ background) with the SAME mapping used to score
   every method (kd_common.G -> FeTA tissue), loss = soft Dice + cross-entropy on those 8 channels.
   Pre-specified, not tuned on FeTA: 1500 iterations, AdamW lr 1e-4 (weight decay 1e-4), 2 patches / iteration,
   2/3 of patches centred on brain, intensity scale/shift augmentation, AMP.
 * Methods:  FT5      C4h fine-tuned on 5 FeTA cases
             FT5+VLM  0.5 FT5 + 0.5 VoxTell (all channels, incl. background), pre-specified equal weights — no tuning
             FT5+RAF  FT5 + reliability-aware VLM fusion; per-structure (source, a) chosen on the same 5 cases with the
                      NON-fine-tuned C4h (choices of S7k5; the fine-tuned model has seen the 5 cases, so choosing its
                      weights on them would be biased)
   compared with S1 VoxTell zero-shot, S5m / S5h C4 (no fine-tuning), S6h, S7k5 (RAF, 5 cases), S7 (RAF, leave-one-out) from
   results_feta2 on the same subjects; Wilcoxon + Holm per group.
Needs: results_feta/ (feta_eval.py) and results_feta2/ (feta_eval2.py) finished.
Run (base env, GPU free):  python feta_finetune.py 2>&1 | tee feta_finetune.log
Output: results_feta_ft/ {models/, subjects/<sub>/segmentation_feta7_FT5*_d<draw>.nii.gz, tables/, article_figures/}
"""
import os, sys, json, time, pickle
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import feta_eval as fe
import feta_eval2 as f2
import kd_common as kc
import seg_common as sc
import report_common as rc

QUICK = fe.QUICK
OUT = "/tmp/feta_ft_quick" if QUICK else os.environ.get("FETA_FT_RESULTS", os.path.join(kc.SEG, "results_feta_ft"))
TAB, FIG, MOD = (os.path.join(OUT, d) for d in ("tables", "article_figures", "models"))
for d in (TAB, FIG, MOD, os.path.join(OUT, "subjects")):
    os.makedirs(d, exist_ok=True)
fe.OUT = OUT                                                    # native segmentations of this script go to results_feta_ft
DEVICE = rc.DEVICE
ITERS = 3 if QUICK else int(os.environ.get("FT_ITERS", "1500"))
LR, WD, BATCH = 1e-4, 1e-4, (1 if QUICK else 2)
GT = torch.tensor(kc.G[1:], dtype=torch.float32)               # [7 targets, 33 classes]
METHODS = {"S1": "S1 VoxTell zero-shot", "S5m": "S5m C4 + brain mask (no fine-tuning)", "S5h": "S5h C4h (no fine-tuning)", "S6h": "S6h C4h + VLM (single a)",
           "S7k5": "S7k5 C4h + RAF (5 cases)", "S7": "S7 C4h + RAF (leave-one-out)",
           "FT5": "FT5 C4 fine-tuned on 5 cases", "FT5+VLM": "FT5+VLM fine-tuned C4 + VoxTell (equal weights)", "FT5+RAF": "FT5+RAF fine-tuned C4 + RAF (S7k5 weights)"}
MCOL = {"S1": "#8172B2", "S5m": "#F2C57C", "S5h": "#E9A23B", "S6h": "#8B1E3F", "S7k5": "#D6604D", "S7": "#B2182B", "FT5": "#2C7BB6", "FT5+VLM": "#41B6C4", "FT5+RAF": "#08306B"}
HARM = os.environ.get("FT_HARMONISATION", "M")                  # v2 ablation: brain mask alone (S5m) > mask + histogram matching (S5h)


# ============================================================================= data
def subjects():
    subs = {}
    for s in fe.subjects():
        img = os.path.join(fe.WORK, "atlas_space", f"{s['sid']}_T2w.nii.gz"); xf = os.path.join(fe.WORK, "transforms", f"{s['sid']}_rigid.mat")
        if os.path.exists(img) and os.path.exists(xf):
            s["img_atlas"], s["xf"] = img, xf; subs[s["sid"]] = s
    return subs


def draws(S):
    """Exactly the calibration sets of S7k5 in feta_eval2.py."""
    cache = os.path.join(f2.WORK2, "seg2_cache.pkl")
    sids = sorted(pickle.load(open(cache, "rb")).get("sweep7", {}).get("S5h", {})) if os.path.exists(cache) else []
    sids = sids or sorted(S)
    sids = [x for x in sids if x in S]; out = []
    for d in range(f2.K_DRAWS):
        rng = np.random.default_rng(100 + d); nt = [x for x in sids if S[x]["group"] == "neurotypical"]; pa = [x for x in sids if x not in nt]
        k_nt = min(len(nt), max(1, round(f2.K_SHOT * len(nt) / len(sids))))
        calib = list(rng.choice(nt, k_nt, replace=False)) + list(rng.choice(pa, min(len(pa), f2.K_SHOT - k_nt), replace=False))
        out.append([str(c) for c in calib])
    return sids, out


def volume(s):
    a, aff, z = fe.load_ras(s["img_atlas"]); x = f2.harmonise(a, s, HARM); sl = rc.crop_box(x)
    raw = x[sl]; xi = raw.copy(); m = xi > 0; xi[m] = (xi[m] - xi[m].mean()) / (xi[m].std() + 1e-8)   # = rc.segment normalisation
    return xi, raw, sl, a, aff


def agg8(P):
    """[B, 33, ...] class probabilities -> [B, 8, ...] (background + 7 targets), same as feta_eval.student8."""
    t = torch.einsum("kc,bc...->bk...", GT.to(P.device), P)
    q = torch.cat([P[:, :1], t], 1).clamp(min=0)
    return q / (q.sum(1, keepdim=True) + 1e-6)


# ============================================================================= training
def patch(img, lab, roi, rng):
    pad = [(0, max(0, r - n)) for r, n in zip(roi, img.shape)]
    img = np.pad(img, pad); lab = np.pad(lab, pad)
    if rng.random() < 2 / 3 and (lab > 0).any():
        c = np.argwhere(lab > 0)[rng.integers(0, (lab > 0).sum())]
        st = [int(np.clip(ci - r // 2, 0, n - r)) for ci, r, n in zip(c, roi, img.shape)]
    else:
        st = [int(rng.integers(0, n - r + 1)) for r, n in zip(roi, img.shape)]
    sl = tuple(slice(a, a + r) for a, r in zip(st, roi))
    x = img[sl] * rng.uniform(0.9, 1.1) + rng.uniform(-0.1, 0.1)
    return x.astype(np.float32), lab[sl].astype(np.int64)


def finetune(d, calib, S, cfg):
    path = os.path.join(MOD, f"draw{d}", "finetuned.pt"); os.makedirs(os.path.dirname(path), exist_ok=True)
    model = rc.load_model(fe.MODELS["C4"], fe.STUDENT)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=DEVICE)); model.eval(); return model
    data = []
    for sid in calib:
        s = S[sid]; xi, _, sl, a, aff = volume(s); lab = f2.F2T[np.clip(fe.gt_atlas(s, aff, a.shape)[sl], 0, 7)]
        data.append((xi, lab))
    roi = (64, 64, 64) if QUICK else tuple(cfg["roi"]); rng = np.random.default_rng(d); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler(enabled=DEVICE.type == "cuda"); log = []; model.train(); t0 = time.time()
    for it in range(1, ITERS + 1):
        xs, ys = zip(*[patch(*data[rng.integers(0, len(data))], roi, rng) for _ in range(BATCH)])
        x = torch.from_numpy(np.stack(xs))[:, None].to(DEVICE); y = torch.from_numpy(np.stack(ys)).to(DEVICE)
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            lg = sc.first_output(model(x))
        q = agg8(torch.softmax(lg.float(), 1)); oh = F.one_hot(y, 8).permute(0, 4, 1, 2, 3).float()
        inter = (q * oh).sum((0, 2, 3, 4)); den = q.sum((0, 2, 3, 4)) + oh.sum((0, 2, 3, 4))
        present = oh.sum((0, 2, 3, 4))[1:] > 0
        dice = 1 - ((2 * inter[1:] + 1e-5) / (den[1:] + 1e-5))[present].mean() if present.any() else torch.zeros((), device=DEVICE)
        loss = dice + F.nll_loss(torch.log(q + 1e-6), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if it % 100 == 0 or it == ITERS:
            log.append(dict(iteration=it, loss=float(loss), dice_loss=float(dice), seconds=time.time() - t0))
            print(f"    draw {d} iter {it}/{ITERS} loss {float(loss):.4f}", flush=True)
    model.eval(); torch.save(model.state_dict(), path); pd.DataFrame(log).to_csv(os.path.join(TAB, f"training_log_draw{d}.csv"), index=False)
    json.dump(dict(draw=d, calibration_cases=calib, iterations=ITERS, lr=LR, weight_decay=WD, batch=BATCH, roi=list(roi)), open(os.path.join(MOD, f"draw{d}", "config.json"), "w"), indent=2)
    return model


# ============================================================================= evaluation
def fuse(s8, sid, ch):
    t = np.load(os.path.join(f2.WORK2, "probs", f"{sid}_teach.npz")); T = {src: t[src].astype(np.float32) / 255 for src in f2.SOURCES}
    if any(v.shape != s8.shape for v in T.values()):
        return None
    out = np.empty_like(s8); a0 = float(np.median([ch[j][1] for j in range(1, 8)])); src0 = pd.Series([ch[j][0] for j in range(1, 8)]).mode()[0]
    out[0] = (1 - a0) * s8[0] + a0 * T[src0][0]
    for j in range(1, 8):
        src, al = ch[j]; out[j] = (1 - al) * s8[j] + al * T[src][j]
    return out.argmax(0)


def evaluate(d, calib, model, S, sids, cfg, ch, rows, done, cache):
    for sid in sids:
        if sid in calib or (sid, d) in done:
            continue
        s = S[sid]; t0 = time.time(); _, raw, sl, a, aff = volume(s)
        _, P = rc.segment(model, raw, cfg)                                       # same crop + normalisation as S5h
        s8 = fe.student8(P); gt = np.rint(fe.load_ras(s["dseg"])[0]).astype(int); sp = fe.load_ras(s["dseg"])[2]
        labs = {"FT5": s8.argmax(0)}
        if ch is not None and os.path.exists(os.path.join(f2.WORK2, "probs", f"{sid}_teach.npz")):
            fz = fuse(s8, sid, ch)
            if fz is not None:
                labs["FT5+RAF"] = fz
            t = np.load(os.path.join(f2.WORK2, "probs", f"{sid}_teach.npz")); tv = t["voxtell"].astype(np.float32) / 255
            if tv.shape == s8.shape:
                labs["FT5+VLM"] = (0.5 * s8 + 0.5 * tv).argmax(0)                          # pre-specified equal weights
        for m, l in labs.items():
            fa = np.zeros(a.shape, np.int16); fa[sl] = fe.T2F[l]
            for r in f2.metrics_rows(m, s, fe.to_native(fa, aff, s, f"feta7_{m.replace('+', '_')}_d{d}"), gt, sp):
                r["draw"] = d; rows.append(r)
        done.add((sid, d)); pickle.dump((rows, done), open(cache, "wb"))
        print(f"  [draw {d}] {sid} {s['group']:12s} FT5 {np.mean([r['dice'] for r in rows if r['subject'] == sid and r['draw'] == d and r['method'] == 'FT5']):.3f}"
              + (f"  FT5+RAF {np.mean([r['dice'] for r in rows if r['subject'] == sid and r['draw'] == d and r['method'] == 'FT5+RAF']):.3f}" if "FT5+RAF" in labs else "")
              + f"  ({time.time() - t0:.0f} s)", flush=True)


def main():
    S = subjects(); sids, D = draws(S); cfg = kc.baseline_cfg(fe.STUDENT)
    print(f"subjects {len(sids)}; {len(D)} draws of {f2.K_SHOT} labelled cases: {D}")
    cache = os.path.join(OUT, "eval_cache.pkl"); rows, done = pickle.load(open(cache, "rb")) if os.path.exists(cache) else ([], set())
    sw = pickle.load(open(os.path.join(f2.WORK2, "seg2_cache.pkl"), "rb")).get("sweep7", {}).get("S5h", {}) if os.path.exists(os.path.join(f2.WORK2, "seg2_cache.pkl")) else {}
    for d, calib in enumerate(D):
        print(f"== draw {d}: fine-tuning C4 on {calib}", flush=True)
        model = finetune(d, calib, S, cfg)
        ch = f2.raf_choose(sw, [c for c in calib if c in sw]) if sw and any(c in sw for c in calib) else None
        evaluate(d, calib, model, S, sids, cfg, ch, rows, done, cache)
        del model; torch.cuda.empty_cache()
    pd.DataFrame([dict(draw=d, calibration_cases=" ".join(c)) for d, c in enumerate(D)]).to_csv(os.path.join(TAB, "draws.csv"), index=False)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(TAB, "seg_metrics_subject_ft_by_draw.csv"), index=False)
    num = [c for c in ("dice", "iou", "hd95_mm", "assd_mm", "nsd_1mm", "vol_similarity", "ga") if c in R]
    FT = R.groupby(["method", "subject", "group", "tissue"], as_index=False)[num].mean()            # mean over draws
    v2p = os.path.join(f2.TAB, "seg_metrics_subject_v1v2.csv")
    V = pd.read_csv(v2p) if os.path.exists(v2p) else pd.DataFrame(columns=FT.columns)
    V = V[V.method.isin(["S1", "S5m", "S5h", "S6h", "S7k5", "S7"])][["method", "subject", "group", "tissue"] + [c for c in num if c in V]]
    A = pd.concat([V, FT], ignore_index=True); A = A[A.subject.isin(set(FT.subject))]
    A.to_csv(os.path.join(TAB, "seg_metrics_subject_ft.csv"), index=False)
    summ, st = [], []
    for (m, g), d in pd.concat([A, A.assign(group="all")]).groupby(["method", "group"]):
        sm = d.groupby("subject")[["dice", "hd95_mm"]].mean(); de = sc.describe(sm.dice)
        summ.append(dict(method=METHODS.get(m, m), group=g, n=len(sm), dice_mean=de["mean"], dice_ci_low=de["ci_low"], dice_ci_high=de["ci_high"], hd95_mm_mean=sm.hd95_mm.mean()))
        for t, dd in d.groupby("tissue"):
            summ.append(dict(method=METHODS.get(m, m), group=g, tissue=t, n=len(dd), dice_mean=dd.dice.mean(), hd95_mm_mean=dd.hd95_mm.mean()))
    pd.DataFrame(summ).to_csv(os.path.join(TAB, "seg_summary_ft.csv"), index=False)
    pairs = [("FT5", "S5m", "fine-tuning effect (same input)"), ("FT5+VLM", "FT5", "VoxTell on top of fine-tuning"), ("FT5+VLM", "S7k5", "FT5+VLM vs RAF, same 5 cases"),
             ("FT5+VLM", "S1", "FT5+VLM vs VoxTell zero-shot"), ("FT5+VLM", "S7", "FT5+VLM vs RAF leave-one-out"), ("FT5", "S5h", "fine-tuning vs C4h"), ("FT5", "S7k5", "fine-tune vs RAF, same 5 cases"), ("FT5", "S1", "FT5 vs VoxTell zero-shot"),
             ("FT5+RAF", "FT5", "RAF on top of fine-tuning"), ("FT5+RAF", "S7k5", "FT5+RAF vs RAF"), ("FT5+RAF", "S1", "FT5+RAF vs VoxTell zero-shot"),
             ("FT5+RAF", "S7", "FT5+RAF vs RAF leave-one-out")]
    for g in ("all", "neurotypical", "pathological"):
        d = A if g == "all" else A[A.group == g]; W = d.pivot_table(index="subject", columns="method", values="dice", aggfunc="mean"); rr = []
        for a_, b_, why in pairs:
            if {a_, b_} <= set(W):
                m = W[[a_, b_]].dropna()
                rr.append(dict(test=f"Wilcoxon mean Dice: {why}", group=g, a=METHODS[a_], b=METHODS[b_], mean_a=m[a_].mean(), mean_b=m[b_].mean(), delta=(m[a_] - m[b_]).mean(), **sc.paired_test(m[a_], m[b_])))
        okr = [r for r in rr if not np.isnan(r["p"])]
        for r, q in zip(okr, sc.holm([r["p"] for r in okr])):
            r["p_holm"] = q
        st += rr
    pd.DataFrame(st).to_csv(os.path.join(TAB, "seg_stats_ft.csv"), index=False)
    T = A.groupby(["method", "subject", "group"]).dice.mean().reset_index()
    tab = T.groupby(["method", "group"]).dice.mean().unstack(); tab["all"] = T.groupby("method").dice.mean()
    tab = tab.reindex([m for m in METHODS if m in tab.index]); tab.index = [METHODS[m] for m in tab.index]
    tab.to_csv(os.path.join(TAB, "compare_ft.csv")); print("\nFeTA mean Dice on the non-training subjects (FT averaged over draws):\n" + tab.round(4).to_string())
    ms = [m for m in METHODS if m in set(A.method)]; groups = ["all", "neurotypical", "pathological"]
    fig, ax = plt.subplots(figsize=(10, 4.2), facecolor="white"); w = 0.8 / max(1, len(ms))
    for i, m in enumerate(ms):
        vals, err = [], []
        for g in groups:
            v = T[(T.method == m) & ((T.group == g) | (g == "all"))].dice; vals.append(v.mean()); err.append(1.96 * v.std() / np.sqrt(max(1, len(v))))
        ax.bar(np.arange(3) + (i - (len(ms) - 1) / 2) * w, vals, w * 0.9, yerr=err, capsize=2, color=MCOL[m], label=METHODS[m])
    ax.set_xticks(range(3)); ax.set_xticklabels(groups); ax.set_ylim(0, 1); ax.set_ylabel("mean Dice vs manual (7 tissues)")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1)); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"FeTA with {f2.K_SHOT} labelled cases: fine-tuning vs VLM fusion", fontsize=10)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_ft1_dice.{e}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    P = A.groupby(["method", "tissue"]).dice.mean().unstack().reindex([m for m in METHODS if m in set(A.method)])
    fig, ax = plt.subplots(figsize=(11, 4), facecolor="white"); w = 0.8 / max(1, len(P))
    for i, m in enumerate(P.index):
        ax.bar(np.arange(P.shape[1]) + (i - (len(P) - 1) / 2) * w, P.loc[m].values, w * 0.9, color=MCOL[m], label=METHODS[m])
    ax.set_xticks(range(P.shape[1])); ax.set_xticklabels(P.columns, rotation=20, ha="right", fontsize=8); ax.set_ylim(0, 1); ax.set_ylabel("Dice")
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1, 1)); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Per tissue", fontsize=10)
    for e in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"fig_ft2_dice_per_tissue.{e}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nresults ->", OUT)


if __name__ == "__main__":
    main()
