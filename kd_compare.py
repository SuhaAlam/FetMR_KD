"""
kd_compare.py — ablation tables, statistics and article figures for C0-C5
Run any time (uses whatever runs are finished):   python kd_compare.py
Inputs : runs in results_kd/ (C0 can also be read from an existing baseline folder, see BASELINE_DIRS).
Outputs: results_kd/ablation_tables/   (CSV)      results_kd/article_figures/   (PNG 300 dpi + PDF)

Tables (for val and test):
  ablation_main_{split}.csv          C0-C5 on the main student: all metrics (mean, SD, 95% CI), ΔDice vs C0,
                                     Wilcoxon vs C0 and vs the previous step (Holm), rank-biserial effect size
  ablation_friedman_{split}.csv      Friedman test across C0-C5 (per-scan Dice)
  ablation_structures_{split}.csv    Dice of all 32 structures for C0-C5 + Δ vs C0 + Wilcoxon C_best vs C0 (Holm)
  ablation_ga_groups_{split}.csv     Dice per GA group (<26, 26-30, 30-34, >=34) for C0-C5
  students_{split}.csv               C0 vs best config for every student (Wilcoxon, Holm over students)
  seeds_{split}.csv                  3-seed comparison C0 vs best config on the main student
  best_config.txt                    best of C1-C5 chosen on VALIDATION Dice (never on test)
Figures:
  fig1_ablation_bars, fig2_ablation_box, fig3_structure_delta, fig4_students, fig5_qualitative,
  fig6_teacher_reliability, fig7_seeds, fig8_dice_vs_ga
"""
import os, glob, itertools
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import kd_common as kc
import seg_common as sc
from seg_common import describe, holm, paired_test, CLASS_NAMES, N_CLASSES, LABEL_CMAP, LUT, GA_BINS, GA_LABELS

MAIN = os.environ.get("KD_MAIN_STUDENT", "SwinUNETR3D")
CONFIGS = ["C0", "C1", "C2", "C3", "C4", "C5"]
LABELS = {"C0": "C0 baseline\n(no teacher)", "C1": "C1 MedSAM", "C2": "C2 VoxTell", "C3": "C3 MedSAM+VoxTell\n(equal)",
          "C4": "C4 + adaptive\nweighting", "C5": "C5 + anatomical\nalignment (full)"}
SHORT = {"C0": "C0\nbaseline", "C1": "C1\nMedSAM", "C2": "C2\nVoxTell", "C3": "C3\ndual (equal)",
         "C4": "C4\n+ adaptive", "C5": "C5\n+ alignment"}
COLORS = {"C0": "#8c8c8c", "C1": "#4C72B0", "C2": "#8172B2", "C3": "#55A868", "C4": "#DD8452", "C5": "#C44E52"}
METRICS = [("dice_mean", "Dice"), ("iou_mean", "IoU"), ("precision_mean", "Precision"), ("recall_mean", "Recall"),
           ("hd95_mean", "HD95 (mm)"), ("assd_mean", "ASSD (mm)"), ("nsd_1mm_mean", "NSD@1mm"),
           ("vol_similarity_mean", "Vol. similarity"), ("abs_vol_err_pct_mean", "Abs. vol. error (%)")]
TAB = os.path.join(kc.KD_ROOT, "ablation_tables"); FIG = os.path.join(kc.KD_ROOT, "article_figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)


def run_dir(student, config, seed=42):
    if config == "C0" and seed == 42 and kc.baseline_dir(student):
        return kc.baseline_dir(student)
    d = os.path.join(kc.KD_ROOT, f"{student}_{config}_seed{seed}")
    return d if os.path.exists(os.path.join(d, "metrics_scan_test.csv")) else None


def load(d, split, kind="scan"):
    f = os.path.join(d, f"metrics_{kind}_{split}.csv") if d else None
    return pd.read_csv(f) if f and os.path.exists(f) else None


def stars(p):
    return "" if p is None or np.isnan(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight"); plt.close(fig)


def best_config():
    vals = {}
    for c in CONFIGS[1:]:
        ps = load(run_dir(MAIN, c), "val")
        if ps is not None:
            vals[c] = ps.dice_mean.mean()
    if not vals:
        return None
    b = max(vals, key=vals.get)
    with open(os.path.join(TAB, "best_config.txt"), "w") as f:
        f.write(f"best config (validation Dice, {MAIN}, seed 42): {b}\n")
        for c, v in vals.items():
            f.write(f"  {c}: val Dice {v:.4f}\n")
    return b


# ----------------------------------------------------------------------------- main ablation (one student)
def ablation(split, best):
    S = {c: load(run_dir(MAIN, c), split) for c in CONFIGS}
    S = {c: v for c, v in S.items() if v is not None}
    if "C0" not in S or len(S) < 2:
        print(f"[{split}] ablation: need the baseline and at least one KD run"); return S
    base = S["C0"]; rows = []
    for c, ps in S.items():
        r = dict(config=c, description=LABELS[c].replace("\n", " "), n_scans=len(ps))
        for m, _ in METRICS:
            de = describe(ps[m]); r[f"{m}"] = de["mean"]; r[f"{m}_sd"] = de["sd"]
            if m in ("dice_mean", "hd95_mean"):
                r[f"{m}_ci_low"], r[f"{m}_ci_high"] = de["ci_low"], de["ci_high"]
        r["structures_missed"] = int(ps.n_missed.sum())
        m = ps.merge(base, on="scan", suffixes=("", "_c0"))
        r["delta_dice_vs_C0"] = (m.dice_mean - m.dice_mean_c0).mean()
        r["delta_hd95_vs_C0"] = (m.hd95_mean - m.hd95_mean_c0).mean()
        if c != "C0":
            t = paired_test(m.dice_mean, m.dice_mean_c0); r["p_dice_vs_C0"], r["r_rb_vs_C0"] = t["p"], t["r_rb"]
            t = paired_test(m.hd95_mean, m.hd95_mean_c0); r["p_hd95_vs_C0"] = t["p"]
            prev = CONFIGS[CONFIGS.index(c) - 1]
            if prev in S:
                mp = ps.merge(S[prev], on="scan", suffixes=("", "_prev"))
                t = paired_test(mp.dice_mean, mp.dice_mean_prev)
                r["delta_dice_vs_prev"], r["p_dice_vs_prev"] = (mp.dice_mean - mp.dice_mean_prev).mean(), t["p"]
        rows.append(r)
    T = pd.DataFrame(rows)
    for col in ("p_dice_vs_C0", "p_hd95_vs_C0", "p_dice_vs_prev"):
        if col in T:
            ok = T[col].notna()
            T.loc[ok, col + "_holm"] = holm(T.loc[ok, col].values)
    T.to_csv(os.path.join(TAB, f"ablation_main_{split}.csv"), index=False)
    print(f"\n[{split}] ablation on {MAIN}\n" +
          T[["config", "dice_mean", "dice_mean_sd", "hd95_mean", "delta_dice_vs_C0"] +
            (["p_dice_vs_C0_holm"] if "p_dice_vs_C0_holm" in T else [])].round(4).to_string(index=False))

    # Friedman across all available configs
    piv = pd.concat([S[c].set_index("scan").dice_mean.rename(c) for c in S], axis=1).dropna()
    if piv.shape[1] >= 3 and len(piv) >= 5:
        chi, p = stats.friedmanchisquare(*[piv[c] for c in piv])
        ranks = piv.rank(axis=1, ascending=False).mean()
        pd.DataFrame([dict(test="Friedman (per-scan Dice)", configs=" ".join(piv.columns), n_scans=len(piv),
                           chi2=chi, p=p, **{f"mean_rank_{c}": ranks[c] for c in piv})]).to_csv(
            os.path.join(TAB, f"ablation_friedman_{split}.csv"), index=False)

    # per structure
    P = {c: load(run_dir(MAIN, c), split, "class") for c in S}
    st = pd.DataFrame({c: P[c].groupby("structure").dice.mean() for c in P if P[c] is not None})
    st = st.reindex([CLASS_NAMES[i] for i in range(1, N_CLASSES)])
    for c in st.columns:
        if c != "C0":
            st[f"delta_{c}"] = st[c] - st["C0"]
    if best and best in P and P[best] is not None:
        pv = []
        for s in st.index:
            a = P[best][P[best].structure == s][["scan", "dice"]]
            b = P["C0"][P["C0"].structure == s][["scan", "dice"]]
            m = a.merge(b, on="scan", suffixes=("", "_c0"))
            pv.append(paired_test(m.dice, m.dice_c0)["p"])
        st[f"p_{best}_vs_C0"] = pv
        ok = st[f"p_{best}_vs_C0"].notna()
        st.loc[ok, f"p_{best}_vs_C0_holm"] = holm(st.loc[ok, f"p_{best}_vs_C0"].values)
    st.to_csv(os.path.join(TAB, f"ablation_structures_{split}.csv"))

    # GA groups
    g = []
    for c, ps in S.items():
        for lab, d in ps.groupby(pd.cut(ps.ga, GA_BINS, labels=GA_LABELS), observed=True):
            de = describe(d.dice_mean)
            g.append(dict(config=c, ga_group=lab, n=de["n"], dice_mean=de["mean"], dice_sd=de["sd"],
                          ci_low=de["ci_low"], ci_high=de["ci_high"]))
    pd.DataFrame(g).to_csv(os.path.join(TAB, f"ablation_ga_groups_{split}.csv"), index=False)

    # ---- figures
    cs = list(S)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), facecolor="white")
    for j, (m, lab) in enumerate((("dice_mean", "Mean Dice (32 structures)"), ("hd95_mean", "Mean HD95 (mm)"))):
        y = T.set_index("config")[m].reindex(cs)
        lo = T.set_index("config").get(f"{m}_ci_low", y).reindex(cs); hi = T.set_index("config").get(f"{m}_ci_high", y).reindex(cs)
        ax[j].bar(range(len(cs)), y, color=[COLORS[c] for c in cs], width=0.65)
        ax[j].errorbar(range(len(cs)), y, yerr=[y - lo, hi - y], fmt="none", ecolor="black", capsize=4, lw=1)
        pcol = "p_dice_vs_C0_holm" if m == "dice_mean" else "p_hd95_vs_C0_holm"
        if pcol in T:
            for i, c in enumerate(cs):
                if c != "C0":
                    ax[j].text(i, hi[c], stars(T.set_index("config").loc[c, pcol]), ha="center", va="bottom", fontsize=10)
        rng = (hi.max() - lo.min()) or 0.01
        ax[j].set_ylim(lo.min() - 0.6 * rng, hi.max() + 0.4 * rng)
        ax[j].set_xticks(range(len(cs))); ax[j].set_xticklabels([SHORT[c] for c in cs], fontsize=8.5)
        ax[j].set_ylabel(lab); ax[j].spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Ablation of the teacher configuration — {MAIN}, {split} (bars: mean, whiskers: 95% CI; "
                 f"* Holm-corrected Wilcoxon vs C0)", fontsize=10)
    save(fig, f"fig1_ablation_bars_{split}")

    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor="white")
    bp = ax.boxplot([S[c].dice_mean for c in cs], patch_artist=True, widths=0.55, showfliers=False)
    for b, c in zip(bp["boxes"], cs):
        b.set_facecolor(COLORS[c]); b.set_alpha(0.75)
    for i, c in enumerate(cs):
        ax.scatter(np.random.default_rng(i).normal(i + 1, 0.05, len(S[c])), S[c].dice_mean, s=8, color="black", alpha=0.5)
    ax.set_xticks(range(1, len(cs) + 1)); ax.set_xticklabels([SHORT[c] for c in cs], fontsize=8.5)
    ax.set_ylabel("Per-scan mean Dice"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"{MAIN} — {split}", fontsize=10)
    save(fig, f"fig2_ablation_box_{split}")

    dcols = [c for c in st.columns if c.startswith("delta_")]
    if dcols:
        D = st[dcols] * 100
        v = np.nanmax(np.abs(D.values)) or 1
        fig, ax = plt.subplots(figsize=(1.3 * len(dcols) + 3, 9), facecolor="white")
        im = ax.imshow(D.values, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                ax.text(j, i, f"{D.values[i, j]:+.1f}", ha="center", va="center", fontsize=6.5)
        ax.set_xticks(range(len(dcols))); ax.set_xticklabels([LABELS[c[6:]].replace("\n", " ") for c in dcols], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(D))); ax.set_yticklabels(D.index, fontsize=7)
        plt.colorbar(im, ax=ax, label="ΔDice vs C0 (×100)", shrink=0.6)
        ax.set_title(f"Per-structure change in Dice vs baseline — {MAIN}, {split}", fontsize=10)
        save(fig, f"fig3_structure_delta_{split}")

    fig, ax = plt.subplots(figsize=(6, 4), facecolor="white")
    for c in [x for x in ("C0", best) if x in S]:
        ps = S[c].sort_values("ga")
        ax.scatter(ps.ga, ps.dice_mean, s=14, color=COLORS[c], label=LABELS[c].replace("\n", " "))
        z = np.polyfit(ps.ga, ps.dice_mean, 2); xs = np.linspace(ps.ga.min(), ps.ga.max(), 50)
        ax.plot(xs, np.polyval(z, xs), color=COLORS[c], lw=1.5)
    ax.set_xlabel("Gestational age (weeks)"); ax.set_ylabel("Per-scan mean Dice"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title(f"Dice vs GA — {MAIN}, {split}", fontsize=10)
    save(fig, f"fig8_dice_vs_ga_{split}")
    return S


# ----------------------------------------------------------------------------- other students
def students(split, best):
    if not best:
        return
    rows = []
    for d in sorted(glob.glob(os.path.join(kc.KD_ROOT, f"*_{best}_seed42"))):
        st = os.path.basename(d)[: -len(f"_{best}_seed42")]
        if "_L" in st:
            continue
        b, k = load(run_dir(st, "C0"), split), load(d, split)
        if b is None or k is None:
            continue
        m = k.merge(b, on="scan", suffixes=("", "_c0"))
        t = paired_test(m.dice_mean, m.dice_mean_c0); th = paired_test(m.hd95_mean, m.hd95_mean_c0)
        r = dict(student=st, n_scans=len(m))
        for tag, ps in (("C0", b), (best, k)):
            de = describe(ps.dice_mean)
            r.update({f"dice_{tag}": de["mean"], f"dice_sd_{tag}": de["sd"], f"dice_ci_low_{tag}": de["ci_low"],
                      f"dice_ci_high_{tag}": de["ci_high"], f"hd95_{tag}": ps.hd95_mean.mean(),
                      f"nsd_{tag}": ps.nsd_1mm_mean.mean()})
        r.update(delta_dice=(m.dice_mean - m.dice_mean_c0).mean(), p_dice=t["p"], r_rb=t["r_rb"],
                 delta_hd95=(m.hd95_mean - m.hd95_mean_c0).mean(), p_hd95=th["p"])
        rows.append(r)
    if not rows:
        return
    T = pd.DataFrame(rows)
    T["p_dice_holm"] = holm(T.p_dice.fillna(1).values); T["p_hd95_holm"] = holm(T.p_hd95.fillna(1).values)
    T.to_csv(os.path.join(TAB, f"students_{split}.csv"), index=False)
    print(f"\n[{split}] {best} vs baseline across students\n" +
          T[["student", "dice_C0", f"dice_{best}", "delta_dice", "p_dice_holm"]].round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(2.2 * len(T) + 2, 4), facecolor="white")
    x = np.arange(len(T)); w = 0.36
    for j, tag in enumerate(("C0", best)):
        y = T[f"dice_{tag}"]; err = [y - T[f"dice_ci_low_{tag}"], T[f"dice_ci_high_{tag}"] - y]
        ax.bar(x + (j - 0.5) * w, y, w, yerr=err, capsize=3, color=COLORS[tag], label=LABELS[tag].replace("\n", " "))
    for i, r in T.iterrows():
        ax.text(i, max(r[f"dice_ci_high_C0"], r[f"dice_ci_high_{best}"]) + 0.002, stars(r.p_dice_holm), ha="center", fontsize=10)
    lo = min(T[f"dice_ci_low_C0"].min(), T[f"dice_ci_low_{best}"].min())
    ax.set_ylim(lo - 0.03, None); ax.set_xticks(x); ax.set_xticklabels(T.student)
    ax.set_ylabel("Mean Dice (32 structures)"); ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False); ax.set_title(f"Baseline vs {best} across students — {split}", fontsize=10)
    save(fig, f"fig4_students_{split}")


# ----------------------------------------------------------------------------- seeds
def seeds(split, best):
    if not best:
        return
    per = {}
    for tag in ("C0", best):
        for s in (42, 43, 44):
            ps = load(run_dir(MAIN, tag, s), split)
            if ps is not None:
                per[(tag, s)] = ps.set_index("scan").dice_mean
    have = {t: [s for (tt, s) in per if tt == t] for t in ("C0", best)}
    if len(have["C0"]) < 2 or len(have[best]) < 2:
        return
    rows = [dict(config=t, seed=s, dice_mean=per[(t, s)].mean()) for (t, s) in per]
    a = pd.concat([per[("C0", s)] for s in have["C0"]], axis=1).mean(1)
    b = pd.concat([per[(best, s)] for s in have[best]], axis=1).mean(1)
    m = pd.concat([a.rename("c0"), b.rename("best")], axis=1).dropna()
    t = paired_test(m.best, m.c0)
    for tag, sv in (("C0", have["C0"]), (best, have[best])):
        v = [per[(tag, s)].mean() for s in sv]
        rows.append(dict(config=tag, seed="mean ± SD over seeds", dice_mean=np.mean(v), dice_sd_over_seeds=np.std(v, ddof=1)))
    rows.append(dict(config=f"{best} vs C0", seed="per-scan Dice averaged over seeds", dice_mean=(m.best - m.c0).mean(),
                     wilcoxon_p=t["p"], r_rb=t["r_rb"], n_scans=len(m)))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, f"seeds_{split}.csv"), index=False)
    fig, ax = plt.subplots(figsize=(4, 4), facecolor="white")
    for i, tag in enumerate(("C0", best)):
        v = [per[(tag, s)].mean() for s in have[tag]]
        ax.scatter([i] * len(v), v, color=COLORS[tag], s=40); ax.errorbar(i + 0.15, np.mean(v), yerr=np.std(v, ddof=1),
                                                                       fmt="o", color="black", capsize=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels([LABELS["C0"], LABELS[best]], fontsize=8); ax.set_xlim(-0.5, 1.6)
    ax.set_ylabel("Mean Dice"); ax.set_title(f"3 seeds — {MAIN}, {split} (p = {t['p']:.3g})", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, f"fig7_seeds_{split}")


# ----------------------------------------------------------------------------- low-label experiment
LOW_CONFIG = os.environ.get("KD_LOW_CONFIG", "C5")


def lowlabel(split):
    def d(c, p):
        if p == 100:
            return run_dir(MAIN, c)
        x = os.path.join(kc.KD_ROOT, f"{MAIN}_{c}_L{p}_seed42")
        return x if os.path.exists(os.path.join(x, "metrics_scan_test.csv")) else None
    pcts = sorted({int(os.path.basename(x).split("_L")[1].split("_")[0])
                   for x in glob.glob(os.path.join(kc.KD_ROOT, f"{MAIN}_*_L*_seed42"))})
    if not pcts:
        return
    rows = []
    for p in pcts + [100]:
        a, b = load(d("C0", p), split), load(d(LOW_CONFIG, p), split)
        r = dict(labelled_pct=p)
        for tag, ps in (("C0", a), (LOW_CONFIG, b)):
            if ps is not None:
                de = describe(ps.dice_mean)
                r.update({f"dice_{tag}": de["mean"], f"dice_sd_{tag}": de["sd"], f"dice_ci_low_{tag}": de["ci_low"],
                          f"dice_ci_high_{tag}": de["ci_high"], f"hd95_{tag}": ps.hd95_mean.mean(),
                          f"nsd_{tag}": ps.nsd_1mm_mean.mean(), f"missed_{tag}": int(ps.n_missed.sum())})
        if a is not None and b is not None:
            m = b.merge(a, on="scan", suffixes=("", "_c0"))
            t = paired_test(m.dice_mean, m.dice_mean_c0); th = paired_test(m.hd95_mean, m.hd95_mean_c0)
            r.update(delta_dice=(m.dice_mean - m.dice_mean_c0).mean(), p_dice=t["p"], r_rb=t["r_rb"],
                     delta_hd95=(m.hd95_mean - m.hd95_mean_c0).mean(), p_hd95=th["p"])
        rows.append(r)
    T = pd.DataFrame(rows)
    if "p_dice" in T:
        ok = T.p_dice.notna(); T.loc[ok, "p_dice_holm"] = holm(T.loc[ok, "p_dice"].values)
    T.to_csv(os.path.join(TAB, f"lowlabel_{split}.csv"), index=False)
    cols = [c for c in ["labelled_pct", "dice_C0", f"dice_{LOW_CONFIG}", "delta_dice", "p_dice_holm"] if c in T]
    print(f"\n[{split}] low-label: C0 vs {LOW_CONFIG}\n" + T[cols].round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.5, 4), facecolor="white")
    for tag in ("C0", LOW_CONFIG):
        if f"dice_{tag}" not in T:
            continue
        t = T.dropna(subset=[f"dice_{tag}"])
        y = t[f"dice_{tag}"]
        ax.errorbar(t.labelled_pct, y, yerr=[y - t[f"dice_ci_low_{tag}"], t[f"dice_ci_high_{tag}"] - y], marker="o",
                    capsize=4, color=COLORS[tag], label=LABELS[tag].replace("\n", " "))
    if "p_dice_holm" in T:
        for _, r in T.dropna(subset=["p_dice_holm"]).iterrows():
            ax.text(r.labelled_pct, max(r[f"dice_ci_high_C0"], r[f"dice_ci_high_{LOW_CONFIG}"]) + 0.003,
                    stars(r.p_dice_holm), ha="center", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks(pcts + [100]); ax.set_xticklabels([f"{p}%" for p in pcts + [100]])
    ax.set_xlabel("Labelled training scans"); ax.set_ylabel("Mean Dice (32 structures)")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"Low-label setting — {MAIN}, {split}", fontsize=10)
    save(fig, f"fig9_low_label_{split}")


# ----------------------------------------------------------------------------- qualitative figure
def qualitative(best, n_cases=3):
    import monai.transforms as mt
    cs = [c for c in CONFIGS if run_dir(MAIN, c) and os.path.isdir(os.path.join(run_dir(MAIN, c), "predictions", "test"))]
    if len(cs) < 2:
        return
    common = set.intersection(*[set(load(run_dir(MAIN, c), "test").scan) for c in cs])
    ps = load(run_dir(MAIN, "C0"), "test")
    ps = ps[ps.scan.isin(common)].sort_values("ga")
    pick = [ps.iloc[0], ps.iloc[len(ps) // 2], ps.iloc[-1]][:n_cases]
    files = {f["scan"]: f for f in sc.read_split()["test"]}
    tf = mt.Compose(sc.base_transforms(True))
    fig, ax = plt.subplots(len(pick), len(cs) + 2, figsize=(2.4 * (len(cs) + 2), 2.6 * len(pick)), facecolor="white")
    ax = np.atleast_2d(ax)
    gray = plt.get_cmap("gray").copy()
    for r, row in enumerate(pick):
        d = tf(files[row.scan]); img = d["image"][0].numpy(); gt = d["label"][0].numpy().astype(int)
        k = sc._mid(gt, 2)
        I, Gs = sc._sl(img, 2, k), sc._sl(gt, 2, k)
        nz = I[I != 0]; lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99.5)) if nz.size else (0, 1)
        panels = [("MRI", None), ("Ground truth", Gs)]
        for c in cs:
            p = np.asarray(nib.load(os.path.join(run_dir(MAIN, c), "predictions", "test", f"sub-{row.scan}_pred.nii.gz")).dataobj)
            p = LUT[np.clip(np.rint(p).astype(int), 0, 255)]
            if p.shape != gt.shape:
                panels.append((c, None)); continue
            dsc = load(run_dir(MAIN, c), "test").set_index("scan").loc[row.scan, "dice_mean"]
            panels.append((f"{c}  Dice {dsc:.3f}", sc._sl(p, 2, k)))
        for q, (t, ov) in enumerate(panels):
            a = ax[r, q]; a.imshow(np.ma.masked_equal(I, 0), cmap=gray, vmin=lo, vmax=hi)
            if ov is not None:
                a.imshow(np.ma.masked_equal(ov, 0), cmap=LABEL_CMAP, vmin=0, vmax=N_CLASSES - 1, alpha=0.55, interpolation="nearest")
            a.set_title(t if r or q > 1 else t, fontsize=8); a.axis("off")
        ax[r, 0].set_title(f"{row.scan}  GA {row.ga:.1f} w", fontsize=8)
    fig.suptitle(f"Qualitative comparison of C0-C5 — {MAIN}, test (young / mid / old GA)", fontsize=10)
    plt.tight_layout(); save(fig, "fig5_qualitative_test")


def teacher_figure():
    p = os.path.join(kc.TEACHER_ROOT, "teacher_reliability.csv")
    if not os.path.exists(p):
        return
    r = pd.read_csv(p); a = kc.teacher_reliability().numpy()
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), facecolor="white")
    x = np.arange(len(r)); w = 0.38
    ax[0].bar(x - w / 2, r.medsam, w, color=COLORS["C1"], label="MedSAM (2D visual)")
    ax[0].bar(x + w / 2, r.voxtell, w, color=COLORS["C2"], label="VoxTell (3D language)")
    ax[0].set_ylabel("Validation Dice"); ax[0].set_ylim(0, 1.18); ax[0].legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    ax[0].set_title("Teacher reliability per structure", fontsize=10)
    ax[1].bar(x, a[0], color=COLORS["C1"], label="MedSAM"); ax[1].bar(x, a[1], bottom=a[0], color=COLORS["C2"], label="VoxTell")
    ax[1].set_ylim(0, 1.18); ax[1].legend(frameon=False, fontsize=8, ncol=2, loc="upper center")
    ax[1].set_ylabel("Adaptive weight (C4/C5)"); ax[1].set_title("Structure-level teacher weights", fontsize=10)
    for q in ax:
        q.set_xticks(x); q.set_xticklabels(r.target.str.replace("_", " "), rotation=30, ha="right", fontsize=8)
        q.spines[["top", "right"]].set_visible(False)
    save(fig, "fig6_teacher_reliability")


if __name__ == "__main__":
    best = best_config()
    print("best config on validation:", best)
    for split in ("val", "test"):
        ablation(split, best); students(split, best); seeds(split, best); lowlabel(split)
    try:
        qualitative(best)
    except Exception as e:
        print("qualitative figure skipped:", e)
    teacher_figure()
    print("\ntables  ->", TAB, "\nfigures ->", FIG)
