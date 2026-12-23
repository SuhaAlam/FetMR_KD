"""
report_common.py — shared engine for the physician-facing reports (CRL-2025, FeTA, web app)
=======================================================================================
* C4 segmentation with probabilities, automatic 3D biometry, region volumes
* CRL-2025 normal reference (C4 on CRL train; measure ~ GA quadratic; threshold from CRL val), cached once and
  reused by every cohort
* analyse(): z-scores, findings, normal / atypical suggestion with an abnormality index and confidence, quality check,
  explainability maps (uncertainty, teacher disagreement, GA attention)
* write_outputs(): PDF (summary, images, growth charts, explainability, optional extra pages), page PNGs, TXT, JSON
Biometry is computed on the 3D segmentation (approximate; not manual 2D calipers).
"""
import os, sys, json, textwrap
import numpy as np, pandas as pd, torch
from scipy import stats, ndimage
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
import kd_common as kc
import seg_common as sc
from zs_common import TARGETS, read_split, load_case

QUICK = "--quick" in sys.argv
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REF_DIR = "/tmp/clinical_quick/cache" if QUICK else os.environ.get("CLINICAL_REFERENCE_DIR", os.path.join(kc.SEG, "results_clinical_reports", "cache"))
os.makedirs(REF_DIR, exist_ok=True)
REG = [t["key"] for t in TARGETS]; RNAME = {t["key"]: t["name"] for t in TARGETS}
G = kc.G; LID = np.array(sc.LABEL_IDS)
COLORS = ["#00000000", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
CM8 = ListedColormap(COLORS)
BIOMETRY = {"bBPD": ("Brain biparietal diameter", "mm"), "bFOD": ("Brain fronto-occipital diameter", "mm"),
            "TCD": ("Transverse cerebellar diameter", "mm"), "atrium": ("Lateral ventricle atrial width (max L/R)", "mm"),
            "CC": ("Corpus callosum length", "mm"), "vermis": ("Vermis height", "mm")}
VOLS = {f"vol_{r}": (f"{RNAME[r][0].upper() + RNAME[r][1:]} volume", "mL") for r in REG}
MEASURES = {**BIOMETRY, **VOLS}
LOG_MEASURES = set(VOLS)
CHARTS = ["vol_whole_brain", "bBPD", "TCD", "atrium", "vol_ventricles", "vol_cortical_gm"]
ID = lambda *ids: np.isin(LID, ids)
DISCLAIMER = "Research prototype (VLM-guided segmentation and GA estimation). Not for clinical diagnosis; to be reviewed by a qualified physician."


# ============================================================================= model + measurements
def load_model(run=None, student="SwinUNETR3D"):
    run = run or os.environ.get("GA_MAIN_RUN", os.path.join(kc.KD_ROOT, f"{student}_C4_seed42"))
    m = kc.build_student(student).to(DEVICE)
    m.load_state_dict(torch.load(os.path.join(run, "best_model.pt"), map_location=DEVICE)); m.eval()
    return m


def crop_box(img, margin=8):
    nz = np.argwhere(img > 0); lo = np.maximum(nz.min(0) - margin, 0); hi = np.minimum(nz.max(0) + margin + 1, img.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


@torch.no_grad()
def segment(model, crop, cfg):
    """crop: raw intensities (0 = background) -> (32-class label map, softmax probabilities [33, ...])."""
    from monai.inferers import SlidingWindowInferer
    x = crop.astype(np.float32).copy(); m = x > 0; x[m] = (x[m] - x[m].mean()) / (x[m].std() + 1e-8)
    inf = SlidingWindowInferer(roi_size=cfg["roi"], sw_batch_size=cfg["sw_batch"], overlap=0.5, mode="gaussian")
    with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
        lg = inf(torch.from_numpy(x)[None, None].to(DEVICE).float(), lambda t: sc.first_output(model(t)))
    P = torch.softmax(lg.float(), 1)[0].cpu().numpy().astype(np.float32)
    return P.argmax(0), P


def extent(mask, axis, sp):
    idx = np.where(mask.any(axis=tuple(a for a in range(mask.ndim) if a != axis)))[0]
    return ((idx.max() - idx.min() + 1) * sp if len(idx) else 0.0), ((idx.min(), idx.max()) if len(idx) else (0, 0))


def coarse_of(lab):
    return np.tensordot(G, np.stack([lab == c for c in range(G.shape[1])]), axes=(1, 0)) > 0


def biometry(lab, sp):
    """Automatic biometry on the 3D label map (RAS: x = left-right, y = posterior-anterior, z = inferior-superior)."""
    brain = lab > 0; thal = ID(77, 78)[lab]; cereb = ID(100, 101, 131)[lab]
    out, geo = {}, {}
    zt = int(np.argmax(thal.sum((0, 1)))) if thal.any() else int(np.argmax(brain.sum((0, 1))))
    sl = brain[:, :, zt]
    row = int(np.argmax(sl.sum(0))); xr = np.where(sl[:, row])[0]
    out["bBPD"] = (xr.max() - xr.min() + 1) * sp[0] if len(xr) else np.nan
    col = int(np.argmax(sl.sum(1))); yr = np.where(sl[col, :])[0]
    out["bFOD"] = (yr.max() - yr.min() + 1) * sp[1] if len(yr) else np.nan
    geo["axial_level"] = zt; geo["bBPD"] = (xr.min(), xr.max(), row) if len(xr) else None; geo["bFOD"] = (yr.min(), yr.max(), col) if len(yr) else None
    if cereb.any():
        zc = int(np.argmax([np.ptp(np.where(cereb[:, :, k].any(1))[0]) if cereb[:, :, k].any() else 0 for k in range(lab.shape[2])]))
        c2 = cereb[:, :, zc]; rowc = int(np.argmax(c2.sum(0))); xa = np.where(c2.any(1))[0]
        out["TCD"] = (xa.max() - xa.min() + 1) * sp[0]; geo["TCD"] = (xa.min(), xa.max(), rowc, zc)
    else:
        out["TCD"] = np.nan
    best = (0, None)
    for ids in ((92,), (93,)):
        v = ID(*ids)[lab]
        if not v.any():
            continue
        yc = np.argwhere(v)[:, 1].mean()
        for k in range(lab.shape[2]):
            s = v[:, :, k].copy(); s[:, int(yc):] = False                                 # posterior part (atrium)
            if s.any():
                d = ndimage.distance_transform_edt(s, sampling=sp[:2])
                if 2 * d.max() > best[0]:
                    i = np.unravel_index(np.argmax(d), d.shape); best = (2 * d.max(), (i[0], i[1], k, d.max()))
    out["atrium"] = best[0] if best[1] else np.nan; geo["atrium"] = best[1]
    out["CC"] = extent(ID(91)[lab], 1, sp[1])[0] if ID(91)[lab].any() else np.nan
    out["vermis"] = extent(ID(131)[lab], 2, sp[2])[0] if ID(131)[lab].any() else np.nan
    vox = float(np.prod(sp)) / 1000; coarse = coarse_of(lab)
    for j, r in enumerate(REG):
        out[f"vol_{r}"] = float(coarse[j].sum() * vox)
    return out, geo, coarse


def measure_array(model, cfg, img, sp, sl=None):
    sl = sl or crop_box(img); crop = img[sl]
    pred, P = segment(model, crop, cfg)
    m, geo, coarse = biometry(pred, sp)
    return dict(img=crop, pred=pred, P=P, sp=sp, sl=sl, m=m, geo=geo, coarse=coarse)


def measure_file(model, cfg, f):
    img, lab, sp, _ = load_case(f); r = measure_array(model, cfg, img, sp)
    r["gt"] = sc.LUT[np.clip(np.rint(lab[r["sl"]]).astype(int), 0, 255)]
    return r


# ============================================================================= normal reference
class Reference:
    """CRL-2025 normal reference from C4 predictions on CRL train (fit) and val (threshold)."""
    def __init__(self, model, cfg):
        p = os.path.join(REF_DIR, "normal_reference.csv")
        if os.path.exists(p):
            R = pd.read_csv(p)
        else:
            rows = []; sp_ = read_split(("train", "val"))
            for split in ("train", "val"):
                fs = sp_[split][:6] if QUICK else sp_[split]
                for i, f in enumerate(fs):
                    r = measure_file(model, cfg, f); rows.append(dict(scan=f["scan"], split=split, ga=f["ga"], **r["m"]))
                    if i % 20 == 0:
                        print(f"  normal reference {split} {i + 1}/{len(fs)}", flush=True)
            R = pd.DataFrame(rows); R.to_csv(p, index=False)
        tr = R[R.split == "train"]; self.fit = {}
        for k in MEASURES:
            y = tr[k].values.astype(float); y = np.log(y + 1e-3) if k in LOG_MEASURES else y; ok = ~np.isnan(y)
            if ok.sum() < 4:
                print(f"  note: '{MEASURES[k][0]}' measurable in only {ok.sum()} reference scans - not reported"); continue
            deg = 2 if ok.sum() >= 10 else 1
            c = np.polyfit(tr.ga.values[ok], y[ok], deg); s = np.std(y[ok] - np.polyval(c, tr.ga.values[ok]), ddof=deg + 1)
            self.fit[k] = (c, max(s, 1e-6))
        va = R[R.split == "val"]
        self.val_scores = np.array([self.score({k: va.iloc[i][k] for k in MEASURES}, va.iloc[i].ga)[0] for i in range(len(va))])
        self.ref_scores = np.array([self.score({k: R.iloc[i][k] for k in MEASURES}, R.iloc[i].ga)[0] for i in range(len(R))])
        self.threshold = float(np.percentile(self.val_scores, 95)) if len(self.val_scores) >= 5 else 3.0
        self.table = R

    def z(self, k, v, ga):
        c, s = self.fit[k]; v = np.log(v + 1e-3) if k in LOG_MEASURES else v
        return (v - np.polyval(c, ga)) / s

    def expected(self, k, ga):
        c, s = self.fit[k]; mu = np.polyval(c, ga)
        return (np.exp(mu), np.exp(mu - 2 * s), np.exp(mu + 2 * s)) if k in LOG_MEASURES else (mu, mu - 2 * s, mu + 2 * s)

    def score(self, m, ga):
        zs = {k: float(self.z(k, m[k], ga)) for k in self.fit if m.get(k) is not None and not np.isnan(m[k])}
        return (max(abs(v) for v in zs.values()) if zs else np.nan), zs

    def index(self, score):
        """Abnormality index 0-100 = % of normal reference fetuses with a smaller deviation score."""
        return float(100 * (self.ref_scores < score).mean())


# ============================================================================= analysis
def finding_text(k, v, z, lo, hi, unit):
    name = MEASURES[k][0]
    if k == "atrium" and v >= 10:
        sev = "mild" if v < 12 else ("moderate" if v < 15 else "severe")
        if z >= 2:
            return f"{name} {v:.1f} mm (≥ 10 mm, z = {z:+.1f}): suggests {sev} ventriculomegaly"
        return (f"Note: {name} {v:.1f} mm on the automatic 3D estimate (≥ 10 mm) but within the automatic normal range for GA "
                f"(z = {z:+.1f}); verify with the standard atrial measurement")
    if abs(z) < 2:
        return None
    return f"{name} {v:.1f} {unit} is {'above' if z > 0 else 'below'} the normal range for GA ({lo:.1f}–{hi:.1f} {unit}; z = {z:+.1f})"


def analyse(r, ref, ga, teachers=None, h7=None, rel=None, gap_limit=2.0, extra_findings=()):
    """r from measure_array; teachers: {"medsam"/"voxtell": uint8 [8, ...] cropped like r["img"]}; h7: dict(ga_pred, ga_sd, dist, att, pos)."""
    P, pred, coarse = r["P"], r["pred"], r["coarse"]
    r["lab8"] = np.zeros(pred.shape, np.int16)
    for j in range(1, 8):
        r["lab8"][coarse[j] & (r["lab8"] == 0)] = j
    r["entropy"] = -(P * np.log(P + 1e-8)).sum(0) / np.log(P.shape[0]); r["entropy"][~coarse[0]] = 0
    C = np.tensordot(G, P, axes=(1, 0)).clip(0, 1)
    expl = {x: {"confidence": float(C[j][coarse[j]].mean()) if coarse[j].any() else np.nan} for j, x in enumerate(REG)}
    r["disagree"] = np.zeros(pred.shape, np.float32)
    for t, tm in (teachers or {}).items():
        if tm is None or tm.shape[1:] != pred.shape:
            continue
        tb = tm > 127
        for j, x in enumerate(REG):
            den = coarse[j].sum() + tb[j].sum(); expl[x][t] = float(2 * (coarse[j] & tb[j]).sum() / den) if den else np.nan
        r["disagree"] += (tb[1:] != coarse[1:]).any(0) & coarse[0]
    h = h7 or {}; r["heat"] = None
    ga_pred, ga_sd = float(h.get("ga_pred", np.nan)), float(h.get("ga_sd", np.nan))
    if h.get("att") is not None and h.get("pos") is not None:
        pos = np.asarray(h["pos"]) * np.array(pred.shape); a_ = np.asarray(h["att"])[:len(pos)]; acc = np.zeros(8)
        r["heat"] = np.zeros(pred.shape, np.float32)
        for (px, py, pz), w in zip(pos, a_):
            b = tuple(slice(max(0, int(c - 16)), max(0, min(n, int(c + 16)))) for c, n in zip((px, py, pz), pred.shape))
            if any(q.stop <= q.start for q in b):
                continue
            r["heat"][b] += w; acc[1:] += w * coarse[(slice(None),) + b].reshape(8, -1).mean(1)[1:]
        r["heat"][~coarse[0]] = 0; tot = acc[1:].sum() or 1
        for j, x in enumerate(REG):
            expl[x]["att"] = float(acc[j] / tot) if j else np.nan
    m = dict(r["m"]); score, zs = ref.score(m, ga); pct = ref.index(score)
    findings = [t for k in zs for t in [finding_text(k, m[k], zs[k], *ref.expected(k, ga)[1:], MEASURES[k][1])] if t]
    gap_flag = not np.isnan(ga_pred) and abs(ga_pred - ga) > gap_limit
    if gap_flag:
        findings.append(f"Estimated brain age differs from clinical GA by {ga_pred - ga:+.1f} weeks — "
                        f"brain appears {'older' if ga_pred > ga else 'younger'} than dates; check dating / growth")
    findings += list(extra_findings)
    mean_conf = np.nanmean([expl[x]["confidence"] for x in REG[1:]])
    ag = [expl[x].get(t, np.nan) for x in REG[1:] for t in ("medsam", "voxtell")]
    agree = np.nanmean(ag) if np.isfinite(ag).any() else np.nan
    quality = "adequate" if mean_conf >= 0.85 and (np.isnan(agree) or agree >= 0.7) else "limited — review the segmentation images"
    vm = any("suggests" in x and "ventriculomegaly" in x for x in findings)
    atypical = score > ref.threshold or vm or gap_flag
    if atypical:
        conf = "high" if (pct >= 99 or len(findings) >= 2) and quality == "adequate" else "moderate"
        impression = "Atypical findings suggested"
        comment = ("Automated measurements outside the normal range for GA (see findings). Suggest targeted review of the "
                   "images by a fetal neuroradiologist and correlation with ultrasound / clinical history.")
    else:
        conf = "high" if pct < 80 and quality == "adequate" else ("moderate" if quality == "adequate" else "low")
        impression = "Normal-appearing"
        comment = ("Brain size, region volumes and biometry are within the normal range for gestational age on automated analysis. "
                   "Automated analysis does not exclude subtle abnormalities (e.g. migration or signal abnormalities).")
    if quality != "adequate":
        conf = "low"
    dist = h.get("dist")
    import ga_regression as gr
    top = [(int(gr.AGES[o]), float(dist[o])) for o in np.argsort(-np.asarray(dist))[:3]] if dist is not None else []
    return dict(m=m, z=zs, score=score, percentile=pct, impression=impression, confidence=conf, quality=quality, findings=findings,
                key_findings=findings[:3] if findings else ["All automated measurements within the normal range for GA"],
                comment=comment, ga_pred=ga_pred, ga_sd=ga_sd, dist=dist, top=top, region_expl=expl, mean_confidence=float(mean_conf),
                teacher_agreement=float(agree) if not np.isnan(agree) else None)


# ============================================================================= report pages
def flag(z):
    if abs(z) < 2:
        return ""
    return ("↑↑" if z > 3 else "↑") if z > 0 else ("↓↓" if z < -3 else "↓")


def _png(s, name):
    return os.path.join(s["out"], "subjects", s["id"], name)


def page_summary(pdf, s, ref, info):
    fig = plt.figure(figsize=(8.27, 11.69), facecolor="white"); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    y = 0.965
    def T(t, dy=0.022, **k):
        nonlocal y; fs = k.get("fontsize", 9)
        lines = textwrap.wrap(t, int(1000 / fs), subsequent_indent="   ") or [""]
        ax.text(0.06, y, "\n".join(lines), va="top", linespacing=1.35, **k); y -= dy + (len(lines) - 1) * fs * 0.0019
    T("FETAL BRAIN MRI — AUTOMATED ANALYSIS REPORT", 0.03, fontsize=15, weight="bold")
    T(DISCLAIMER, 0.03, fontsize=7.5, color="gray")
    T(f"Subject ID: {s['id']}        Dataset: {s['dataset']}        Sequence: {s.get('sequence', 'T2-weighted')}", 0.026, fontsize=9)
    imp = info["impression"]; colr = {"Normal-appearing": "#2ca02c", "Atypical findings suggested": "#d62728"}.get(imp, "#ff7f0e")
    y0 = y
    T(f"IMPRESSION: {imp}", 0.028, fontsize=13, weight="bold", color=colr)
    T(f"Confidence: {info['confidence']}.   Abnormality index {info['percentile']:.0f}/100 (deviation larger than {info['percentile']:.0f}% of "
      f"normal reference fetuses; flagged above the 95th percentile of normal validation fetuses).", 0.022, fontsize=8.5)
    if info.get("prob_abnormal") is not None:
        T(f"Probability of abnormality (calibrated, cross-validated on {info.get('prob_source', 'external data')}): {100 * info['prob_abnormal']:.0f}%", 0.022, fontsize=8.5, weight="bold")
    T(f"Image / segmentation quality: {info['quality']}", 0.022, fontsize=8.5)
    for line in info["key_findings"][:3]:
        T("• " + line, 0.02, fontsize=8.5)
    ax.add_patch(plt.Rectangle((0.05, y), 0.9, y0 - y + 0.005, color=colr, alpha=0.08, transform=ax.transAxes))
    y -= 0.012
    T("GESTATIONAL AGE", 0.024, fontsize=10.5, weight="bold")
    if np.isnan(info["ga_pred"]):
        T(f"Clinical GA: {s['ga']:.1f} weeks     Estimated brain age: not available", 0.022, fontsize=8.5)
    else:
        T(f"Clinical GA: {s['ga']:.1f} weeks     Estimated brain age: {info['ga_pred']:.1f} ± {info['ga_sd']:.1f} weeks     "
          f"Difference: {info['ga_pred'] - s['ga']:+.1f} weeks ({'within' if abs(info['ga_pred'] - s['ga']) <= 2 else 'OUTSIDE'} ± 2 weeks)", 0.022, fontsize=8.5)
    if info.get("top"):
        T("Most similar age descriptions (vision–language model): " + "; ".join(f"{a} weeks (p={p:.2f})" for a, p in info["top"]), 0.03, fontsize=8, color="gray")
    def table(keys):
        nonlocal y
        for x_, t_ in ((0.06, "Measurement"), (0.47, "Value"), (0.58, "Normal range (GA)"), (0.76, "z"), (0.83, "Percentile")):
            ax.text(x_, y, t_, fontsize=8, weight="bold", va="top")
        y -= 0.02
        for k in keys:
            v = info["m"].get(k)
            if v is None or np.isnan(v) or k not in info["z"]:
                continue
            z = info["z"][k]; mu, lo, hi = ref.expected(k, s["ga"]); unit = MEASURES[k][1]
            c = "#d62728" if abs(z) >= 2 else ("#ff7f0e" if (k == "atrium" and v >= 10) else "black")
            ax.text(0.06, y, MEASURES[k][0], fontsize=8, va="top"); ax.text(0.47, y, f"{v:.1f} {unit}", fontsize=8, va="top", color=c)
            ax.text(0.58, y, f"{lo:.1f} – {hi:.1f}", fontsize=8, va="top"); ax.text(0.76, y, f"{z:+.1f} {flag(z)}", fontsize=8, va="top", color=c)
            ax.text(0.83, y, f"{100 * stats.norm.cdf(z):.0f}", fontsize=8, va="top", color=c); y -= 0.018
        y -= 0.01
    T("BIOMETRY (automatic, 3D)", 0.024, fontsize=10.5, weight="bold"); table(list(BIOMETRY))
    T("BRAIN REGION VOLUMES", 0.024, fontsize=10.5, weight="bold"); table(list(VOLS))
    T("FINDINGS", 0.024, fontsize=10.5, weight="bold")
    for line in (info["findings"] or ["No measurement outside the normal range for gestational age."]):
        T("• " + line, 0.019, fontsize=8.5)
    y -= 0.008
    T("COMMENT", 0.024, fontsize=10.5, weight="bold"); T(info["comment"], 0.03, fontsize=8.5)
    ax.text(0.06, 0.035, f"Normal ranges: {s.get('ref_name', 'CRL-2025 normal reference')} (automatic measurements on normal fetuses, mean ± 2 SD for GA).\n"
            "Automatic biometry approximates, but does not replace, standard 2D caliper measurements.", fontsize=6.5, color="gray", va="top")
    pdf.savefig(fig); fig.savefig(_png(s, "page1_summary.png"), dpi=110); plt.close(fig)


def page_images(pdf, s, r):
    img, lab8, geo, sp = r["img"], r["lab8"], r["geo"], r["sp"]
    bz = np.argwhere(r["coarse"][0]) if r["coarse"][0].any() else np.argwhere(np.ones(img.shape, bool))
    zb = sorted({int(bz[:, 2].min() + q * np.ptp(bz[:, 2])) for q in (0.2, 0.4)} | {geo["axial_level"]} | ({geo["TCD"][3]} if geo.get("TCD") else set()))
    fig, axs = plt.subplots(3, 3, figsize=(8.27, 11.0), facecolor="white"); axs = axs.ravel()
    panels = [("axial", k) for k in zb][:5] + [("coronal", int(bz[:, 1].mean())), ("sagittal", int(bz[:, 0].mean()))]
    for a, (pl, k) in zip(axs, panels):
        I = {"axial": img[:, :, k], "coronal": img[:, k, :], "sagittal": img[k, :, :]}[pl]
        L = {"axial": lab8[:, :, k], "coronal": lab8[:, k, :], "sagittal": lab8[k, :, :]}[pl]
        a.imshow(np.rot90(I), cmap="gray"); a.imshow(np.ma.masked_equal(np.rot90(L), 0), cmap=CM8, vmin=0, vmax=7, alpha=0.45, interpolation="nearest")
        if (L > 0).any():
            a.contour(np.rot90(L > 0), [0.5], colors="white", linewidths=0.4)
        H = I.shape[1]
        if pl == "axial" and k == geo["axial_level"]:
            if geo.get("bBPD"):
                x0, x1, row = geo["bBPD"]; a.plot([x0, x1], [H - 1 - row] * 2, "y-", lw=1.2); a.text(x1, H - 1 - row, " BPD", color="y", fontsize=7)
            if geo.get("bFOD"):
                y0, y1, col = geo["bFOD"]; a.plot([col, col], [H - 1 - y0, H - 1 - y1], "c-", lw=1.2); a.text(col, H - 1 - y1, " FOD", color="c", fontsize=7)
        if pl == "axial" and geo.get("TCD") and k == geo["TCD"][3]:
            x0, x1, row, _ = geo["TCD"]; a.plot([x0, x1], [H - 1 - row] * 2, "m-", lw=1.2); a.text(x1, H - 1 - row, " TCD", color="m", fontsize=7)
        if pl == "axial" and geo.get("atrium") and k == geo["atrium"][2]:
            xa, ya, _, rad = geo["atrium"]; a.add_patch(plt.Circle((xa, H - 1 - ya), rad / sp[0], fill=False, color="r", lw=1.2)); a.text(xa, H - 1 - ya, " atrium", color="r", fontsize=7)
        a.set_title(f"{pl} slice {k}", fontsize=8); a.axis("off")
    for a in axs[len(panels):]:
        a.axis("off")
    h = [plt.Rectangle((0, 0), 1, 1, color=COLORS[j]) for j in range(1, 8)]
    fig.legend(h, [RNAME[x] for x in REG[1:]], loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"{s['id']} — segmented brain regions and automatic measurements", fontsize=11)
    plt.tight_layout(rect=(0, 0.04, 1, 0.97)); pdf.savefig(fig); fig.savefig(_png(s, "page2_images.png"), dpi=110); plt.close(fig)


def page_charts(pdf, s, ref, info):
    fig, axs = plt.subplots(3, 2, figsize=(8.27, 11.0), facecolor="white"); axs = axs.ravel(); gg = np.linspace(20, 38, 60)
    for a, k in zip(axs, CHARTS):
        if k not in ref.fit or k not in info["z"]:
            a.axis("off"); continue
        mu, lo, hi = zip(*[ref.expected(k, g) for g in gg])
        a.fill_between(gg, lo, hi, color="#2ca02c", alpha=0.15, label="normal range (±2 SD)"); a.plot(gg, mu, color="#2ca02c", lw=1)
        v = info["m"][k]; z = info["z"][k]
        a.plot(s["ga"], v, "o", color="#d62728" if abs(z) >= 2 else "#1f77b4", ms=8, label="this fetus")
        if k == "atrium":
            a.axhline(10, color="r", ls="--", lw=0.8, label="10 mm ventriculomegaly cut-off")
        a.set_title(f"{MEASURES[k][0]} (z = {z:+.1f})", fontsize=9); a.set_xlabel("gestational age (weeks)", fontsize=8); a.set_ylabel(MEASURES[k][1], fontsize=8)
        a.ticklabel_format(axis="y", useOffset=False); a.legend(frameon=False, fontsize=6.5); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{s['id']} — growth charts ({s.get('ref_name', 'CRL-2025 normal reference')})", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); pdf.savefig(fig); fig.savefig(_png(s, "page3_charts.png"), dpi=110); plt.close(fig)


def page_explain(pdf, s, r, info):
    import ga_regression as gr
    img = r["img"]; k = r["geo"]["axial_level"]; I = np.rot90(img[:, :, k])
    fig = plt.figure(figsize=(8.27, 11.0), facecolor="white"); gs = fig.add_gridspec(3, 3)
    for c, (M, t, cm) in enumerate(((r["entropy"], "Where is the model unsure?\n(segmentation uncertainty)", "magma"),
                                    (r["disagree"], "Where do the VLM teachers disagree\nwith the model? (MedSAM, VoxTell)", "Reds"),
                                    (r["heat"], "Which regions drove the\nGA estimate? (attention)", "jet"))):
        a = fig.add_subplot(gs[0, c]); a.imshow(I, cmap="gray")
        if M is not None and M.max() > 0:
            mm = np.rot90(M[:, :, k]); a.imshow(np.ma.masked_where((I == 0) | (mm <= 0), mm / M.max()), cmap=cm, alpha=0.6, vmin=0, vmax=1)
        elif M is None or M.max() == 0:
            a.text(0.5, 0.05, "not available", transform=a.transAxes, ha="center", fontsize=7, color="w")
        a.set_title(t, fontsize=8); a.axis("off")
    a = fig.add_subplot(gs[1, :])
    if info.get("dist") is not None:
        a.bar(gr.AGES, info["dist"], color="#C44E52"); a.axvline(s["ga"], color="k", ls="--", lw=1, label="clinical GA")
        a.set_xlabel("age description: 'fetal brain MRI at N weeks of gestation'"); a.set_ylabel("probability"); a.legend(frameon=False, fontsize=8)
        a.set_title(f"How the GA was estimated (vision–language matching): {info['ga_pred']:.1f} ± {info['ga_sd']:.1f} weeks", fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    else:
        a.axis("off")
    a = fig.add_subplot(gs[2, :]); xx = np.arange(7); w = 0.2
    for o, (key, lab_, cc) in enumerate((("confidence", "model confidence", "#DD8452"), ("medsam", "agreement with MedSAM", "#4C72B0"),
                                         ("voxtell", "agreement with VoxTell", "#8172B2"), ("att", "share of GA attention", "#55A868"))):
        vals = [info["region_expl"][x].get(key, np.nan) for x in REG[1:]]
        a.bar(xx + (o - 1.5) * w, vals, w, color=cc, label=lab_)
    a.set_xticks(xx); a.set_xticklabels([RNAME[x] for x in REG[1:]], rotation=20, ha="right", fontsize=8); a.set_ylim(0, 1)
    a.legend(frameon=False, fontsize=7, ncol=4); a.set_title("Evidence per region", fontsize=9); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{s['id']} — explainability", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.97)); pdf.savefig(fig); fig.savefig(_png(s, "page4_explainability.png"), dpi=110); plt.close(fig)


def write_outputs(s, r, info, ref, extra_pages=(), extra_json=None, extra_txt=()):
    """s: dict(id, ga, dataset, out[, sequence]). Writes pdf/, subjects/<id>/ (PNGs, report.txt, report.json), reports/."""
    for d in ("pdf", "reports", os.path.join("subjects", s["id"])):
        os.makedirs(os.path.join(s["out"], d), exist_ok=True)
    with PdfPages(os.path.join(s["out"], "pdf", f"{s['id']}_report.pdf")) as pdf:
        page_summary(pdf, s, ref, info); page_images(pdf, s, r); page_charts(pdf, s, ref, info); page_explain(pdf, s, r, info)
        for f in extra_pages:
            f(pdf)
    m, zs = info["m"], info["z"]
    txt = ["FETAL BRAIN MRI — AUTOMATED ANALYSIS REPORT (research prototype)", f"Subject: {s['id']}   Dataset: {s['dataset']}", "",
           f"IMPRESSION: {info['impression']} (confidence {info['confidence']}; abnormality index {info['percentile']:.0f}/100)"]
    if info.get("prob_abnormal") is not None:
        txt.append(f"Probability of abnormality (calibrated, cross-validated): {100 * info['prob_abnormal']:.0f}%")
    txt += [f"Quality: {info['quality']}", f"GA: clinical {s['ga']:.1f} w, estimated {info['ga_pred']:.1f} ± {info['ga_sd']:.1f} w", "", "Measurements:"]
    for k in zs:
        mu, lo, hi = ref.expected(k, s["ga"])
        txt.append(f"  {MEASURES[k][0]:42s} {m[k]:7.1f} {MEASURES[k][1]:3s}  normal {lo:.1f}-{hi:.1f}  z {zs[k]:+.1f}")
    txt += ["", "Findings:"] + ["  - " + x for x in (info["findings"] or ["none outside the normal range"])] + ["", "Comment: " + info["comment"]]
    txt += list(extra_txt)
    open(_png(s, "report.txt"), "w").write("\n".join(txt) + "\n")
    open(os.path.join(s["out"], "reports", f"{s['id']}_report.txt"), "w").write("\n".join(txt) + "\n")
    js = dict(subject=s["id"], dataset=s["dataset"], clinical_ga=s["ga"], impression=info["impression"], confidence=info["confidence"],
              abnormality_index=info["percentile"], deviation_score=info["score"], threshold=ref.threshold, prob_abnormal=info.get("prob_abnormal"),
              quality=info["quality"], estimated_ga=info["ga_pred"], ga_uncertainty=info["ga_sd"], top_age_prompts=info["top"],
              measurements=m, z_scores=zs, findings=info["findings"], region_explanation=info["region_expl"])
    js.update(extra_json or {})
    json.dump(js, open(_png(s, "report.json"), "w"), indent=2, default=lambda o: float(o) if np.isscalar(o) else str(o))


def summary_row(s, info):
    return dict(subject=s["id"], ga=s["ga"], ga_pred=info["ga_pred"], ga_sd=info["ga_sd"], impression=info["impression"],
                confidence=info["confidence"], score=info["score"], abnormality_index=info["percentile"], quality=info["quality"],
                n_findings=len(info["findings"]), **{k: info["m"].get(k, np.nan) for k in MEASURES},
                **{f"z_{k}": info["z"].get(k, np.nan) for k in MEASURES},
                **{f"conf_{x}": info["region_expl"][x]["confidence"] for x in REG},
                **{f"med_{x}": info["region_expl"][x].get("medsam", np.nan) for x in REG},
                **{f"vox_{x}": info["region_expl"][x].get("voxtell", np.nan) for x in REG},
                **{f"att_{x}": info["region_expl"][x].get("att", np.nan) for x in REG})


def cohort_figures(S, ref, fd, title, dice_prefix="dice_"):
    """Explainability validity + growth charts of a whole cohort."""
    os.makedirs(fd, exist_ok=True); val = []
    have_dice = all(f"{dice_prefix}{x}" in S for x in REG[1:])
    if have_dice:
        cs = np.concatenate([S[f"conf_{x}"] for x in REG[1:]]); ds = np.concatenate([S[f"{dice_prefix}{x}"] for x in REG[1:]]); ok = ~(np.isnan(cs) | np.isnan(ds))
        if ok.sum() >= 5:
            rho, p = stats.spearmanr(cs[ok], ds[ok]); val.append(dict(check="model confidence vs Dice (reference labels)", value=rho, p=p, n=int(ok.sum())))
    e = (S.ga_pred - S.ga).abs(); ok = ~(e.isna() | S.ga_sd.isna())
    if ok.sum() >= 5:
        rho, p = stats.spearmanr(S.ga_sd[ok], e[ok]); val.append(dict(check="GA uncertainty vs |GA error|", value=rho, p=p, n=int(ok.sum())))
    fig, ax = plt.subplots(2, 2, figsize=(12, 9), facecolor="white"); ax = ax.ravel()
    if have_dice:
        for j, x in enumerate(REG[1:]):
            ax[0].scatter(S[f"conf_{x}"], S[f"{dice_prefix}{x}"], s=12, color=COLORS[j + 1], label=RNAME[x])
        ax[0].set_xlabel("model confidence"); ax[0].set_ylabel("Dice vs reference labels"); ax[0].legend(frameon=False, fontsize=6)
        ax[0].set_title("Uncertainty is informative: confidence vs accuracy", fontsize=10)
    else:
        ax[0].axis("off")
    ax[1].scatter(S.ga_sd, (S.ga_pred - S.ga).abs(), s=14, color="#C44E52"); ax[1].set_xlabel("language-guided GA uncertainty (weeks)")
    ax[1].set_ylabel("|GA error| (weeks)"); ax[1].set_title("GA uncertainty vs error", fontsize=10)
    grp = pd.cut(S.ga, sc.GA_BINS, labels=sc.GA_LABELS); M = np.array([[S.loc[grp == g, f"att_{x}"].mean() for x in REG[1:]] for g in sc.GA_LABELS])
    im = ax[2].imshow(np.nan_to_num(M), cmap="viridis", aspect="auto"); ax[2].set_yticks(range(4)); ax[2].set_yticklabels([f"GA {g}" for g in sc.GA_LABELS])
    ax[2].set_xticks(range(7)); ax[2].set_xticklabels([RNAME[x] for x in REG[1:]], rotation=30, ha="right", fontsize=8); plt.colorbar(im, ax=ax[2], label="share of GA attention")
    ax[2].set_title("Which regions drive the GA estimate at each age", fontsize=10)
    xx = np.arange(7); w = 0.38
    ax[3].bar(xx - w / 2, [S[f"med_{x}"].mean() for x in REG[1:]], w, color="#4C72B0", label="vs MedSAM")
    ax[3].bar(xx + w / 2, [S[f"vox_{x}"].mean() for x in REG[1:]], w, color="#8172B2", label="vs VoxTell")
    ax[3].set_xticks(xx); ax[3].set_xticklabels([RNAME[x] for x in REG[1:]], rotation=30, ha="right", fontsize=8); ax[3].set_ylim(0, 1); ax[3].legend(frameon=False, fontsize=8)
    ax[3].set_ylabel("Dice"); ax[3].set_title("Agreement of the model with its VLM teachers", fontsize=10)
    for a in (ax[0], ax[1], ax[3]):
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=11); plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fd, f"fig_explainability.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(14, 8), facecolor="white"); gg = np.linspace(20, 38, 60)
    col = S["group"].map({"neurotypical": "#1f77b4", "pathological": "#d62728"}) if "group" in S else None
    for a, k in zip(axs.ravel(), CHARTS):
        if k not in ref.fit:
            a.axis("off"); continue
        mu, lo, hi = zip(*[ref.expected(k, g) for g in gg]); a.fill_between(gg, lo, hi, color="#2ca02c", alpha=0.15); a.plot(gg, mu, color="#2ca02c")
        c = col if col is not None else ["#d62728" if abs(z) >= 2 else "#1f77b4" for z in S[f"z_{k}"]]
        a.scatter(S.ga, S[k], s=12, color=c)
        a.set_title(MEASURES[k][0], fontsize=9); a.set_xlabel("GA (weeks)", fontsize=8); a.set_ylabel(MEASURES[k][1], fontsize=8); a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title + (" — blue neurotypical, red pathological" if col is not None else " — red = outside ±2 SD"), fontsize=11); plt.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(fd, f"fig_growth_charts_cohort.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(val)
