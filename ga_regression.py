"""
ga_regression.py — gestational-age (GA) estimation heads on the FROZEN C4 student (segmentation stays unchanged)
================================================================================================================
Step 1 (once, cached): for every CRL scan the frozen student gives
    * pooled deep features  : Swin encoder stage 4 (384-d) + stage 5 (768-d), averaged over brain patches
    * spatial tokens        : stage-5 tokens (768-d, one per 32^3 voxel block) with their 3D positions
    * structure volumes     : log volume (mL) of the 32 predicted structures + total brain volume
Step 2: 7 GA regression heads trained on CRL train, model selection / early stopping on CRL val, tested on CRL test:
    H1 Ridge              linear, L2           (pooled + volumes)
    H2 SVR                RBF kernel           (pooled + volumes)
    H3 GradBoost          gradient boosting    (volumes + 20 PCA components of pooled features)
    H4 MLP                2 hidden layers      (pooled + volumes)
    H5 AttnMIL            gated attention pooling over spatial tokens + volumes (attention-guided)
    H6 Transformer        2-layer transformer over spatial tokens with a CLS token + volumes
    H7 LangGuided (VLM)   attention-pooled tokens projected into the BiomedCLIP text space and matched with
                          age prompts "fetal brain MRI at N weeks of gestation" (N = 20..38); GA = expected age
                          of the softmax over prompts (+ uncertainty = SD of that distribution)
    Deep heads (H4-H7): 5 seeds, ensemble mean. The best head on validation is also trained on the C0
    (no-teacher) student's features -> does distillation help GA?
Metrics: MAE (weeks, days), RMSE, median AE, max AE, R^2, Pearson r, Spearman rho, Lin's CCC, bias, Bland-Altman
limits of agreement, % within +/-1 and +/-2 weeks; bootstrap 95% CI (MAE, r); MAE per GA group.
Statistics: Friedman across heads (|error|), paired Wilcoxon best head vs every other (Holm), rank-biserial r.
Outputs: results_ga/  (tables, per-scan predictions) and results_ga/article_figures/ (PNG 300 dpi + PDF)
Run (base env):  python ga_regression.py            (extract features + all heads)
                 python ga_regression.py --heads    (re-run heads only, features cached)
"""
import os, sys, json, time, pickle
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kd_common as kc
import seg_common as sc
from seg_common import N_CLASSES, CLASS_NAMES, describe, holm, paired_test, predict_volume

SEG = kc.SEG
GA_ROOT = os.environ.get("GA_RESULTS", os.path.join(SEG, "results_ga"))
if "--quick" in sys.argv:
    GA_ROOT = "/tmp/ga_quick"
FIG = os.path.join(GA_ROOT, "article_figures"); os.makedirs(FIG, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
STUDENT = os.environ.get("GA_STUDENT", "SwinUNETR3D")
MAIN_RUN = os.environ.get("GA_MAIN_RUN", os.path.join(kc.KD_ROOT, f"{STUDENT}_C4_seed42"))
AGES = np.arange(20, 39, dtype=np.float32)                      # age prompts for the language-guided head
SEEDS = [0, 1, 2, 3, 4]
GA_BINS, GA_LABELS = sc.GA_BINS, sc.GA_LABELS
HEADS = ["Ridge", "SVR", "GradBoost", "MLP", "AttnMIL", "Transformer", "LangGuided"]
HEAD_DESC = {"Ridge": "H1 Ridge", "SVR": "H2 SVR (RBF)", "GradBoost": "H3 Gradient boosting", "MLP": "H4 MLP",
             "AttnMIL": "H5 Attention (gated MIL)", "Transformer": "H6 Transformer",
             "LangGuided": "H7 Language-guided (VLM)"}
SHORT = {"Ridge": "H1\nRidge", "SVR": "H2\nSVR", "GradBoost": "H3\nGrad. boost", "MLP": "H4\nMLP",
         "AttnMIL": "H5\nAttention", "Transformer": "H6\nTransformer", "LangGuided": "H7\nLanguage (VLM)"}
COL = dict(zip(HEADS, ["#8c8c8c", "#64B5CD", "#55A868", "#4C72B0", "#DD8452", "#8172B2", "#C44E52"]))


# ============================================================================= step 1: features
@torch.no_grad()
def encoder_features(model, img, roi=96):
    """Swin encoder on 96^3 patches covering the brain: pooled stage-4/5 features + stage-5 tokens with positions."""
    x = img[None].to(DEVICE).float()                                           # [1, 1, X, Y, Z]
    pad = [max(0, roi - s) for s in x.shape[2:]]
    x = F.pad(x, (0, pad[2], 0, pad[1], 0, pad[0]))
    starts = [sorted({*range(0, max(1, s - roi + 1), roi), max(0, s - roi)}) for s in x.shape[2:]]
    p4, p5, w, toks, pos = [], [], [], [], []
    cand = [(sx, sy, sz) for sx in starts[0] for sy in starts[1] for sz in starts[2]]
    fr = [float((x[:, :, a:a + roi, b:b + roi, c:c + roi] != 0).float().mean()) for a, b, c in cand]
    thr = min(0.1, max(fr))                                          # keep brain patches (at least the fullest one)
    for (sx, sy, sz), frac in zip(cand, fr):
        if True:
            if True:
                p = x[:, :, sx:sx + roi, sy:sy + roi, sz:sz + roi]
                if frac < thr:
                    continue
                with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                    hs = model.swinViT(p, model.normalize)
                h4, h5 = hs[3].float(), hs[4].float()                           # [1,384,6,6,6], [1,768,3,3,3]
                p4.append(h4.mean((2, 3, 4))[0]); p5.append(h5.mean((2, 3, 4))[0]); w.append(frac)
                g = h5.shape[2:]
                t = h5[0].flatten(1).T                                           # [27, 768]
                ii, jj, kk = torch.meshgrid(*[torch.arange(n) for n in g], indexing="ij")
                c = torch.stack([sx + (ii.flatten() + 0.5) * roi / g[0], sy + (jj.flatten() + 0.5) * roi / g[1],
                                 sz + (kk.flatten() + 0.5) * roi / g[2]], 1)
                toks.append(t.half().cpu()); pos.append(c.float())
    w = torch.tensor(w, device=DEVICE)[:, None]; w = w / w.sum()
    pooled = torch.cat([(torch.stack(p4) * w).sum(0), (torch.stack(p5) * w).sum(0)]).cpu().numpy()
    return pooled, torch.cat(toks).numpy(), torch.cat(pos).numpy()


def extract(run_dir, tag):
    out = os.path.join(GA_ROOT, f"features_{tag}.pkl")
    if os.path.exists(out):
        return pickle.load(open(out, "rb"))
    import monai.transforms as mt
    cfg = kc.baseline_cfg(STUDENT)
    model = kc.build_student(STUDENT).to(DEVICE)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pt"), map_location=DEVICE)); model.eval()
    if not hasattr(model, "swinViT"):
        raise SystemExit("ga_regression.py expects a SwinUNETR student (needs model.swinViT)")
    tf = mt.Compose(sc.base_transforms(True))
    rows = sc.read_split(); data = {}
    print(f"extracting features with {run_dir}")
    for split in ("train", "val", "test"):
        for f in rows[split]:
            t0 = time.time()
            d = tf(f); img = d["image"]
            sp = tuple(float(s) for s in img.pixdim[:3]) if hasattr(img, "pixdim") else (0.8, 0.8, 0.8)
            pred = predict_volume(model, img, cfg, DEVICE)
            vml = np.array([(pred == c).sum() for c in range(1, N_CLASSES)], float) * np.prod(sp) / 1000
            vols = np.log(np.concatenate([vml, [vml.sum()]]) + 1e-3)
            pooled, toks, pos = encoder_features(model, img)
            data[f["scan"]] = dict(split=split, ga=f["ga"], subject=f["subject"], pooled=pooled, vols=vols,
                                   tokens=toks, pos=pos / np.array(img.shape[1:], np.float32), shape=img.shape[1:])
            print(f"  [{split}] {f['scan']:10s} GA {f['ga']:5.2f}  tokens {len(toks)}  ({time.time() - t0:.1f} s)",
                  flush=True)
    os.makedirs(GA_ROOT, exist_ok=True); pickle.dump(data, open(out, "wb"))
    del model; torch.cuda.empty_cache()
    return data


def age_anchors():
    p = os.path.join(GA_ROOT, "age_anchors.npy")
    if os.path.exists(p):
        return np.load(p)
    try:
        import open_clip
        hub = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        m, _ = open_clip.create_model_from_pretrained(hub); tok = open_clip.get_tokenizer(hub); m = m.to(DEVICE).eval()
        tpl = ["fetal brain MRI at {} weeks of gestation.", "T2-weighted MRI of a fetal brain at {} gestational weeks.",
               "a {}-week fetal brain."]
        with torch.no_grad():
            A = [F.normalize(F.normalize(m.encode_text(tok([t.format(int(a)) for t in tpl]).to(DEVICE)).float(), dim=-1)
                             .mean(0), dim=0).cpu().numpy() for a in AGES]
        A = np.stack(A)
    except Exception as e:                       # offline fallback: smooth random anchors (head still trains)
        print("WARNING: BiomedCLIP not available for age prompts:", e)
        rng = np.random.default_rng(0); A = np.cumsum(rng.normal(size=(len(AGES), 512)), 0); A /= np.linalg.norm(A, axis=1, keepdims=True)
    np.save(p, A.astype(np.float32))
    return A.astype(np.float32)


# ============================================================================= metrics
def metrics(y, p):
    e = p - y; ae = np.abs(e)
    lo, hi = sc.bootstrap_ci(ae)
    rng = np.random.default_rng(0); rb = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y)); rb.append(np.corrcoef(y[i], p[i])[0, 1])
    sy, sp = y.std(), p.std()
    ccc = 2 * np.cov(y, p, bias=True)[0, 1] / (sy ** 2 + sp ** 2 + (y.mean() - p.mean()) ** 2)
    return dict(n=len(y), MAE_weeks=ae.mean(), MAE_ci_low=lo, MAE_ci_high=hi, MAE_days=ae.mean() * 7,
                RMSE=np.sqrt((e ** 2).mean()), MedAE=np.median(ae), MaxAE=ae.max(),
                R2=1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), Pearson_r=stats.pearsonr(y, p)[0],
                r_ci_low=np.percentile(rb, 2.5), r_ci_high=np.percentile(rb, 97.5), Spearman_rho=stats.spearmanr(y, p)[0],
                CCC=ccc, bias=e.mean(), LoA_low=e.mean() - 1.96 * e.std(ddof=1), LoA_high=e.mean() + 1.96 * e.std(ddof=1),
                within_1wk_pct=100 * (ae <= 1).mean(), within_2wk_pct=100 * (ae <= 2).mean())


# ============================================================================= heads
def arrays(data, split, kind):
    keys = [k for k, v in data.items() if v["split"] == split]
    y = np.array([data[k]["ga"] for k in keys], np.float32)
    if kind == "vec":
        X = np.stack([np.concatenate([data[k]["pooled"], data[k]["vols"]]) for k in keys]).astype(np.float32)
        return keys, X, y
    return keys, [data[k] for k in keys], y


def eval_splits(data):
    return [sp for sp in ("val", "test", "feta") if any(v["split"] == sp for v in data.values())]


def sklearn_head(name, data):
    from sklearn.linear_model import Ridge
    from sklearn.svm import SVR
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    ktr, Xtr, ytr = arrays(data, "train", "vec")
    ev = {sp: arrays(data, sp, "vec") for sp in eval_splits(data)}
    sc_ = StandardScaler().fit(Xtr)
    nv = N_CLASSES                                                          # volume columns at the end
    f = lambda X: sc_.transform(X)
    if name == "GradBoost":
        pca = PCA(n_components=min(20, len(Xtr) - 1), random_state=0).fit(sc_.transform(Xtr)[:, :-nv])
        f = lambda X: np.concatenate([pca.transform(sc_.transform(X)[:, :-nv]), sc_.transform(X)[:, -nv:]], 1)
        grid = [dict(n_estimators=n, max_depth=d, learning_rate=0.05, subsample=0.8, random_state=0)
                for n in (200, 400) for d in (2, 3)]
        make = lambda g: GradientBoostingRegressor(**g)
    elif name == "Ridge":
        grid = [dict(alpha=a) for a in np.logspace(-2, 4, 25)]; make = lambda g: Ridge(**g)
    else:
        grid = [dict(C=c, epsilon=e, gamma="scale") for c in (1, 3, 10, 30, 100) for e in (0.1, 0.3)]; make = lambda g: SVR(**g)
    Ftr, Fva, yva = f(Xtr), f(ev["val"][1]), ev["val"][2]
    best = min(grid, key=lambda g: np.abs(make(g).fit(Ftr, ytr).predict(Fva) - yva).mean())
    m = make(best).fit(Ftr, ytr)
    return {sp: (k, y, m.predict(f(X))) for sp, (k, X, y) in ev.items()}, dict(best)


class MLPHead(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, b):
        return self.net(b["vec"])[:, 0]


class TokenEncoder(nn.Module):
    """Shared token embedding: 768-d token + 3D position -> 128-d."""
    def __init__(self, dt, d=128):
        super().__init__()
        self.t = nn.Linear(dt, d); self.p = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d)); self.n = nn.LayerNorm(d)

    def forward(self, tok, pos):
        return self.n(self.t(tok) + self.p(pos))


class AttnMILHead(nn.Module):
    """Gated attention pooling (Ilse et al., 2018) over spatial tokens; attention = which brain regions drive GA."""
    def __init__(self, dt, dv, d=128):
        super().__init__()
        self.enc = TokenEncoder(dt, d)
        self.V, self.U, self.w = nn.Linear(d, 64), nn.Linear(d, 64), nn.Linear(64, 1)
        self.vol = nn.Sequential(nn.Linear(dv, 32), nn.GELU())
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(d + 32, 64), nn.GELU(), nn.Linear(64, 1))
        self.last_attention = None

    def pool(self, b):
        h = self.enc(b["tok"], b["pos"])
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h)))[..., 0].masked_fill(~b["mask"], -1e4)
        a = torch.softmax(a, 1); self.last_attention = a
        return (a[..., None] * h).sum(1)

    def forward(self, b):
        return self.out(torch.cat([self.pool(b), self.vol(b["vol"])], 1))[:, 0]


class TransformerHead(nn.Module):
    def __init__(self, dt, dv, d=128):
        super().__init__()
        self.enc = TokenEncoder(dt, d); self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True), 2)
        self.vol = nn.Sequential(nn.Linear(dv, 32), nn.GELU())
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(d + 32, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, b):
        h = self.enc(b["tok"], b["pos"]); B = h.shape[0]
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=h.device), b["mask"]], 1)
        z = self.tf(h, src_key_padding_mask=~m)[:, 0]
        return self.out(torch.cat([z, self.vol(b["vol"])], 1))[:, 0]


class LangGuidedHead(AttnMILHead):
    """Image embedding in the BiomedCLIP text space vs age prompts; GA = expectation over the age distribution."""
    def __init__(self, dt, dv, anchors, d=128):
        super().__init__(dt, dv, d)
        self.register_buffer("A", torch.tensor(anchors)); self.register_buffer("ages", torch.tensor(AGES))
        self.dA = nn.Parameter(torch.zeros_like(self.A))                     # small learnable shift of the prompts
        self.proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(d + 32, anchors.shape[1]))
        self.scale = nn.Parameter(torch.tensor(10.0))

    def dist(self, b):
        z = F.normalize(self.proj(torch.cat([self.pool(b), self.vol(b["vol"])], 1)), dim=-1)
        return torch.softmax(self.scale * z @ F.normalize(self.A + self.dA, dim=-1).T, 1)

    def forward(self, b):
        return (self.dist(b) * self.ages).sum(1)


def batchify(items, stats_):
    mt, st, mv, sv, mp, sp_ = stats_
    L = max(len(it["tokens"]) for it in items); B = len(items); dt = items[0]["tokens"].shape[1]
    tok = np.zeros((B, L, dt), np.float32); pos = np.zeros((B, L, 3), np.float32); mask = np.zeros((B, L), bool)
    for i, it in enumerate(items):
        n = len(it["tokens"]); tok[i, :n] = (it["tokens"].astype(np.float32) - mt) / st; pos[i, :n] = it["pos"]; mask[i, :n] = True
    vol = np.stack([(it["vols"] - mv) / sv for it in items]).astype(np.float32)
    vec = np.stack([(np.concatenate([it["pooled"], it["vols"]]) - mp) / sp_ for it in items]).astype(np.float32)
    T = lambda a: torch.tensor(a, device=DEVICE)
    return dict(tok=T(tok), pos=T(pos), mask=T(mask), vol=T(vol), vec=T(vec))


def deep_head(name, data, anchors, seeds=SEEDS, max_epochs=1500, patience=150, save_path=None):
    ktr, Itr, ytr = arrays(data, "train", "items")
    ev = {sp: arrays(data, sp, "items") for sp in eval_splits(data)}
    kva, Iva, yva = ev["val"]
    allt = np.concatenate([it["tokens"].astype(np.float32) for it in Itr])
    vecs = np.stack([np.concatenate([it["pooled"], it["vols"]]) for it in Itr]); vols = np.stack([it["vols"] for it in Itr])
    st_ = (allt.mean(0), allt.std(0) + 1e-6, vols.mean(0), vols.std(0) + 1e-6, vecs.mean(0), vecs.std(0) + 1e-6)
    btr = batchify(Itr, st_); bev = {sp: batchify(I, st_) for sp, (_, I, _) in ev.items()}; bva = bev["val"]
    Ytr = torch.tensor(ytr, device=DEVICE)
    dt, dv, dvec = Itr[0]["tokens"].shape[1], len(Itr[0]["vols"]), vecs.shape[1]
    preds = {sp: [] for sp in ev}; extra = {f"{sp}_sd": [] for sp in ev}; extra["attention"] = []
    extra.update({f"{sp}_dist": [] for sp in ev}); extra.update({f"{sp}_att": [] for sp in ev})
    states = []
    for s in seeds:
        torch.manual_seed(s)
        m = {"MLP": lambda: MLPHead(dvec), "AttnMIL": lambda: AttnMILHead(dt, dv), "Transformer": lambda: TransformerHead(dt, dv),
             "LangGuided": lambda: LangGuidedHead(dt, dv, anchors)}[name]().to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        best, bad, state = 1e9, 0, None
        for ep in range(max_epochs):
            m.train()
            if name == "LangGuided":
                p = m.dist(btr); ga = (p * m.ages).sum(1)
                tgt = torch.softmax(-((m.ages[None] - Ytr[:, None]) ** 2) / 2.0, 1)       # soft age label (SD 1 week)
                loss = F.l1_loss(ga, Ytr) + 0.1 * F.kl_div(torch.log(p + 1e-8), tgt, reduction="batchmean")
            else:
                out = m(btr); loss = F.l1_loss(out if name == "LangGuided" else out * 5 + 29, Ytr)
            opt.zero_grad(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                pv = m(bva); pv = pv if name == "LangGuided" else pv * 5 + 29
                mae = float((pv - torch.tensor(yva, device=DEVICE)).abs().mean())
            if mae < best - 1e-4:
                best, bad, state = mae, 0, {k: v.clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(state); m.eval(); states.append({k: v.cpu() for k, v in state.items()})
        with torch.no_grad():
            for sp, b in bev.items():
                p = m(b); preds[sp].append((p if name == "LangGuided" else p * 5 + 29).cpu().numpy())
                if name == "LangGuided":
                    d = m.dist(b); mu = (d * m.ages).sum(1, keepdim=True)
                    extra[f"{sp}_sd"].append(torch.sqrt((d * (m.ages - mu) ** 2).sum(1)).cpu().numpy())
                    extra[f"{sp}_dist"].append(d.cpu().numpy())
                if name in ("AttnMIL", "LangGuided"):
                    extra[f"{sp}_att"].append(m.last_attention.cpu().numpy())
            if name in ("AttnMIL", "LangGuided") and "test" in bev:
                m(bev["test"]); extra["attention"].append(m.last_attention.cpu().numpy())
        print(f"    {name} seed {s}: best val MAE {best:.3f} weeks", flush=True)
    if save_path:                                                                  # reusable trained head (web platform)
        torch.save(dict(name=name, states=states, stats=st_, dt=dt, dv=dv, dvec=dvec, anchors=np.asarray(anchors)), save_path)
    res = {sp: (ev[sp][0], ev[sp][2], np.mean(preds[sp], 0)) for sp in ev}
    for sp in ev:
        for kind in ("sd", "dist", "att"):
            if extra[f"{sp}_{kind}"]:
                res[f"{sp}_{kind}"] = np.mean(extra[f"{sp}_{kind}"], 0)
    if extra["attention"]:
        res["attention"] = np.mean(extra["attention"], 0)
    return res, dict(seeds=len(seeds), lr=1e-3, weight_decay=1e-2, patience=patience)


def load_lang_head(path):
    """Load a saved language-guided head ensemble -> function(item) -> dict(ga_pred, ga_sd, dist, att)."""
    ck = torch.load(path, map_location=DEVICE, weights_only=False); ms = []
    for st in ck["states"]:
        m = LangGuidedHead(ck["dt"], ck["dv"], ck["anchors"]).to(DEVICE); m.load_state_dict(st); m.eval(); ms.append(m)
    @torch.no_grad()
    def predict(item):
        b = batchify([item], ck["stats"]); D, A = [], []
        for m in ms:
            D.append(m.dist(b)[0].cpu().numpy()); m(b); A.append(m.last_attention[0].cpu().numpy())
        d = np.mean(D, 0); mu = float(d @ AGES)
        return dict(ga_pred=mu, ga_sd=float(np.sqrt((d * (AGES - mu) ** 2).sum())), dist=d, att=np.mean(A, 0), pos=item["pos"])
    return predict


# ============================================================================= run + report
def run_heads(data, anchors, heads, tag):
    R, cfgs = {}, {}
    for h in heads:
        print(f"== {HEAD_DESC[h]} ({tag})", flush=True)
        R[h], cfgs[h] = (sklearn_head(h, data) if h in ("Ridge", "SVR", "GradBoost") else deep_head(h, data, anchors))
    json.dump({h: {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in c.items()} for h, c in cfgs.items()},
              open(os.path.join(GA_ROOT, f"head_settings_{tag}.json"), "w"), indent=2, default=str)
    return R


def stars(p):
    return "" if p is None or np.isnan(p) else "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight"); fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight"); plt.close(fig)


def report(R, data, best, R0=None):
    for split in ("val", "test"):
        rows, pred_rows = [], {}
        for h, r in R.items():
            k, y, p = r[split]; rows.append(dict(head=HEAD_DESC[h], features="C4 student", **metrics(y, p)))
            pred_rows["scan"] = k; pred_rows["subject"] = [data[x]["subject"] for x in k]; pred_rows["ga_true"] = y
            pred_rows[f"pred_{h}"] = p; pred_rows[f"err_{h}"] = p - y
            if split == "test" and "test_sd" in r:
                pred_rows[f"sd_{h}"] = r["test_sd"]
        if R0 is not None:
            k, y, p = R0[best][split]; rows.append(dict(head=HEAD_DESC[best], features="C0 student (no teacher)", **metrics(y, p)))
            pred_rows[f"pred_{best}_C0"] = p
        T = pd.DataFrame(rows); T.to_csv(os.path.join(GA_ROOT, f"ga_metrics_{split}.csv"), index=False)
        P = pd.DataFrame(pred_rows); P.to_csv(os.path.join(GA_ROOT, f"ga_predictions_{split}.csv"), index=False)
        print(f"\n[{split}] GA estimation\n" + T[["head", "features", "MAE_weeks", "RMSE", "R2", "Pearson_r", "CCC", "bias",
                                                  "within_1wk_pct"]].round(3).to_string(index=False))
        # statistics on absolute errors
        AE = pd.DataFrame({h: np.abs(P[f"err_{h}"]) for h in R})
        st = []
        if len(R) >= 3:
            chi, p = stats.friedmanchisquare(*[AE[h] for h in R])
            st.append(dict(test="Friedman (|error|, all heads)", a="", b="", statistic=chi, p=p, n=len(AE)))
        pw = [dict(test="Wilcoxon (|error|)", a=best, b=h, statistic=np.nan, **paired_test(AE[best], AE[h])) for h in R if h != best]
        if R0 is not None:
            pw.append(dict(test="Wilcoxon (|error|)", a=f"{best} C4", b=f"{best} C0", statistic=np.nan,
                           **paired_test(AE[best], np.abs(P[f"pred_{best}_C0"] - P.ga_true))))
        if pw:
            adj = holm([x["p"] if not np.isnan(x["p"]) else 1 for x in pw])
            for x, q in zip(pw, adj):
                x["p_holm"] = q
        pd.DataFrame(st + pw).to_csv(os.path.join(GA_ROOT, f"ga_stats_{split}.csv"), index=False)
        # GA groups
        g = []
        for h in R:
            for lab, d in P.groupby(pd.cut(P.ga_true, GA_BINS, labels=GA_LABELS), observed=True):
                de = describe(np.abs(d[f"err_{h}"])); g.append(dict(head=HEAD_DESC[h], ga_group=lab, n=de["n"], MAE=de["mean"],
                                                                     MAE_sd=de["sd"], ci_low=de["ci_low"], ci_high=de["ci_high"]))
        pd.DataFrame(g).to_csv(os.path.join(GA_ROOT, f"ga_by_group_{split}.csv"), index=False)
        figures(R, P, T, pd.DataFrame(pw), best, split, R0)


def figures(R, P, T, PW, best, split, R0):
    hs = list(R)
    # 1. MAE bars
    t = T[T.features == "C4 student"].set_index("head")
    fig, ax = plt.subplots(figsize=(9, 4), facecolor="white")
    y = [t.loc[HEAD_DESC[h], "MAE_weeks"] for h in hs]
    lo = [t.loc[HEAD_DESC[h], "MAE_ci_low"] for h in hs]; hi = [t.loc[HEAD_DESC[h], "MAE_ci_high"] for h in hs]
    ax.bar(range(len(hs)), y, color=[COL[h] for h in hs], width=0.65)
    ax.errorbar(range(len(hs)), y, yerr=[np.array(y) - lo, np.array(hi) - y], fmt="none", ecolor="black", capsize=4)
    if len(PW):
        for i, h in enumerate(hs):
            r = PW[(PW.a == best) & (PW.b == h)]
            if len(r):
                ax.text(i, hi[i] + 0.02, stars(r.p_holm.iloc[0]), ha="center", fontsize=10)
    ax.set_xticks(range(len(hs))); ax.set_xticklabels([SHORT[h] for h in hs], fontsize=8.5)
    ax.set_ylabel("MAE (weeks)"); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"GA estimation heads — {split} (95% CI; * Holm-corrected Wilcoxon vs best: {HEAD_DESC[best]})", fontsize=9)
    save(fig, f"fig_ga1_mae_heads_{split}")
    # 2. scatter grid
    n = len(hs); c = 4; r_ = int(np.ceil(n / c))
    fig, ax = plt.subplots(r_, c, figsize=(3.3 * c, 3.2 * r_), facecolor="white"); ax = np.atleast_2d(ax)
    for i, h in enumerate(hs):
        a = ax[i // c, i % c]; a.scatter(P.ga_true, P[f"pred_{h}"], s=14, color=COL[h])
        a.plot([19, 39], [19, 39], "k--", lw=0.8); a.set_xlim(19, 39); a.set_ylim(19, 39)
        m = T.set_index("head").loc[HEAD_DESC[h]]; m = m[m.features == "C4 student"] if isinstance(m, pd.DataFrame) else m
        a.set_title(f"{HEAD_DESC[h]}\nMAE {float(np.ravel(m.MAE_weeks)[0]):.2f} w, r {float(np.ravel(m.Pearson_r)[0]):.3f}", fontsize=8)
        a.set_xlabel("true GA (weeks)", fontsize=8); a.set_ylabel("predicted GA", fontsize=8)
    for j in range(n, r_ * c):
        ax[j // c, j % c].axis("off")
    plt.tight_layout(); save(fig, f"fig_ga2_scatter_{split}")
    # 3. Bland-Altman (best)
    e = P[f"pred_{best}"] - P.ga_true; mean = (P[f"pred_{best}"] + P.ga_true) / 2
    fig, ax = plt.subplots(figsize=(5.5, 4), facecolor="white")
    ax.scatter(mean, e, s=16, color=COL[best])
    for v, ls in ((e.mean(), "-"), (e.mean() + 1.96 * e.std(ddof=1), "--"), (e.mean() - 1.96 * e.std(ddof=1), "--")):
        ax.axhline(v, color="black", ls=ls, lw=1); ax.text(mean.max(), v, f" {v:+.2f}", va="center", fontsize=8)
    ax.set_xlabel("mean of true and predicted GA (weeks)"); ax.set_ylabel("predicted − true (weeks)")
    ax.spines[["top", "right"]].set_visible(False); ax.set_title(f"Bland–Altman — {HEAD_DESC[best]}, {split}", fontsize=10)
    save(fig, f"fig_ga3_bland_altman_{split}")
    # 4. error by GA group
    groups = pd.cut(P.ga_true, GA_BINS, labels=GA_LABELS)
    fig, ax = plt.subplots(figsize=(9, 4), facecolor="white"); w = 0.8 / len(hs)
    for i, h in enumerate(hs):
        for j, g in enumerate(GA_LABELS):
            v = np.abs(P.loc[groups == g, f"err_{h}"])
            if len(v):
                ax.bar(j + (i - len(hs) / 2 + 0.5) * w, v.mean(), w, color=COL[h], label=HEAD_DESC[h] if j == 0 else None)
    ax.set_xticks(range(len(GA_LABELS))); ax.set_xticklabels([f"GA {g}" for g in GA_LABELS])
    ax.set_ylabel("MAE (weeks)"); ax.legend(frameon=False, fontsize=7, ncol=2); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(f"GA error by age group — {split}", fontsize=10)
    save(fig, f"fig_ga4_error_by_group_{split}")
    # 5. C0 vs C4
    if R0 is not None:
        a0 = np.abs(P[f"pred_{best}_C0"] - P.ga_true); a4 = np.abs(P[f"err_{best}"])
        fig, ax = plt.subplots(figsize=(4, 4), facecolor="white")
        ax.boxplot([a0, a4], widths=0.5); ax.set_xticks([1, 2]); ax.set_xticklabels(["C0 student\n(no teacher)", "C4 student\n(dual teacher)"])
        r = PW[PW.b == f"{best} C0"]
        ax.set_ylabel("|error| (weeks)"); ax.set_title(f"{HEAD_DESC[best]} — {split}\np = {r.p_holm.iloc[0]:.3g}" if len(r) else split, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False); save(fig, f"fig_ga5_C0_vs_C4_{split}")


def attention_figure(R, data):
    h = "AttnMIL" if "AttnMIL" in R else None
    if h is None or "attention" not in R[h]:
        return
    import monai.transforms as mt
    keys, y, _ = R[h]["test"]; att = R[h]["attention"]
    order = np.argsort(y); pick = [order[0], order[len(order) // 2], order[-1]]
    files = {f["scan"]: f for f in sc.read_split()["test"]}; tf = mt.Compose(sc.base_transforms(True))
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), facecolor="white")
    for a, i in zip(ax, pick):
        k = keys[i]; d = data[k]; img = tf(files[k])["image"][0].numpy()
        shp = np.array(img.shape); n = len(d["tokens"]); w = att[i][:n]
        heat = np.zeros(img.shape, np.float32)
        for (px, py, pz), wv in zip(d["pos"] * shp, w):
            s = [slice(max(0, int(c - 16)), int(c + 16)) for c in (px, py, pz)]; heat[tuple(s)] += wv
        z = sc._mid(img != 0, 2)
        hz = np.ma.masked_where(img[:, :, z] == 0, heat[:, :, z] / (heat.max() + 1e-8))
        a.imshow(np.rot90(np.ma.masked_equal(img[:, :, z], 0)), cmap="gray")
        a.imshow(np.rot90(hz), cmap="jet", alpha=0.4, vmin=0, vmax=1)
        a.set_title(f"{k}  GA {y[i]:.1f} w", fontsize=9); a.axis("off")
    fig.suptitle("Attention of the GA head (H5): brain regions that drive the GA estimate", fontsize=10)
    save(fig, "fig_ga6_attention_test")


if __name__ == "__main__":
    os.makedirs(GA_ROOT, exist_ok=True)
    data = extract(MAIN_RUN, "C4")
    anchors = age_anchors()
    quick = "--quick" in sys.argv
    if quick:
        SEEDS[:] = [0]
    R = run_heads(data, anchors, HEADS, "C4")
    best = min(R, key=lambda h: np.abs(R[h]["val"][2] - R[h]["val"][1]).mean())
    print(f"\nbest head on validation: {HEAD_DESC[best]}")
    open(os.path.join(GA_ROOT, "best_head.txt"), "w").write(f"best GA head (validation MAE, C4 features): {best}\n")
    R0 = None
    b0 = kc.baseline_dir(STUDENT)
    if b0 and os.path.exists(os.path.join(b0, "best_model.pt")):
        R0 = run_heads(extract(b0, "C0"), anchors, [best], "C0")
    report(R, data, best, R0)
    try:
        attention_figure(R, data)
    except Exception as e:
        print("attention figure skipped:", e)
    print("\nresults ->", GA_ROOT)
