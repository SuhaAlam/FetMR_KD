"""
fs_common.py — shared engine for FEW-SHOT adaptation of the pretrained VLM encoders
===================================================================================
Protocol (one method for every model, so results are comparable):
  * K-shot = K labelled TRAINING scans (CRL2025 train split, pseudo-labels), K in {1, 3, 5, 10}.
  * Each K is repeated with 3 random draws (seeds 0, 1, 2). Draws are GA-stratified: the train scans are sorted
    by GA, cut into K equal bins and one scan is drawn per bin (different fetuses). The draws are saved
    in FS_ROOT/shots.csv (report this in the supplement).
  * The VLM image encoder is FROZEN. Its patch features of each axial slice go into one small trainable head
    (2 x [3x3 conv, GroupNorm, GELU] + 1x1 conv -> 8 target channels, sigmoid, bilinear upsampling).
    Same head, same loss (BCE + soft Dice), same schedule (1500 iterations, batch 32, AdamW 1e-3, cosine)
    for every model and every K. No validation-based model selection (val is only reported).
  * Training slices: every 2nd axial slice that contains brain, from the K support scans.
  * Evaluation: exactly the zero-shot protocol (zs_common.run_zero_shot): same 8 targets, same test (36) and
    val (18) scans, every 3rd brain slice, same 8 metrics, same CSVs and figures.
Outputs: FS_ROOT/runs/<Model>_K<K>_seed<s>/ (same files as zero-shot) and FS_ROOT/fs_master.csv.
"""
import os, time, hashlib, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import zs_common as zc
from zs_common import TARGETS, read_split, load_case, SliceView, eval_slices, target_mask, run_zero_shot

FS_ROOT = os.environ.get("FS_RESULTS", os.path.join(os.environ.get("FETMR_ROOT", "workspace"), "few_shot_results"))
zc.ZS_ROOT = os.path.join(FS_ROOT, "runs")
zc.MASTER_PATH = os.path.join(FS_ROOT, "fs_master.csv")
USE_CACHE = os.environ.get("FS_CACHE", "1") == "1"         # cache encoder features on disk (fast reruns)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SHOTS, SEEDS = [1, 3, 5, 10], [0, 1, 2]
CFG = dict(train_step=2, iters=1500, batch=32, lr=1e-3, wd=1e-4, res=128, width=128)
KEYS = [t["key"] for t in TARGETS]


# ----------------------------------------------------------------------------- shots
def select_shots(K, seed, train=None):
    """GA-stratified draw of K training scans from K different fetuses."""
    train = train if train is not None else read_split(("train",))["train"]
    train = sorted(train, key=lambda f: f["ga"])
    if K == "all":
        return train
    rng = np.random.default_rng(1000 * K + seed)
    used, out = set(), []
    for b in np.array_split(np.arange(len(train)), K):
        for i in rng.permutation(b):
            if train[i]["subject"] not in used:
                used.add(train[i]["subject"]); out.append(train[i]); break
    return out


def save_shot_table(shots=SHOTS, seeds=SEEDS):
    train = read_split(("train",))["train"]
    rows = [dict(K=K, seed=s, scan=f["scan"], subject=f["subject"], ga=f["ga"])
            for K in shots for s in seeds for f in select_shots(K, s, train)]
    os.makedirs(FS_ROOT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(FS_ROOT, "shots.csv"), index=False)


# ----------------------------------------------------------------------------- features
class FeatureCache:
    """encode(rgb) -> torch [C, h, w]; stored as float16 on disk, keyed by the slice content."""
    def __init__(self, name, encode):
        self.encode, self.dir = encode, os.path.join(FS_ROOT, "cache", name)
        os.makedirs(self.dir, exist_ok=True)

    def get(self, rgb):
        if not USE_CACHE:
            return self.encode(rgb).float()
        p = os.path.join(self.dir, hashlib.sha1(rgb.tobytes()).hexdigest()[:24] + ".npy")
        if os.path.exists(p):
            return torch.from_numpy(np.load(p)).float()
        f = self.encode(rgb).float().cpu()
        np.save(p, f.half().numpy())
        return f


def build_support(files, cache, step):
    X, Y = [], []
    for f in files:
        img, lab, _, _ = load_case(f)
        view = SliceView(img)
        tm = [target_mask(lab, t) for t in TARGETS]
        for k in eval_slices(lab, step=step):
            X.append(cache.get(view.to_rgb(img[:, :, k])).half())
            y = torch.from_numpy(np.stack([view.mask_to_square(m[:, :, k]) for m in tm]).astype(np.float32))
            Y.append(F.interpolate(y[None], size=(CFG["res"], CFG["res"]), mode="area")[0].half())
    return torch.stack(X), torch.stack(Y)


# ----------------------------------------------------------------------------- head
class Head(nn.Module):
    def __init__(self, C, n=len(TARGETS), w=CFG["width"]):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(C, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, n, 1))

    def forward(self, x, size):
        return F.interpolate(self.net(x), size=size, mode="bilinear", align_corners=False)


def train_head(X, Y, seed, iters=None):
    torch.manual_seed(seed)
    iters = iters or CFG["iters"]
    head = Head(X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    g = torch.Generator().manual_seed(seed)
    for it in range(iters):
        idx = torch.randint(len(X), (min(CFG["batch"], len(X)),), generator=g)
        x, y = X[idx].to(DEVICE).float(), Y[idx].to(DEVICE).float()
        logit = head(x, y.shape[-2:])
        p = torch.sigmoid(logit)
        dice = 1 - (2 * (p * y).sum((2, 3)) + 1) / (p.sum((2, 3)) + y.sum((2, 3)) + 1)
        loss = F.binary_cross_entropy_with_logits(logit, y) + dice.mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (it + 1) % 500 == 0 or it == 0:
            print(f"    iter {it + 1:5d}/{iters}  loss {loss.item():.4f}", flush=True)
    return head.eval()


# ----------------------------------------------------------------------------- one run
def run_fewshot(model, group, cache, K, seed, splits=("test", "val"), max_scans=None, iters=None):
    name = f"{model}_K{K if K == 'all' else f'{K:02d}'}_seed{seed}"
    out = os.path.join(zc.ZS_ROOT, name)
    if os.path.exists(os.path.join(out, f"summary_{splits[-1]}.csv")):
        print("skip (done):", name); return
    files = select_shots(K, seed)
    t0 = time.time()
    X, Y = build_support(files, cache, CFG["train_step"] if K != "all" else 3)
    print(f"== {name}: {len(files)} scans, {len(X)} training slices, features {tuple(X.shape[1:])}", flush=True)
    head = train_head(X, Y, seed, iters)
    train_min = (time.time() - t0) / 60
    os.makedirs(out, exist_ok=True)
    torch.save(head.state_dict(), os.path.join(out, "head.pt"))
    json.dump(dict(model=model, K=K, seed=seed, support=[f["scan"] for f in files], n_train_slices=len(X),
                   train_minutes=train_min, **CFG), open(os.path.join(out, "fewshot.json"), "w"), indent=2)

    state = {}

    @torch.no_grad()
    def start(rgb):
        x = cache.get(rgb)[None].to(DEVICE).float()
        state["p"] = (torch.sigmoid(head(x, rgb.shape[:2]))[0] > 0.5).cpu().numpy()

    def predict(rgb, target, box):
        return state["p"][KEYS.index(target["key"])]

    run_zero_shot(name, group, predict, mode="fewshot", splits=splits, max_scans=max_scans, on_slice_start=start)
