"""
kd_common.py — shared engine for the proposed VLM-guided knowledge distillation (C1-C5)
=====================================================================================
The student is trained EXACTLY like its baseline (same seg_common data pipeline, augmentation, loss, optimiser,
schedule, epochs, early stopping, seed and evaluation; settings are read from the baseline's config.json if available, otherwise the paper defaults are used).
The only difference is extra teacher losses:

  L = L_seg (DiceCE, 32 structures, silver labels)                       — as the baseline
    + 0.5 * L_KD   (student's coarse maps  <->  teacher soft maps)        — C1-C5
    + 0.5 * L_align (student voxel features <-> text anchors, GA-aware)    — C5 only

Teachers (prepared once by make_teachers.py, stored as uint8 probability volumes [8, X, Y, Z] in RAS):
  MedSAM : 2D visual expert. MedSAM ViT-B image encoder + its few-shot head (K=10, seed 0), every axial slice.
  VoxTell: 3D language expert. Text-prompted zero-shot maps (make_teachers.py --voxtell).
Both predict the same 8 coarse targets; the student's 33-class softmax is summed into these 8 targets for L_KD.

Configs:
  C1  MedSAM -> student
  C2  VoxTell -> student
  C3  MedSAM + VoxTell, equal weights
  C4  MedSAM + VoxTell, adaptive weighting: per-structure teacher reliability (validation Dice of each teacher,
      softmax over teachers) x per-voxel teacher confidence |2p-1|
  C5  C4 + anatomical feature alignment: the student's last feature map is projected into the BiomedCLIP text
      space and aligned with the 8 anatomical text anchors, which are shifted by a small GA-conditioned network.
      Used only during training -> the student at test time is unchanged in size and speed.
"""
import os, sys, json, time, glob

# ---- results go to their own folder (never into the baseline folders)
KD_ROOT = os.environ.get("KD_RESULTS", os.path.join(os.environ.get("FETMR_ROOT", "workspace"), "results_kd"))
if "--quick" in sys.argv:
    KD_ROOT = "/tmp/kd_quick"
os.environ["FETAL_RESULTS"] = KD_ROOT
os.makedirs(KD_ROOT, exist_ok=True)

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import monai.transforms as mt
from monai.data import CacheDataset, list_data_collate, MetaTensor
from monai.losses import DiceCELoss
from torch.utils.data import DataLoader
import seg_common as sc
from seg_common import (N_CLASSES, LABEL_IDS, MapLabelsd, read_split, set_seed, first_output, predict_volume,
                        scan_metrics_dice_only, evaluate, summary_figures)
from zs_common import TARGETS

SEG = os.environ.get("FETMR_ROOT", "workspace")
TEACHER_ROOT = os.environ.get("KD_TEACHERS", os.path.join(SEG, "results_kd_teachers"))
VOXTELL_CACHE = os.environ.get("VOXTELL_CACHE", os.path.join(SEG, "few_shot_results", "cache", "VoxTell"))
MEDSAM_MAPS = os.path.join(TEACHER_ROOT, "MedSAM")
BASELINE_DIRS = os.environ.get("BASELINE_DIRS", KD_ROOT).split(":")
KD_WEIGHT, ALIGN_WEIGHT, REL_TEMP = 0.5, 0.5, 0.05
NT = len(TARGETS)

# coarse-target membership of the 33 classes  G[k, c] = 1 if class c belongs to target k
G = np.zeros((NT, N_CLASSES), np.float32)
for k, t in enumerate(TARGETS):
    for c in range(1, N_CLASSES):
        if t["ids"] == "ALL" or LABEL_IDS[c] in t["ids"]:
            G[k, c] = 1

CONFIGS = {
    "C0": dict(teachers=[], fusion=None, align=False, desc="baseline (no teacher)"),
    "C1": dict(teachers=["medsam"], fusion="single", align=False, desc="MedSAM teacher"),
    "C2": dict(teachers=["voxtell"], fusion="single", align=False, desc="VoxTell teacher"),
    "C3": dict(teachers=["medsam", "voxtell"], fusion="equal", align=False, desc="MedSAM + VoxTell (equal)"),
    "C4": dict(teachers=["medsam", "voxtell"], fusion="adaptive", align=False, desc="+ adaptive weighting"),
    "C5": dict(teachers=["medsam", "voxtell"], fusion="adaptive", align=True, desc="+ anatomical feature alignment"),
}


# ----------------------------------------------------------------------------- students (same as baselines)
def build_student(name):
    from monai.networks import nets
    if name == "SwinUNETR3D":
        return nets.SwinUNETR(in_channels=1, out_channels=N_CLASSES, spatial_dims=3, feature_size=48,
                              depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), window_size=7,
                              dropout_path_rate=0.1, use_checkpoint=True)
    if name == "SwinUNETRv2_3D":
        return nets.SwinUNETR(in_channels=1, out_channels=N_CLASSES, spatial_dims=3, feature_size=48,
                              depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), window_size=7,
                              dropout_path_rate=0.1, use_checkpoint=True, use_v2=True)
    if name == "TransUNet3D":
        from transunet import TransUNet
        return TransUNet(spatial_dims=3, in_channels=1, out_channels=N_CLASSES, img_size=(96, 96, 96),
                         channels=(16, 32, 64, 128), hidden_size=384, num_layers=8, num_heads=6, mlp_dim=1536)
    if name == "VNet3D":
        return nets.VNet(spatial_dims=3, in_channels=1, out_channels=N_CLASSES,
                         dropout_prob_down=0.2, dropout_prob_up=(0.2, 0.2))
    if name == "UNet3D":
        return nets.UNet(spatial_dims=3, in_channels=1, out_channels=N_CLASSES,
                         channels=(32, 64, 128, 256, 320), strides=(2, 2, 2, 2), num_res_units=0, norm="instance")
    if name == "SegResNet3D":
        return nets.SegResNet(spatial_dims=3, init_filters=32, in_channels=1, out_channels=N_CLASSES,
                              blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
    raise ValueError(f"unknown student {name}")


_T3D = dict(batch_size=1, lr=1e-4, epochs=150, patience=50)      # settings used in the paper (3D transformers)
_C3D = dict(batch_size=2, lr=3e-4, epochs=150, patience=20)      # 3D CNN students
FALLBACK_CFG = {   # used when no baseline config.json is found in BASELINE_DIRS
    "SwinUNETR3D": _T3D, "SwinUNETRv2_3D": _T3D, "TransUNet3D": _T3D,
    "VNet3D": _C3D, "UNet3D": _C3D, "SegResNet3D": _C3D}


def baseline_dir(student):
    for d in BASELINE_DIRS:
        p = os.path.join(d, student)
        if os.path.exists(os.path.join(p, "metrics_scan_test.csv")):
            return p
    return None


def baseline_cfg(student):
    """Training settings of the student's own baseline run (so the comparison is fair)."""
    d = baseline_dir(student)
    cfg = dict(sc.DEFAULTS)
    if d and os.path.exists(os.path.join(d, "config.json")):
        cfg.update(json.load(open(os.path.join(d, "config.json"))))
        print(f"settings copied from baseline {d}/config.json")
    else:
        cfg.update(dict(dim=3, val_every=5, samples_per_volume=4, roi=(96, 96, 96)), **FALLBACK_CFG[student])
        print(f"no baseline config.json for {student}; using the default settings of the paper")
    cfg["roi"] = tuple(cfg["roi"])
    for k in ("max_train", "max_val", "max_test"):
        cfg[k] = None
    cfg["save_predictions"] = True
    return cfg


# ----------------------------------------------------------------------------- teacher maps in the data pipeline
def teacher_path(name, scan):
    return os.path.join(MEDSAM_MAPS if name == "medsam" else VOXTELL_CACHE, scan + ".npy")


class LoadTeacherd(mt.MapTransform):
    """Load a cached uint8 teacher volume [8, X, Y, Z] (RAS) next to the RAS image, with the image's geometry."""
    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            a = np.load(d[k])
            if a.shape[1:] != tuple(d["image"].shape[1:]):
                raise ValueError(f"{k} {d[k]}: shape {a.shape[1:]} != image {tuple(d['image'].shape[1:])}")
            d[k] = MetaTensor(torch.from_numpy(a), meta=dict(d["image"].meta)) if isinstance(d["image"], MetaTensor) \
                else torch.from_numpy(a)
        return d


class ToFloatd(mt.MapTransform):
    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            d[k] = d[k].float() / 255.0
        return d


def train_transforms(cfg, tkeys):
    keys = ["image", "label"] + tkeys
    t = [mt.LoadImaged(keys=["image", "label"], image_only=False),
         mt.EnsureChannelFirstd(keys=["image", "label"]),
         mt.Orientationd(keys=["image", "label"], axcodes="RAS"),
         MapLabelsd(keys=["label"])]
    if tkeys:
        t.append(LoadTeacherd(keys=tkeys))
    t += [mt.CropForegroundd(keys=keys, source_key="image", margin=8, select_fn=lambda x: x > 0, allow_smaller=True),
          mt.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
          mt.EnsureTyped(keys=keys, track_meta=True),
          # ---- random part (identical to the baseline; teacher maps follow every spatial change)
          mt.SpatialPadd(keys=keys, spatial_size=cfg["roi"]),
          mt.RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=cfg["roi"], pos=2, neg=1,
                                    num_samples=cfg["samples_per_volume"], image_key="image")]
    if tkeys:
        t.append(ToFloatd(keys=tkeys))
    t += [mt.RandAffined(keys=keys, prob=0.3, rotate_range=(0.26, 0.26, 0.26), scale_range=0.1,
                         mode=["bilinear", "nearest"] + ["bilinear"] * len(tkeys), padding_mode="zeros"),
          mt.RandGaussianNoised(keys="image", prob=0.2, std=0.05),
          mt.RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
          mt.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
          mt.RandAdjustContrastd(keys="image", prob=0.2, gamma=(0.8, 1.2))]
    return mt.Compose(t)


def labelled_subset(train, frac, seed=0):
    """Low-label setting: a GA-stratified subset of the training scans keeps its labels.
    It always contains the 10 scans the MedSAM teacher head was trained on (so the teacher adds no labels)."""
    n = max(1, int(round(frac * len(train))))
    sup = os.path.join(os.path.dirname(os.environ.get(
        "MEDSAM_HEAD", os.path.join(SEG, "few_shot_results", "runs", "MedSAM_K10_seed0", "head.pt"))), "fewshot.json")
    base = set(json.load(open(sup))["support"]) if os.path.exists(sup) else set()
    chosen = [f for f in train if f["scan"] in base][:n]
    rest = sorted([f for f in train if f["scan"] not in base], key=lambda f: f["ga"])
    used = {f["subject"] for f in chosen}
    rng = np.random.default_rng(seed)
    k = n - len(chosen)
    if k > 0:
        for b in np.array_split(np.arange(len(rest)), k):
            for i in rng.permutation(b):
                if rest[i]["subject"] not in used:
                    used.add(rest[i]["subject"]); chosen.append(rest[i]); break
    return chosen


def unlabelled_transforms(cfg, tkeys):
    """Same pipeline for scans whose label is NOT used: image + teacher maps only, label-free random crops."""
    keys = ["image"] + tkeys
    return mt.Compose([
        mt.LoadImaged(keys=["image"], image_only=False), mt.EnsureChannelFirstd(keys=["image"]),
        mt.Orientationd(keys=["image"], axcodes="RAS"), LoadTeacherd(keys=tkeys),
        mt.CropForegroundd(keys=keys, source_key="image", margin=8, select_fn=lambda x: x > 0, allow_smaller=True),
        mt.NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True),
        mt.EnsureTyped(keys=keys, track_meta=True),
        mt.SpatialPadd(keys=keys, spatial_size=cfg["roi"]),
        mt.RandSpatialCropSamplesd(keys=keys, roi_size=cfg["roi"], num_samples=cfg["samples_per_volume"],
                                   random_size=False),
        ToFloatd(keys=tkeys),
        mt.RandAffined(keys=keys, prob=0.3, rotate_range=(0.26, 0.26, 0.26), scale_range=0.1,
                       mode=["bilinear"] * len(keys), padding_mode="zeros"),
        mt.RandGaussianNoised(keys="image", prob=0.2, std=0.05),
        mt.RandScaleIntensityd(keys="image", factors=0.1, prob=0.3),
        mt.RandShiftIntensityd(keys="image", offsets=0.1, prob=0.3),
        mt.RandAdjustContrastd(keys="image", prob=0.2, gamma=(0.8, 1.2))])


# ----------------------------------------------------------------------------- KD pieces
def teacher_reliability():
    """Per-structure reliability of each teacher = its validation Dice (from make_teachers.py)."""
    p = os.path.join(TEACHER_ROOT, "teacher_reliability.csv")
    r = pd.read_csv(p).set_index("target")
    m = np.stack([r.loc[[t["key"] for t in TARGETS], "medsam"].values,
                  r.loc[[t["key"] for t in TARGETS], "voxtell"].values])          # [2, 8]
    a = np.exp(m / REL_TEMP); a = a / a.sum(0, keepdims=True)                     # softmax over teachers
    return torch.tensor(a, dtype=torch.float32)                                   # [2, 8]


def kd_target(maps, fusion, rel):
    """maps: list of [B, 8, ...] teacher probabilities -> (soft target, voxel weight)."""
    if fusion == "single":
        return maps[0], torch.ones_like(maps[0])
    if fusion == "equal":
        return (maps[0] + maps[1]) / 2, torch.ones_like(maps[0])
    shape = (1, NT) + (1,) * (maps[0].ndim - 2)
    w = [rel[i].view(shape).to(maps[0].device) * (2 * maps[i] - 1).abs() for i in range(2)]   # reliability x confidence
    den = w[0] + w[1] + 1e-6
    return (w[0] * maps[0] + w[1] * maps[1]) / den, (w[0] + w[1]).clamp(max=1.0)


def coarse_probs(logits, Gt):
    p = torch.softmax(logits.float(), 1)
    return torch.einsum("kc,bc...->bk...", Gt, p).clamp(1e-6, 1 - 1e-6)


def kd_loss(logits, maps, fusion, rel, Gt):
    q = coarse_probs(logits, Gt)
    T, W = kd_target(maps, fusion, rel)
    bce = -(T * torch.log(q) + (1 - T) * torch.log(1 - q))
    return (W * bce).sum() / W.sum().clamp(min=1.0)


class FeatureHook:
    """Captures the input of the student's final 1x1 output convolution (= its last feature map)."""
    def __init__(self, model):
        cands = [m for m in model.modules()
                 if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)) and m.out_channels == N_CLASSES]
        good = [m for m in cands if m.in_channels != N_CLASSES]          # skip 33->33 1x1 refinements (VNet)
        last = (good or cands)[-1]
        self.layer, self.feat = last, None
        self.h = last.register_forward_hook(lambda mod, inp, out: setattr(self, "feat", inp[0]))
        self.channels = last.in_channels

    def remove(self):
        self.h.remove()


class AnatomicalAlignment(nn.Module):
    """Student features -> text space; cosine similarity with GA-conditioned anatomical text anchors."""
    def __init__(self, in_ch, anchors):
        super().__init__()
        D = anchors.shape[1]
        self.register_buffer("anchors", F.normalize(anchors, dim=-1))              # [8, D] BiomedCLIP text
        self.proj = nn.Conv3d(in_ch, D, 1)
        self.ga_mlp = nn.Sequential(nn.Linear(1, 64), nn.GELU(), nn.Linear(64, NT * D))
        nn.init.zeros_(self.ga_mlp[-1].weight); nn.init.zeros_(self.ga_mlp[-1].bias)  # starts at the plain anchors
        self.scale = nn.Parameter(torch.tensor(10.0)); self.bias = nn.Parameter(torch.zeros(NT))

    def forward(self, feat, ga):
        f = feat.float()
        if min(f.shape[2:]) >= 32:
            f = F.avg_pool3d(f, 2)                                                    # half resolution (memory)
        f = F.normalize(self.proj(f), dim=1)                                          # [B, D, x, y, z]
        ga_n = ((ga.float().view(-1, 1) - 29.0) / 5.0).to(f.device)                   # GA in weeks, centred
        A = F.normalize(self.anchors[None] + self.ga_mlp(ga_n).view(-1, NT, self.anchors.shape[1]), dim=-1)
        return self.scale * torch.einsum("bdxyz,bkd->bkxyz", f, A) + self.bias.view(1, -1, 1, 1, 1)


def align_loss(logits_txt, label, Gt):
    onehot = F.one_hot(label[:, 0].long(), N_CLASSES).movedim(-1, 1).float()        # [B, 33, ...]
    target = torch.einsum("kc,bc...->bk...", Gt, onehot)
    target = F.adaptive_avg_pool3d(target, logits_txt.shape[2:])                     # same resolution as features
    return F.binary_cross_entropy_with_logits(logits_txt, target)


# ----------------------------------------------------------------------------- one KD experiment
def run_kd(config, student, seed=42, quick=False, labelled=1.0):
    spec = CONFIGS[config]
    low = labelled < 1.0
    name = f"{student}_{config}_L{int(round(labelled * 100))}_seed{seed}" if low else f"{student}_{config}_seed{seed}"
    cfg = baseline_cfg(student); cfg["seed"] = seed
    if quick:
        cfg.update(epochs=2, val_every=1, max_train=4, max_val=2, max_test=2)
    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(KD_ROOT, name); os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "metrics_scan_test.csv")) and not quick:
        print(f"{name}: already finished -> skipped"); return
    json.dump({**{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
               "kd_config": config, "kd": spec, "labelled_fraction": labelled, "kd_weight": KD_WEIGHT, "align_weight": ALIGN_WEIGHT,
               "teacher_root": TEACHER_ROOT, "voxtell_cache": VOXTELL_CACHE},
              open(os.path.join(out_dir, "config.json"), "w"), indent=2)

    rows = read_split()
    for sp, key in (("train", "max_train"), ("val", "max_val"), ("test", "max_test")):
        if cfg[key]:
            rows[sp] = rows[sp][:cfg[key]]
    tkeys = [f"t_{t}" for t in spec["teachers"]]
    missing = [teacher_path(t, f["scan"]) for t in spec["teachers"] for f in rows["train"]
               if not os.path.exists(teacher_path(t, f["scan"]))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} teacher maps missing, e.g. {missing[0]} — run make_teachers.py first")
    all_rows = [dict(f, **{f"t_{t}": teacher_path(t, f["scan"]) for t in spec["teachers"]}) for f in rows["train"]]
    n_all = len(all_rows)
    if low:
        keep = {f["scan"] for f in labelled_subset(rows["train"], labelled)}
        train_rows = [f for f in all_rows if f["scan"] in keep]
        unl_rows = [f for f in all_rows if f["scan"] not in keep] if tkeys else []
        pd.DataFrame([dict(scan=f["scan"], subject=f["subject"], ga=f["ga"], labelled=f["scan"] in keep)
                      for f in all_rows]).to_csv(os.path.join(out_dir, "labelled_subset.csv"), index=False)
    else:
        train_rows, unl_rows = all_rows, []
    print(f"== {name}: {spec['desc']} | labelled {len(train_rows)}  unlabelled (teacher only) {len(unl_rows)}  "
          f"val {len(rows['val'])} test {len(rows['test'])}")

    model = build_student(student).to(device)
    params = sum(p.numel() for p in model.parameters())
    Gt = torch.tensor(G, device=device)
    rel = teacher_reliability() if spec["fusion"] == "adaptive" else None
    use_kd = len(tkeys) > 0
    hook = align = None
    extra = []
    if spec["align"]:
        hook = FeatureHook(model)
        anchors = torch.tensor(np.load(os.path.join(TEACHER_ROOT, "text_anchors.npy")), dtype=torch.float32)
        align = AnatomicalAlignment(hook.channels, anchors).to(device)
        extra = list(align.parameters())
        print(f"anatomical alignment: student feature channels {hook.channels} -> text dim {anchors.shape[1]}")
    print(f"student parameters: {params / 1e6:.2f} M (alignment module, training only: "
          f"{sum(p.numel() for p in extra) / 1e6:.2f} M)")

    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, lambda_ce=1.0, lambda_dice=1.0)
    opt = torch.optim.AdamW(list(model.parameters()) + extra, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(enabled=cfg["amp"] and device.type == "cuda")

    train_ds = CacheDataset(train_rows, train_transforms(cfg, tkeys), cache_rate=cfg["cache_rate"],
                            num_workers=cfg["num_workers"])
    if low:   # same number of training steps per epoch as with all labels (fair: same compute for C0 and C5)
        sampler = torch.utils.data.RandomSampler(train_ds, replacement=True, num_samples=n_all)
        loader = DataLoader(train_ds, batch_size=cfg["batch_size"], sampler=sampler, num_workers=cfg["num_workers"],
                            collate_fn=list_data_collate, pin_memory=True)
    else:
        loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
                            collate_fn=list_data_collate, pin_memory=True)
    unl_iter = None
    if unl_rows:
        unl_ds = CacheDataset(unl_rows, unlabelled_transforms(cfg, tkeys), cache_rate=cfg["cache_rate"],
                              num_workers=cfg["num_workers"])
        unl_loader = DataLoader(unl_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
                                collate_fn=list_data_collate, pin_memory=True, drop_last=True)

        def _cycle(dl):
            while True:
                for b in dl:
                    yield b
        unl_iter = _cycle(unl_loader)
    val_tf = mt.Compose(sc.base_transforms(True))
    val_cache = [val_tf(f) for f in rows["val"]]

    best, bad, log, t_start = -1.0, 0, [], time.time()
    ckpt = os.path.join(out_dir, "best_model.pt")
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); tl = tk = ta = 0.0; nb = 0; te = time.time()
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            maps = [batch[k].to(device, non_blocking=True).float() for k in tkeys]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=cfg["amp"] and device.type == "cuda"):
                logits = first_output(model(x))
                l_seg = loss_fn(logits, y)
            l_kd = kd_loss(logits, maps, spec["fusion"], rel, Gt) if use_kd else torch.zeros((), device=device)
            loss = l_seg + KD_WEIGHT * l_kd
            if align is not None:
                l_al = align_loss(align(hook.feat, batch["ga"]), y, Gt)
                loss = loss + ALIGN_WEIGHT * l_al; ta += l_al.item()
            scaler.scale(loss).backward()
            if unl_iter is not None:          # unlabelled scan: teacher supervision only (no label used)
                u = next(unl_iter)
                xu = u["image"].to(device, non_blocking=True)
                mu = [u[k].to(device, non_blocking=True).float() for k in tkeys]
                with torch.autocast(device_type=device.type, enabled=cfg["amp"] and device.type == "cuda"):
                    lu = first_output(model(xu))
                l_ku = kd_loss(lu, mu, spec["fusion"], rel, Gt)
                scaler.scale(KD_WEIGHT * l_ku).backward(); tk += l_ku.item()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(model.parameters()) + extra, 12.0)
            scaler.step(opt); scaler.update()
            tl += l_seg.item(); tk += l_kd.item(); nb += 1
        sched.step()
        row = dict(epoch=epoch, train_loss=tl / max(nb, 1), kd_loss=tk / max(nb, 1),
                   align_loss=ta / max(nb, 1) if align is not None else np.nan, val_dice=np.nan,
                   lr=opt.param_groups[0]["lr"], epoch_s=time.time() - te)
        if epoch % cfg["val_every"] == 0 or epoch == cfg["epochs"]:
            dices = [scan_metrics_dice_only(predict_volume(model, d["image"], cfg, device),
                                            d["label"][0].numpy().astype(np.int64)) for d in val_cache]
            row["val_dice"] = float(np.nanmean(dices))
            improved = row["val_dice"] > best
            if improved:
                best, bad = row["val_dice"], 0
                torch.save(model.state_dict(), ckpt)
            else:
                bad += cfg["val_every"]
            print(f"epoch {epoch:4d}  seg {row['train_loss']:.4f}  kd {row['kd_loss']:.4f}"
                  f"{'  align %.4f' % row['align_loss'] if align is not None else ''}  val Dice {row['val_dice']:.4f}"
                  f"{'  *best*' if improved else ''}  ({row['epoch_s']:.0f} s)", flush=True)
        log.append(row)
        pd.DataFrame(log).to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
        if bad >= cfg["patience"]:
            print(f"early stopping at epoch {epoch}")
            break
    train_time = time.time() - t_start
    if hook is not None:
        hook.remove()
        torch.save(align.state_dict(), os.path.join(out_dir, "alignment_module.pt"))

    model.load_state_dict(torch.load(ckpt, map_location=device))
    per_class, per_scan = {}, {}
    for split in ("val", "test"):
        pc, ps = evaluate(name, model, cfg, device, out_dir, split, rows[split], params, train_time)
        per_class[split], per_scan[split] = pc, ps
    summary_figures(name, out_dir, pd.DataFrame(log), per_class, per_scan)
    print(f"\nAll results in {out_dir}")


def main(config):
    a = sys.argv
    student = a[a.index("--student") + 1] if "--student" in a else "SwinUNETR3D"
    seed = int(a[a.index("--seed") + 1]) if "--seed" in a else 42
    labelled = float(a[a.index("--labelled") + 1]) if "--labelled" in a else 1.0
    run_kd(config, student, seed, quick="--quick" in a, labelled=labelled)
