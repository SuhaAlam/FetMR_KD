"""
make_teachers.py — prepare everything the teachers give to the student (run ONCE before C1-C5)
  python make_teachers.py              (base env)   MedSAM maps for the training scans, teacher reliability table,
                                                    BiomedCLIP text anchors, orientation check
  python make_teachers.py --voxtell    (voxtell env) only if VoxTell maps are missing for some training scans
Outputs in KD_TEACHERS (default <FETMR_ROOT>/results_kd_teachers):
  MedSAM/<scan>.npy          uint8 [8, X, Y, Z] probability maps of the 8 coarse targets (RAS, every axial slice)
  teacher_reliability.csv    validation Dice of each teacher per target (used by C4 / C5 adaptive weighting)
  text_anchors.npy           [8, 512] BiomedCLIP text embeddings of the 8 anatomical targets (used by C5)
  text_prompts.json          the prompts behind the anchors
VoxTell maps are read from VOXTELL_CACHE (default <FETMR_ROOT>/few_shot_results/cache/VoxTell).
"""
import os, sys, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from zs_common import TARGETS, read_split, load_case, SliceView

SEG = os.environ.get("FETMR_ROOT", "workspace")
TEACHER_ROOT = os.environ.get("KD_TEACHERS", os.path.join(SEG, "results_kd_teachers"))
VOXTELL_CACHE = os.environ.get("VOXTELL_CACHE", os.path.join(SEG, "few_shot_results", "cache", "VoxTell"))
FS_RUNS = os.path.join(os.environ.get("FS_RESULTS", os.path.join(SEG, "few_shot_results")), "runs")
ZS_ROOT = os.environ.get("ZS_RESULTS", os.path.join(SEG, "zero_shot_results"))
MEDSAM_HEAD = os.environ.get("MEDSAM_HEAD", os.path.join(FS_RUNS, "MedSAM_K10_seed0", "head.pt"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(TEACHER_ROOT, exist_ok=True)


class Head(nn.Module):            # identical to the few-shot head (fs_common.Head) so the weights load
    def __init__(self, C, n=len(TARGETS), w=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(C, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(8, w), nn.GELU(), nn.Conv2d(w, n, 1))

    def forward(self, x, size):
        return F.interpolate(self.net(x), size=size, mode="bilinear", align_corners=False)


def medsam_maps(files):
    from vlm_helpers import SamBox
    out = os.path.join(TEACHER_ROOT, "MedSAM"); os.makedirs(out, exist_ok=True)
    todo = [f for f in files if not os.path.exists(os.path.join(out, f["scan"] + ".npy"))]
    print(f"MedSAM teacher maps: {len(files) - len(todo)} done, {len(todo)} to do (head: {MEDSAM_HEAD})")
    if not todo:
        return
    sam = SamBox("flaviagiammarino/medsam-vit-base")
    head = Head(256).to(DEVICE); head.load_state_dict(torch.load(MEDSAM_HEAD, map_location=DEVICE)); head.eval()
    for i, f in enumerate(todo):
        t0 = time.time()
        img, lab, _, _ = load_case(f)
        view = SliceView(img)
        vol = np.zeros((len(TARGETS),) + img.shape, np.uint8)
        for k in range(img.shape[2]):
            if not (img[:, :, k] > 0).any():
                continue
            rgb = view.to_rgb(img[:, :, k])
            sam.set_image(rgb)
            with torch.no_grad():
                p = torch.sigmoid(head(sam.emb.float(), rgb.shape[:2]))[0].cpu().numpy()     # [8, S, S]
            p = p[:, view.py:view.py + view.rshape[0], view.px:view.px + view.rshape[1]]
            vol[:, :, :, k] = (np.rot90(p, k=-1, axes=(1, 2)) * 255).round().astype(np.uint8)
        np.save(os.path.join(out, f["scan"] + ".npy"), vol)
        print(f"  {i + 1}/{len(todo)} {f['scan']}  ({time.time() - t0:.0f} s)", flush=True)


def voxtell_maps(files):
    """VoxTell maps of all training scans (skips scans already cached). Run in the voxtell environment."""
    from voxtell.inference.predictor import VoxTellPredictor
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from acvl_utils.cropping_and_padding.bounding_boxes import insert_crop_into_image
    prompts = {"whole_brain": "brain", "ventricles": "lateral ventricles", "cerebellum": "cerebellum",
               "brainstem": "brainstem", "cortical_gm": "cerebral cortex", "white_matter": "cerebral white matter",
               "deep_gm": "deep gray matter nuclei (thalamus, caudate, putamen)", "csf": "cerebrospinal fluid"}
    os.makedirs(VOXTELL_CACHE, exist_ok=True)
    todo = [f for f in files if not os.path.exists(os.path.join(VOXTELL_CACHE, f["scan"] + ".npy"))]
    print(f"VoxTell teacher maps: {len(todo)} to do")
    if not todo:
        return
    pred = VoxTellPredictor(device=DEVICE)
    emb = pred.embed_text_prompts([prompts[t["key"]] for t in TARGETS])
    io = NibabelIOWithReorient()
    for i, f in enumerate(todo):
        vimg, _ = io.read_images([f["image"]])
        data, bbox, shape = pred.preprocess(vimg[0])
        with torch.no_grad():
            p = torch.sigmoid(pred.predict_sliding_window_return_logits(data, emb).float()).cpu().numpy()
        full = insert_crop_into_image(np.zeros((p.shape[0], *shape), np.float32), p, bbox)
        _, lab, _, _ = load_case(f)
        if full.shape[1:] != lab.shape and full.shape[1:] == lab.shape[::-1]:
            full = full.transpose(0, 3, 2, 1)
        np.save(os.path.join(VOXTELL_CACHE, f["scan"] + ".npy"), (full * 255).round().astype(np.uint8))
        print(f"  {i + 1}/{len(todo)} {f['scan']}", flush=True)


def reliability():
    """Validation Dice per target of each teacher (never test)."""
    keys = [t["key"] for t in TARGETS]
    med = pd.read_csv(os.path.join(os.path.dirname(MEDSAM_HEAD), "metrics_target_val.csv"))
    vox = pd.read_csv(os.path.join(ZS_ROOT, "VoxTell", "metrics_target_val.csv"))
    r = pd.DataFrame(dict(target=keys, medsam=med.groupby("target").dice.mean().reindex(keys).values,
                          voxtell=vox.groupby("target").dice.mean().reindex(keys).values))
    r.to_csv(os.path.join(TEACHER_ROOT, "teacher_reliability.csv"), index=False)
    print("teacher reliability (validation Dice):\n" + r.round(3).to_string(index=False))


def text_anchors():
    import open_clip
    hub = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
    model, _ = open_clip.create_model_from_pretrained(hub)
    tok = open_clip.get_tokenizer(hub)
    model = model.to(DEVICE).eval()
    names = {"whole_brain": "fetal brain", "ventricles": "lateral ventricles", "cerebellum": "cerebellum",
             "brainstem": "brainstem", "cortical_gm": "cortical plate grey matter",
             "white_matter": "developing white matter", "deep_gm": "thalamus and basal ganglia",
             "csf": "cerebrospinal fluid"}
    templates = ["fetal brain MRI showing the {}.", "T2-weighted fetal MRI of the {}.", "the {} of the fetal brain."]
    A, used = [], {}
    with torch.no_grad():
        for t in TARGETS:
            ps = [tp.format(names[t["key"]]) for tp in templates]
            e = F.normalize(model.encode_text(tok(ps).to(DEVICE)).float(), dim=-1).mean(0)
            A.append(F.normalize(e, dim=0).cpu().numpy()); used[t["key"]] = ps
    np.save(os.path.join(TEACHER_ROOT, "text_anchors.npy"), np.stack(A))
    json.dump(used, open(os.path.join(TEACHER_ROOT, "text_prompts.json"), "w"), indent=2)
    print(f"text anchors saved: {np.stack(A).shape}")


def orientation_check(files):
    """Teacher maps are stored in nibabel-canonical RAS; check that the MONAI pipeline gives the same array."""
    import monai.transforms as mt
    tf = mt.Compose([mt.LoadImaged(keys=["image"]), mt.EnsureChannelFirstd(keys=["image"]),
                     mt.Orientationd(keys=["image"], axcodes="RAS")])
    for f in files[:3]:
        a = tf(dict(image=f["image"]))["image"][0].numpy()
        b, _, _, _ = load_case(f)
        ok = a.shape == b.shape and np.allclose(a, b)
        print(f"orientation check {f['scan']}: {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise SystemExit("MONAI and nibabel orientations differ — check the image orientation before training.")


if __name__ == "__main__":
    train = read_split(("train",))["train"]
    if "--voxtell" in sys.argv:
        voxtell_maps(train); sys.exit()
    orientation_check(train)
    medsam_maps(train)
    miss = [f["scan"] for f in train if not os.path.exists(os.path.join(VOXTELL_CACHE, f["scan"] + ".npy"))]
    print(f"VoxTell maps: {len(train) - len(miss)}/{len(train)} training scans available in {VOXTELL_CACHE}")
    if miss:
        print("  -> missing ones: run  `conda activate voxtell && python make_teachers.py --voxtell`")
    reliability()
    text_anchors()
    print("teachers ready in", TEACHER_ROOT)
