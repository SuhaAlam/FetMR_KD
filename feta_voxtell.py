"""
feta_voxtell.py — VoxTell (3D text-promptable VLM) on FeTA, run in the `voxtell` env AFTER `python feta_eval.py --prepare`.
  1. VoxTell probability maps of the 8 anatomical targets for every registered FeTA image (zero-shot VLM segmentation,
     also the VoxTell teacher for the explainability maps)  -> results_feta/work/teachers/VoxTell/<sub>.npy (uint8 [8,X,Y,Z])
  2. Free-text FINDING prompts (e.g. "enlarged lateral ventricles") -> volume of what VoxTell finds for each prompt
     (zero-shot language-based abnormality evidence)        -> results_feta/work/voxtell/<sub>.json
  conda activate voxtell && python feta_voxtell.py
"""
import os, sys, glob, json, time
import numpy as np, nibabel as nib, torch

SEG = os.environ.get("FETMR_ROOT", "workspace")
OUT = "/tmp/feta_quick" if "--quick" in sys.argv else os.environ.get("FETA_RESULTS", os.path.join(SEG, "results_feta"))
WORK = os.path.join(OUT, "work")
FINDINGS = ["enlarged lateral ventricles", "ventriculomegaly", "agenesis of the corpus callosum", "small cerebellum",
            "enlarged extra-axial cerebrospinal fluid space", "brain malformation"]

if __name__ == "__main__":
    import make_teachers as mk
    files = sorted(glob.glob(os.path.join(WORK, "atlas_space", "*_T2w.nii.gz")))
    if not files:
        raise SystemExit("run `python feta_eval.py --prepare` first")
    mk.VOXTELL_CACHE = os.path.join(WORK, "teachers", "VoxTell"); os.makedirs(mk.VOXTELL_CACHE, exist_ok=True)
    fd = [dict(scan=os.path.basename(f).split("_")[0], image=f, label=f) for f in files]
    mk.voxtell_maps(fd)                                                             # 1. anatomy probability maps
    from voxtell.inference.predictor import VoxTellPredictor
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    out = os.path.join(WORK, "voxtell"); os.makedirs(out, exist_ok=True)
    pred = VoxTellPredictor(device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    emb = pred.embed_text_prompts(FINDINGS); io = NibabelIOWithReorient()
    for i, f in enumerate(files):                                                   # 2. finding prompts
        sid = os.path.basename(f).split("_")[0]; jp = os.path.join(out, f"{sid}.json")
        if os.path.exists(jp) and set(FINDINGS) <= set(json.load(open(jp)).get("volumes_ml", {})) and "brain_ml" in json.load(open(jp)):
            continue
        t0 = time.time(); ref = nib.as_closest_canonical(nib.load(f)); vox_ml = float(np.prod(ref.header.get_zooms()[:3])) / 1000
        img, _ = io.read_images([f])
        m = np.asarray(pred.predict_single_image(img, text_embeddings=emb)) > 0
        vols = {p: float(m[j].sum() * vox_ml) for j, p in enumerate(FINDINGS)}
        a = np.load(os.path.join(mk.VOXTELL_CACHE, f"{sid}.npy"), mmap_mode="r")
        brain = float((a[0] > 127).sum() * vox_ml)
        json.dump(dict(volumes_ml=vols, finding_prompts=FINDINGS, brain_ml=brain), open(jp, "w"), indent=2)
        print(f"  {i + 1}/{len(files)} {sid}  " + ", ".join(f"{p[:18]} {v:.1f}" for p, v in vols.items()) + f"  ({time.time() - t0:.0f} s)", flush=True)
    print("VoxTell done ->", WORK)
